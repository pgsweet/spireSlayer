"""Windows linked bridge: build normally, run native simulations at low integrity only."""

import base64
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import hashlib
from itertools import product
import json
import os
from pathlib import Path
from queue import SimpleQueue
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Event

import numpy as np

from src.training.linked_policy import ACTIONS, INPUTS, VERSION
from src.training.policy import NeuralPolicy
from src.training.storage import unique_fields
from tests.check_divine_catalog import RUNS, runtime_paths, verified_runtime
from tests.check_divine_battle import run_worker
from tests.check_linked import diagnostic, run_case
from tests.check_linked_build import build, verify_sources
from tests.check_linked_population import MAX_WORKERS, _opening, _schedule
from tests.linked_diagnostic import LINKED_HIDDEN, SEEDS, validate_policy


POLICY_BYTES = 8 * ((INPUTS + 1) * LINKED_HIDDEN + (LINKED_HIDDEN + 1) * ACTIONS)
_ENCODED_SIZE = 4 * ((POLICY_BYTES + 2) // 3)
_POPULATION = 25


def pack_policy(policy: NeuralPolicy) -> bytes:
    """Canonical linked weights: w1, b1, w2, b2, C order, little-endian float64."""
    validate_policy(policy)
    return b"".join(p.astype("<f8", copy=False).tobytes() for p in policy._parameters())


def unpack_policy(data: bytes) -> NeuralPolicy:
    """Restore independent writable arrays; the caller owns the policy version."""
    if type(data) is not bytes or len(data) != POLICY_BYTES:
        raise ValueError("Invalid linked weight size")
    values = np.frombuffer(data, dtype="<f8")
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite linked weights")
    # As in checkpoint loading, replace every initialized parameter before use.
    policy = NeuralPolicy(INPUTS, ACTIONS, seed=0, hidden_size=LINKED_HIDDEN)
    offset = 0
    for array in policy._parameters():
        array[:] = values[offset:offset + array.size].reshape(array.shape)
        offset += array.size
    validate_policy(policy)
    return policy


def _trial(execute, request):
    """Decode only fixed-size numeric weights, never executable objects or paths."""
    if not isinstance(request, list) or len(request) not in (3, 6):
        raise ValueError("Invalid trial request")
    seed, draw, network = request[:3]
    if (seed not in SEEDS or type(draw) is not int or not 0 <= draw < 2**32
            or type(network) is not int or not 0 <= network < 2**32):
        raise ValueError("Invalid trial key")
    policy = None
    if len(request) == 6:
        version, digest, payload = request[3:]
        if (network >= _POPULATION or type(version) is not int or version != VERSION
                or not isinstance(payload, str) or len(payload) != _ENCODED_SIZE):
            raise ValueError("Invalid linked weight envelope")
        data = base64.b64decode(payload, validate=True)
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError("Linked weight digest mismatch")
        policy = unpack_policy(data)
    case, frames = run_case(execute, seed=seed, draw_seed=draw, network=network,
                            repeat=False, phased=True, policy=policy)
    reply = [case, _opening(frames, seed)]
    if policy is not None:
        # Confirm the policy used for this trial, not the request's claimed hash.
        reply.append(hashlib.sha256(pack_policy(policy)).hexdigest())
    return reply


def _restrict(root, scratch):
    import pywintypes
    import win32api
    import win32con
    import win32file
    import win32security as security

    token = security.OpenProcessToken(win32api.GetCurrentProcess(),
                                      win32con.TOKEN_QUERY | win32con.TOKEN_ADJUST_DEFAULT)
    low = "S-1-16-4096"
    security.SetTokenInformation(token, security.TokenIntegrityLevel,
                                 (security.ConvertStringSidToSid(low), 32))
    sid, _ = security.GetTokenInformation(token, security.TokenIntegrityLevel)
    if security.ConvertSidToStringSid(sid) != low:
        raise RuntimeError("Low integrity required")

    # Request FILE_ADD_FILE on existing directories only. Never write a probe to a save.
    def can_create(directory):
        try:
            handle = win32file.CreateFile(str(directory), 0x0002, 7, None,
                                          win32con.OPEN_EXISTING, win32con.FILE_FLAG_BACKUP_SEMANTICS, None)
        except pywintypes.error as exc:
            if exc.winerror == 5:
                return False
            raise
        handle.Close()
        return True

    saves = Path(os.environ["APPDATA"]) / "SlayTheSpire2"
    if not can_create(scratch) or any(can_create(p) for p in (root, saves, RUNS)):
        raise RuntimeError("Unexpected simulator directory permissions")


def _child(root, directory, scratch, *, act=False, pooled=False, campaign=False, returning_area=None,
           mixed=False, turn_audit=False):
    _restrict(root, scratch)
    if turn_audit and not mixed:
        raise ValueError("Turn audit requires a mixed training host")
    if mixed and returning_area not in _MIXED_POOLS:
        raise ValueError("Missing mixed training area")
    if returning_area and not (act and pooled and campaign):
        raise ValueError("Returning player requires a campaign pool")
    verify_sources(directory, act=act, campaign=campaign, returning_area=returning_area)
    engine, dll = runtime_paths(root)

    def process(call, waiting_for_parent=None):
        if campaign and not pooled:
            from src.act_worker import read_request
            from src.campaign import frozen_request
            request = read_request(sys.stdin.buffer)
            if request is not None:
                print(json.dumps(frozen_request(call, request), allow_nan=False), flush=True)
            return
        if pooled:
            from src.act_worker import (HOLDOUTS, PPO_TEST, EvaluationFailure, _trial as act_trial, read_request,
                                        validate_mixed_request)
            from src.campaign import IncompleteBranch, paired_request, profiled_request, training_request
            from src.training import counterfactual, rollout
            from tests.check_act_pilot import play
            previous = None
            while True:
                with waiting_for_parent():
                    request = read_request(sys.stdin.buffer, allow_practice=campaign, previous=previous)
                if request is None:
                    return
                if mixed:
                    validate_mixed_request(request)
                    if turn_audit:
                        # Dedicated offline process, one complete branch set per host.
                        from tests.check_turn_forks import audit
                        print(json.dumps(audit(call, request), allow_nan=False), flush=True)
                        return
                elif returning_area and (len(request) != 7 or request[5] != PPO_TEST):
                    raise ValueError("Returning player requires independent evaluation")
                pair_times = None
                try:
                    if not campaign:
                        result = act_trial(play, call, request, holdout=request[0] in HOLDOUTS)
                    elif len(request) == 7 and request[5] in counterfactual.VERSIONS:
                        if not mixed:
                            raise ValueError("Expected mixed training host")
                        if os.environ.get("SPIRE_PPO_PAIR_TIMING") == "1":
                            pair_times = []
                        result = paired_request(call, request, timings=pair_times)
                    elif len(request) == 7 and request[5] == rollout.VERSION and os.environ.get("SPIRE_PPO_TIMING") == "1":
                        result = profiled_request(call, request)
                    else:
                        result = training_request(call, request)
                except IncompleteBranch as exc:
                    result = [*exc.args[0], None]
                    if pair_times is not None:
                        result.append(pair_times)
                    print(json.dumps(result, allow_nan=False), flush=True)
                    raise exc.__cause__ from None
                except EvaluationFailure as exc:
                    # The trial has no verified terminal state. Report only its
                    # bounded category and terminate this host without a reset.
                    print(json.dumps([exc.case, request[4]], allow_nan=False), flush=True)
                    raise
                if pair_times is not None:
                    result = (*result, pair_times)
                print(json.dumps(result, allow_nan=False), flush=True)
                previous = request if not campaign or len(request) == 7 else None
        if act:
            from src.act_worker import ENCODED_SIZE
            from tests.check_act_pilot import pilot_request
            if line := sys.stdin.readline(max(ENCODED_SIZE, _ENCODED_SIZE) + 512):
                if not line.endswith("\n"):
                    raise ValueError("Invalid pilot request length")
                request = json.loads(line, object_pairs_hook=unique_fields)
                result = pilot_request(call, request)
                print(json.dumps(result, allow_nan=False), flush=True)
            return

        def execute(**options):
            return diagnostic(call, **options)

        while line := sys.stdin.readline(_ENCODED_SIZE + 512):
            if not line.endswith("\n"):
                raise ValueError("Invalid trial request length")
            result = _trial(execute, json.loads(line))
            print(json.dumps(result, allow_nan=False), flush=True)

    run_worker(engine, dll, directory / "src/Sts2.NativeSim.GodotHost", process,
               scratch=scratch, batch=True, act=act, pooled=pooled)


@contextmanager
def prepared(root, *, act=False, campaign=False, returning_area=None):
    """Keep one verified, temporary build for the lifetime of this dashboard."""
    if os.name != "nt":
        raise RuntimeError("Benchmark requires Windows")
    with TemporaryDirectory(dir=RUNS, prefix="act-" if act else "linked-") as temp:
        directory = Path(temp)
        with ThreadPoolExecutor(max_workers=1) as pool:
            check = pool.submit(verified_runtime, root)
            build(directory, act=act, campaign=campaign, returning_area=returning_area)
            check.result()
        yield root, directory, _host_digest(directory)


def _host_digest(directory):
    # The dashboard keeps the build after startup. Reject later binary changes.
    host = directory / "src/Sts2.NativeSim.GodotHost"
    files = host / ".godot/mono/temp/bin/Debug"
    return {path.name: hashlib.sha256(path.read_bytes()).digest()
            for path in [host / "project.godot", *files.glob("*.dll"), *files.glob("*.json")]}


_AREA_POOLS = {"overgrowth": "--returning-player-pool", "underdocks": "--underdocks-pool"}
_MIXED_POOLS = {"overgrowth": "--mixed-overgrowth-pool", "underdocks": "--mixed-underdocks-pool"}


@contextmanager
def _request_pipe(pooled):
    """Keep large immutable weight transfers from blocking on a small Windows pipe."""
    if not pooled:
        yield subprocess.PIPE, None
        return
    import msvcrt
    import win32pipe

    read_end, write_end = win32pipe.CreatePipe(None, 256 * 1024)
    with (open(msvcrt.open_osfhandle(read_end.Detach(), os.O_RDONLY | os.O_BINARY), "rb") as reader,
          open(msvcrt.open_osfhandle(write_end.Detach(), os.O_WRONLY | os.O_BINARY), "wb") as writer):
        yield reader, writer


@contextmanager
def _lane(root, directory, *, act=False, pooled=False, campaign=False, returning_area=None,
           mixed=False, turn_audit=False):
    if turn_audit and not mixed:
        raise ValueError("Turn audit requires a mixed training host")
    if mixed and returning_area not in _MIXED_POOLS:
        raise ValueError("Missing mixed training area")
    with TemporaryDirectory(dir=RUNS, prefix="profiles-") as scratch:
        subprocess.run([str(Path(os.environ["SystemRoot"]) / "System32/icacls.exe"),
                        scratch, "/setintegritylevel", "(OI)(CI)L"], check=True,
                       stdout=subprocess.DEVNULL, timeout=10)
        command = [sys.executable, "-B", "-m", "src.benchmark_worker", str(root.resolve()),
                   str(directory), scratch]
        if returning_area:
            if not (act and pooled and campaign):
                raise ValueError("Returning player requires a campaign pool")
            command.append((_MIXED_POOLS if mixed else _AREA_POOLS)[returning_area])
        elif campaign:
            command.append("--campaign-pool" if pooled else "--campaign")
        elif act:
            command.append("--act-pool" if pooled else "--act")
        if turn_audit:
            command.append("--audit-turns")
        env = os.environ.copy()
        # Older dashboard processes still expect exactly three rollout fields.
        if pooled and campaign:
            env["SPIRE_PPO_TIMING"] = "1"
            if mixed:
                env["SPIRE_PPO_PAIR_TIMING"] = "1"
        if pooled or campaign:
            env["OPENBLAS_NUM_THREADS"] = "1"
            env["MKL_NUM_THREADS"] = "1"
        with (_request_pipe(pooled) as (input_stream, command_writer),
              subprocess.Popen(command, cwd=RUNS.parent, stdin=input_stream, stdout=subprocess.PIPE,
                               env=env, creationflags=subprocess.CREATE_NO_WINDOW) as child):
            if command_writer is not None:
                # Only the child may retain the read end. Its exit must unblock any pending write.
                input_stream.close()
            else:
                command_writer = child.stdin
            previous = None

            def execute(key):
                nonlocal previous
                limit = 65536
                if pooled or campaign:
                    from src.act_worker import write_request
                    if len(key) != 6:
                        from src.act_worker import GRADIENT_CHARS, PPO_EVAL, PPO_TEST, PRACTICE
                        from src.training import counterfactual, rollout
                        if not (pooled and campaign and len(key) == 7
                                and (key[5] in (PRACTICE, rollout.VERSION, PPO_EVAL, PPO_TEST)
                                     or mixed and key[5] in counterfactual.VERSIONS)):
                            raise ValueError("Invalid Act request extension")
                        if key[5] not in (PPO_EVAL, PPO_TEST):
                            limit += (GRADIENT_CHARS if key[5] == PRACTICE else rollout.MAX_CHARS) + 128
                            if key[5] == rollout.VERSION:
                                limit += 256
                            if key[5] in counterfactual.VERSIONS:
                                limit = 2 * limit + 4096
                    previous = write_request(command_writer, key, previous, population=pooled and not campaign)
                else:
                    command_writer.write(json.dumps(key).encode() + b"\n")
                command_writer.flush()
                line = child.stdout.readline(limit)
                if not line.endswith(b"\n"):
                    raise RuntimeError("Restricted worker closed before trial result")
                return json.loads(line, object_pairs_hook=unique_fields)

            try:
                yield execute
            finally:
                command_writer.close()
                try:
                    child.wait(timeout=40)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait()
                    raise
            if child.returncode:
                raise RuntimeError("Restricted worker shutdown failed")


def _batch(schedule, workers, launch, progress, cancelled, *, weights=None):
    """Each lane owns one host. Publish validated cases on the caller thread."""
    queue = SimpleQueue()
    stopped = Event()

    def consume(keys):
        try:
            with launch() as execute:
                for key in keys:
                    if cancelled.is_set():
                        raise InterruptedError
                    if stopped.is_set():
                        break
                    if weights is None:
                        case, opening = execute(key)
                    else:
                        digest, payload = weights[key[2]]
                        case, opening, actual = execute((*key, VERSION, digest, payload))
                        if actual != digest:
                            raise ValueError("Wrong weight digest returned by restricted worker")
                    if (type(case["draw_seed"]) is not int or type(case["network"]) is not int
                            or (case["seed"], case["draw_seed"], case["network"]) != key):
                        raise ValueError("Wrong case returned by restricted worker")
                    queue.put((case, opening))
        except Exception as error:
            stopped.set()
            queue.put(error)

    openings = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        tasks = [pool.submit(consume, schedule[i::workers]) for i in range(workers)]
        try:
            for index in range(1, len(schedule) + 1):
                message = queue.get()
                if isinstance(message, Exception):
                    raise message
                if cancelled.is_set():
                    raise InterruptedError
                case, opening = message
                if openings.setdefault(case["seed"], opening) != opening:
                    raise ValueError("Opening diverged")
                progress(index, len(schedule), case)
            for task in tasks:
                task.result()
            if not queue.empty():
                raise queue.get()
        finally:
            stopped.set()
    return openings


def _run_verified(runtime, schedule, workers, progress, cancelled, *, weights=None):
    root, directory, digest = runtime
    verify_sources(directory)
    if _host_digest(directory) != digest:
        raise ValueError("Linked host changed after startup")
    verified_runtime(root)
    if cancelled.is_set():
        raise InterruptedError
    return _batch(schedule, workers, lambda: _lane(root, directory), progress, cancelled,
                  weights=weights)


def run_isolated(runtime, config, progress, cancelled):
    workers = config["workers"]
    schedule = _schedule(config["networks"], config["draws"], workers=workers, dashboard=True)
    return _run_verified(runtime, schedule, workers, progress, cancelled)


def run_population(runtime, population, draws, progress, cancelled):
    """Snapshot 25 policies, then evaluate the same eight trials per slot in four lanes."""
    if not isinstance(population, list) or len(population) != _POPULATION:
        raise ValueError("Expected 25 linked policies")
    if (not isinstance(draws, list) or len(draws) != 4
            or not all(type(d) is int and 0 <= d < 2**32 for d in draws) or len(set(draws)) != 4):
        raise ValueError("Expected four unique unsigned 32-bit draws")
    if cancelled.is_set():
        raise InterruptedError
    schedule = list(product(SEEDS, draws, range(_POPULATION)))
    weights = []
    for policy in population:
        data = pack_policy(policy)
        weights.append((hashlib.sha256(data).hexdigest(), base64.b64encode(data).decode("ascii")))
    return _run_verified(runtime, schedule, MAX_WORKERS, progress, cancelled, weights=weights)


if __name__ == "__main__":
    mode = sys.argv[4:]
    turn_audit = mode[-1:] == ["--audit-turns"]
    if turn_audit:
        mode.pop()
    mixed = len(mode) == 1 and mode[0] in _MIXED_POOLS.values()
    flags = _MIXED_POOLS if mixed else _AREA_POOLS
    area = next((name for name, flag in flags.items() if mode == [flag]), None)
    returning = area is not None
    _child(*(Path(arg) for arg in sys.argv[1:4]),
           act=returning or mode in (["--act"], ["--act-pool"], ["--campaign"], ["--campaign-pool"]),
           pooled=returning or mode in (["--act-pool"], ["--campaign-pool"]),
           campaign=returning or mode in (["--campaign"], ["--campaign-pool"]),
           returning_area=area, mixed=mixed, turn_audit=turn_audit)
