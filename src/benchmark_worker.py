"""Windows dashboard bridge: build normally, run native simulations at low integrity only."""

import json
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import hashlib
import os
from pathlib import Path
from queue import SimpleQueue
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Event

from tests.check_divine_catalog import RUNS, runtime_paths, verified_runtime
from tests.check_divine_battle import run_worker
from tests.check_linked import diagnostic, run_case
from tests.check_linked_build import build, verify_sources
from tests.check_linked_population import _opening, _schedule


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


def _child(root, directory, scratch):
    _restrict(root, scratch)
    verify_sources(directory)
    engine, dll = runtime_paths(root)

    def process(call):
        def execute(**options):
            return diagnostic(call, **options)

        for line in sys.stdin:
            seed, draw, network = json.loads(line)
            case, frames = run_case(execute, seed=seed, draw_seed=draw, network=network,
                                    repeat=False, phased=True)
            print(json.dumps([case, _opening(frames, seed)], allow_nan=False), flush=True)

    run_worker(engine, dll, directory / "src/Sts2.NativeSim.GodotHost", process,
               scratch=scratch, batch=True)


@contextmanager
def prepared(root):
    """Keep one verified, temporary build for the lifetime of this dashboard."""
    if os.name != "nt":
        raise RuntimeError("Benchmark requires Windows")
    with TemporaryDirectory(dir=RUNS, prefix="linked-") as temp:
        directory = Path(temp)
        with ThreadPoolExecutor(max_workers=1) as pool:
            check = pool.submit(verified_runtime, root)
            build(directory)
            check.result()
        yield root, directory, _host_digest(directory)


def _host_digest(directory):
    # The dashboard keeps the build after startup. Reject later binary changes.
    host = directory / "src/Sts2.NativeSim.GodotHost"
    files = host / ".godot/mono/temp/bin/Debug"
    return {path.name: hashlib.sha256(path.read_bytes()).digest()
            for path in [host / "project.godot", *files.glob("*.dll"), *files.glob("*.json")]}


@contextmanager
def _lane(root, directory):
    with TemporaryDirectory(dir=RUNS, prefix="profiles-") as scratch:
        subprocess.run([str(Path(os.environ["SystemRoot"]) / "System32/icacls.exe"),
                        scratch, "/setintegritylevel", "(OI)(CI)L"], check=True,
                       stdout=subprocess.DEVNULL, timeout=10)
        command = [sys.executable, "-B", "-m", "src.benchmark_worker", str(root.resolve()),
                   str(directory), scratch]
        with subprocess.Popen(command, cwd=RUNS.parent, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                              creationflags=subprocess.CREATE_NO_WINDOW) as child:
            def execute(key):
                child.stdin.write(json.dumps(key).encode() + b"\n")
                child.stdin.flush()
                line = child.stdout.readline()
                if not line:
                    raise RuntimeError("Restricted worker closed before trial result")
                return json.loads(line)

            try:
                yield execute
            finally:
                child.stdin.close()
                try:
                    child.wait(timeout=40)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait()
                    raise
            if child.returncode:
                raise RuntimeError("Restricted worker shutdown failed")


def _batch(schedule, workers, launch, progress, cancelled):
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
                    case, opening = execute(key)
                    if (case["seed"], case["draw_seed"], case["network"]) != key:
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


def run_isolated(runtime, config, progress, cancelled):
    root, directory, digest = runtime
    workers = config["workers"]
    schedule = _schedule(config["networks"], config["draws"], workers=workers, dashboard=True)
    verify_sources(directory)
    if _host_digest(directory) != digest:
        raise ValueError("Linked host changed after startup")
    verified_runtime(root)
    if cancelled.is_set():
        raise InterruptedError
    return _batch(schedule, workers, lambda: _lane(root, directory), progress, cancelled)


if __name__ == "__main__":
    _child(*(Path(arg) for arg in sys.argv[1:]))
