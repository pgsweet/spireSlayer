"""Act 1 population bridge. Only finished trials can reset a restricted host."""

import base64
from collections import deque
from contextlib import ExitStack, contextmanager
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, ThreadPoolExecutor, wait
from functools import lru_cache
from hashlib import sha256
from itertools import product
import json
import logging
from math import prod
import multiprocessing
import os
import re
from time import perf_counter

import numpy as np

from src import benchmark_worker as bridge, ppo_profile
from src.training import act_map, act_policy as act, counterfactual, rollout, species
from src.training.act_genetics import CAMPAIGN_WIDTHS
from src.training.act_one import _require
from src.training.reinforce import Gradient, SHAPE as GRADIENT_SHAPE
from src.training.room_choices import _coord
from src.training.storage import unique_fields
from src.training.two_fights import _name, _number
from tests.linked_diagnostic import SEEDS

HOLDOUTS = tuple(f"SPIREVAL{i:02d}" for i in range(50))
TRAINING_POOL = SEEDS + tuple(f"SPIRETRAIN{i:02d}" for i in (
    0, 1, 2, 3, 5, 6, 7, 8, 11, 12, 13, 14, 15, 18, 19, 21, 23, 25,
))
PPO_POOL = tuple(f"SPIREP{i:03d}" for i in range(500))
PPO_RESERVES = 7
PPO_HOLDOUTS = tuple(f"SPIREX{i:03d}" for i in range(50))
PPO_EVAL = "ppo-eval-v1"
# Independent frozen evaluations. These maps never enter training.
PPO_TEST_MAPS = tuple(f"SPIREY{i:03d}" for i in range(200))
PPO_TEST_DRAWS = (73001, 73002)
PPO_TEST = "ppo-test-v1"
COMBAT_POOL = PPO_POOL + tuple(f"SPIREZ{i:04d}" for i in range(1500))
COMBAT_HOLDOUTS = PPO_HOLDOUTS + tuple(f"SPIREW{i:03d}" for i in range(50))
COMBAT_TEST_MAPS = PPO_TEST_MAPS + tuple(f"SPIREV{i:03d}" for i in range(300))
ACTION_POOL = COMBAT_POOL + tuple(f"SPIREZ{i:04d}" for i in range(1500, 7500))
MIXED_AREAS = ("overgrowth", "underdocks")
FRESH_MAPS = tuple(f"SPIREU{i:03d}" for i in range(500))
PPO_GROUP_IDS = range(1, 6)
PPO_GROUP_SIZES = (50, 200, 1000)
PPO_GROUP_DRAW = PPO_TEST_DRAWS[0]
_GROUP_MAPS = frozenset(f"SPIREQ{i:04d}" for i in range(5000))
_ACTION_TEST_MAPS = _GROUP_MAPS.union(COMBAT_TEST_MAPS, FRESH_MAPS)
_ACTION_TRAINING = frozenset(TRAINING_POOL + ACTION_POOL)
_PPO_TRAINING = TRAINING_POOL + PPO_POOL
_COMBAT_TRAINING = TRAINING_POOL + COMBAT_POOL
_ACTION_VERSIONS = (act.ACTION_VERSION, act.V10_VERSION)
_PPO_MODELS = (act.MenuPolicy, act.AttentionPolicy, act.ContextPolicy, act.CombatPolicy, act.ActionPolicy, act.V10Policy)
_PPO_VERSIONS = (act.MENU_VERSION, act.ATTENTION_VERSION, act.CONTEXT_VERSION, act.COMBAT_VERSION, *_ACTION_VERSIONS)


NETWORKS = 25
ACT_STEPS = 1600
CAMPAIGN_STEPS = 4800
_WORKERS = 4
# A small amount of overlap hides pipe waits on the 16-thread host.
POOL_SIZE = min(17, (os.cpu_count() or 1) + 1)
CAMPAIGN_WORKERS = min(16, os.cpu_count() or 2)
LANE_LIMIT = 64
POLICY_BYTES = act.POLICY_BYTES
ENCODED_SIZE = 4 * ((POLICY_BYTES + 2) // 3)
PRACTICE = "practice-v1"
GRADIENT_BYTES = prod(GRADIENT_SHAPE) * 8
GRADIENT_CHARS = 4 * ((GRADIENT_BYTES + 2) // 3)


class TrialFailure(RuntimeError):
    """Public trial context comes from the scheduler, never the worker's output."""

    def __init__(self, seed, draw, network):
        self.seed, self.draw, self.network = seed, draw, network
        super().__init__(f"network #{network:02d}, {seed}, draw {draw}")


class EvaluationFailure(RuntimeError):
    """Only bounded failure categories cross the restricted evaluation boundary."""

    _KNOWN = ("abandon_run", "concurrent_prompts", "nested_event_combat", "unconfirmed_combat_result",
              "death_revival", "action_budget", "popup", "ambiguous", "missing_intents", "terminal_inventory",
              "unsupported", "timed_out")
    REASONS = _KNOWN + ("native_error", "invalid_observation")

    def __init__(self, seed, draw, error):
        message = str(error).partition("\n")[0].lower().replace("death/revival", "death revival")
        default = "native_error" if isinstance(error, RuntimeError) else "invalid_observation"
        reason = next((k for k in self._KNOWN if k.replace("_", " ") in message), default)
        self.case = dict(seed=seed, draw=draw, outcome="invalid", reason=reason)
        super().__init__(f"{seed}, draw {draw}, {reason}")


class _Lanes:
    """Own the restricted hosts for a bounded block of generations."""

    replay_workers = 4

    def __init__(self, runtime, workers, *, campaign=False, returning_area=None, mixed=False):
        _require(not returning_area or campaign, "Returning player requires a campaign pool")
        if mixed:
            _require(campaign and returning_area is None and workers >= len(MIXED_AREAS),
                     "Mixed training requires a campaign worker per area")
            self.hosts = tuple(zip(runtime, MIXED_AREAS, strict=True))
        else:
            self.hosts = ((runtime, returning_area),)
        self.mixed = mixed
        self.returning_area = returning_area
        self.campaign = campaign
        self.runtime = runtime
        self.workers = workers
        self.lanes = []
        self.stack = ExitStack()
        self.encoders = None
        self.previous_steps = {}

    def recycle(self, index, error=None):
        lane = self.lanes[index]
        # Propagate a failed exchange into the context instead of expecting a clean shutdown.
        if error is None:
            lane["stack"].close()
        else:
            lane["stack"].__exit__(type(error), error, error.__traceback__)
        lane["count"] = 0

    def replay_pool(self, payload):
        # One frozen actor per batch. The next batch cannot start until every
        # encoder returns. No game worker receives this local shared buffer.
        if self.encoders is None:
            from .training.ppo import init_encoder
            context = multiprocessing.get_context("spawn")
            self.buffer = context.RawArray("B", len(payload))
            self.encoders = self.stack.enter_context(ProcessPoolExecutor(
                max_workers=min(self.replay_workers, self.workers), mp_context=context,
                initializer=init_encoder, initargs=(self.buffer,)))
        memoryview(self.buffer).cast("B")[:] = payload
        return self.encoders

    def send(self, index, request):
        # One task per lane at a time, even when trials finish out of order.
        lane = self.lanes[index]
        budget = 2 if len(request) == 7 and request[5] in counterfactual.VERSIONS else 1
        if lane["count"] + budget > LANE_LIMIT:
            self.recycle(index)
        if not lane["count"]:
            (root, directory, _), area = self.hosts[index % len(self.hosts)]
            options = dict(act=True, pooled=True, campaign=self.campaign)
            if area:
                options["returning_area"] = area
            if self.mixed:
                options["mixed"] = True
            lane["send"] = lane["stack"].enter_context(
                bridge._lane(root, directory, **options))
        lane["count"] += budget
        reply = lane["send"](request)
        # Reserve space for both games before dispatch. Only an explicit
        # missed target ran one game. A failed alternative retires the worker.
        if budget == 2 and isinstance(reply, list) and len(reply) in (4, 5) and reply[3] == []:
            lane["count"] -= 1
        return reply

    def __enter__(self):
        self.lanes = [dict(count=0, stack=self.stack.enter_context(ExitStack())) for _ in range(self.workers)]
        return self

    def __exit__(self, *exc):
        return self.stack.__exit__(*exc)


@contextmanager
def prepared(root, *, campaign=False, returning_area=None):
    with (_read_lease(root),
          bridge.prepared(root, act=True, campaign=campaign, returning_area=returning_area) as runtime,
          _Lanes(runtime, CAMPAIGN_WORKERS if campaign else POOL_SIZE, campaign=campaign,
                 returning_area=returning_area) as lanes):
        yield lanes


@contextmanager
def prepared_mixed(root):
    """Share the campaign worker budget, lease and replay pool across two pinned builds."""
    with _read_lease(root), ExitStack() as builds:
        runtimes = [builds.enter_context(bridge.prepared(root, act=True, campaign=True, returning_area=area))
                    for area in MIXED_AREAS]
        with _Lanes(runtimes, CAMPAIGN_WORKERS, campaign=True, mixed=True) as lanes:
            yield lanes


@contextmanager
def _read_lease(root):
    """Windows: deny writes and replacement before hashing and until the last trial exits."""
    import win32file
    import win32con

    paths = (*bridge.runtime_paths(root), root / "SlayTheSpire2.pck")
    with ExitStack() as stack:
        for path in paths:
            handle = win32file.CreateFile(str(path), win32con.GENERIC_READ, win32con.FILE_SHARE_READ,
                                          None, win32con.OPEN_EXISTING, 0, None)
            stack.callback(handle.Close)
        yield


def _payload_size(version):
    if type(version) is int and version in (act.ATTENTION_VERSION, act.CONTEXT_VERSION, act.COMBAT_VERSION, *_ACTION_VERSIONS):
        from .training import attention
        if version == act.V10_VERSION:
            return attention.V10_BYTES
        if version == act.ACTION_VERSION:
            return attention.ACTION_BYTES
        if version == act.COMBAT_VERSION:
            return attention.COMBAT_BYTES
        return attention.CONTEXT_BYTES if version == act.CONTEXT_VERSION else attention.POLICY_BYTES
    sizes = {act.VERSION: POLICY_BYTES, act.EMBEDDING_VERSION: act.EMBEDDING_BYTES, act.MENU_VERSION: act.MENU_BYTES}
    _require(type(version) is int and version in sizes, "Invalid Act version")
    return sizes[version]


def payload_version(data):
    if data.startswith(act._V10_HEADER):
        return act.V10_VERSION
    if data.startswith(act._ACTION_HEADER):
        return act.ACTION_VERSION
    if data.startswith(act._COMBAT_HEADER):
        return act.COMBAT_VERSION
    if data.startswith(act._CONTEXT_HEADER):
        return act.CONTEXT_VERSION
    if data.startswith(act._ATTENTION_HEADER):
        return act.ATTENTION_VERSION
    if len(data) == act.MENU_BYTES:
        return act.MENU_VERSION
    return act.EMBEDDING_VERSION if len(data) == act.EMBEDDING_BYTES else act.VERSION


def _test_draw(seed, draw):
    return type(draw) is int and draw in PPO_TEST_DRAWS and (seed not in _GROUP_MAPS or draw == PPO_GROUP_DRAW)


def _valid_extension(header):
    seed, draw, network, version, _, mode = header
    if version not in _PPO_VERSIONS:
        return False
    if mode == PRACTICE:
        return seed in TRAINING_POOL and version == act.MENU_VERSION
    if mode in counterfactual.VERSIONS:
        actor = act.V10_VERSION if mode in counterfactual.V10_PROTOCOLS else act.ACTION_VERSION
        return (version == actor and type(network) is int and network == 0
                and type(draw) is int and 0 <= draw < 2**32 and isinstance(seed, str)
                and seed in _ACTION_TRAINING)
    if mode not in (rollout.VERSION, PPO_EVAL, PPO_TEST):
        return False
    pool = _seed_pool(False, mode == rollout.VERSION, mode != rollout.VERSION, mode == PPO_TEST,
                      combat=version >= act.COMBAT_VERSION, action=version in _ACTION_VERSIONS)
    return (type(network) is int and network == 0 and isinstance(seed, str) and seed in pool
            and (mode != PPO_TEST or _test_draw(seed, draw)))


def validate_mixed_request(request):
    """Additional parent/child gate for the returning-player training builds."""
    _require(len(request) == 7 and request[3] in _ACTION_VERSIONS and _valid_extension(request[:6])
             and (request[5] == PPO_EVAL or request[5] in (rollout.VERSION, *counterfactual.VERSIONS)
                  and request[0] in ACTION_POOL),
             "Invalid mixed training request")


def _same_snapshot(header, previous):
    if len(header) == 5:
        # A population slot can play its other map with the same immutable
        # weights. Draw, slot, version and digest must all still agree.
        return (previous is not None and len(previous) == 6 and type(previous[-1]) is bytes
                and header[1:] == previous[1:-1])
    if previous is None or len(previous) != 7 or header[3:5] != previous[3:5]:
        return False
    # A V10 intervention may be followed by ordinary on-policy collection.
    # Share only the immutable weights. Every request rebuilds its own actor.
    return (header[5] == previous[5] or
            (header[3] == act.V10_VERSION and header[5] == rollout.VERSION and previous[5] in counterfactual.V10_PROTOCOLS))


def write_request(stream, request, previous=None, *, population=False):
    """Reuse only the last immutable snapshot within this open pipe."""
    header, payload = request[:-1], request[-1]
    cacheable = type(payload) is bytes and (
        (population and len(header) == 5) or
        (len(header) == 6 and header[5] in (rollout.VERSION, PPO_EVAL, PPO_TEST)))
    reuse = cacheable and _same_snapshot(header, previous) and previous[-1] is payload
    if reuse:
        header = [*header, "reuse"]
    stream.write(json.dumps(header).encode() + b"\n")
    if not reuse:
        stream.write(payload)
    paired = len(header) == 6 and header[5] in counterfactual.V10_PROTOCOLS and type(payload) is bytes
    return request if cacheable or paired else None


def read_request(stream, *, allow_practice=False, previous=None):
    """Bound both the metadata and the exact binary payload; no pickle or file paths."""
    line = stream.readline(512)
    if not line:
        return None
    _require(line.endswith(b"\n"), "Invalid Act header length")
    header = json.loads(line, object_pairs_hook=unique_fields)
    reuse = isinstance(header, list) and len(header) in (6, 7) and header[-1] == "reuse"
    if reuse:
        header.pop()
        if len(header) == 5:
            _require(not allow_practice and _same_snapshot(header, previous), "Missing or stale Act snapshot")
        else:
            _require(allow_practice and header[5] in (rollout.VERSION, PPO_EVAL, PPO_TEST)
                     and _same_snapshot(header, previous), "Missing or stale PPO snapshot")
    _require(isinstance(header, list) and (len(header) == 5 or
             (allow_practice and len(header) == 6 and _valid_extension(header))), "Invalid Act header")
    size = _payload_size(header[3])
    # _trial rechecks the payload digest and creates a fresh policy for every game.
    data = previous[-1] if reuse else stream.read(size)
    _require(len(data) == size, "Truncated Act policy")
    return [*header, data]


pack_policy = act.pack
unpack_policy = act.unpack


def _seed_pool(holdout, ppo, ppo_eval, independent=False, *, combat=True, action=False):
    _require(sum((holdout, ppo, ppo_eval)) <= 1, "Conflicting map sets")
    if independent:
        _require(ppo_eval, "Independent panel requires frozen evaluation")
        return _ACTION_TEST_MAPS if action else COMBAT_TEST_MAPS if combat else PPO_TEST_MAPS
    if ppo_eval:
        return COMBAT_HOLDOUTS if combat else PPO_HOLDOUTS
    if ppo:
        return _ACTION_TRAINING if action else _COMBAT_TRAINING if combat else _PPO_TRAINING
    return HOLDOUTS if holdout else TRAINING_POOL


def _trial(play, call, request, *, holdout=False, campaign=False, ppo=False, ppo_eval=False, independent=False):
    seed, draw, network, version, digest, payload = request
    limit = max(species.SIZES) if campaign or holdout else NETWORKS
    if ppo or ppo_eval:
        _require(campaign and network == 0 and version in _PPO_VERSIONS,
                 "Invalid PPO request")
    _require(type(version) is int and isinstance(seed, str)
             and seed in _seed_pool(holdout, ppo, ppo_eval, independent, combat=version >= act.COMBAT_VERSION,
                                    action=version in _ACTION_VERSIONS)
             and type(draw) is int and 0 <= draw < 2**32
             and (not independent or _test_draw(seed, draw))
             and type(network) is int and 0 <= network < limit, "Invalid Act request")
    size = _payload_size(version)
    if isinstance(payload, bytes):
        data = payload
    else:
        _require(isinstance(payload, str) and len(payload) == 4 * ((size + 2) // 3), "Invalid Act request")
        data = base64.b64decode(payload, validate=True)
    _require(len(data) == size, "Wrong Act policy version or length")
    _require(sha256(data).hexdigest() == digest, "Act weight digest mismatch")
    model = unpack_policy(data)
    if isinstance(model, act.EmbeddingPolicy):
        model.freeze_embeddings()
    try:
        case = play(call, model, seed, draw, network=network)
    except (ValueError, RuntimeError) as exc:
        if independent:
            raise EvaluationFailure(seed, draw, exc) from exc
        raise
    return [case, sha256(pack_policy(model)).hexdigest()]


def _gradient_digest(case, weights, count, data):
    # A result must travel with its exact draw, slot, outcome, trajectory and policy.
    metadata = json.dumps([PRACTICE, case, weights, count], sort_keys=True, allow_nan=False).encode()
    return sha256(metadata + data).hexdigest()


def pack_gradient(case, weights, gradient):
    gradient.validate()
    count = gradient.decisions
    _require(0 <= count <= case["steps"], "Invalid practice decision count")
    data = gradient.values.astype("<f8", copy=False).tobytes()
    return [count, base64.b64encode(data).decode("ascii"), _gradient_digest(case, weights, count, data)]


def _unpack_gradient(case, weights, payload):
    _require(isinstance(payload, list) and len(payload) == 3, "Invalid practice gradient")
    count, encoded, digest = payload
    _require(type(count) is int and 0 <= count <= case["steps"]
             and isinstance(encoded, str) and len(encoded) == GRADIENT_CHARS, "Invalid practice payload")
    data = base64.b64decode(encoded, validate=True)
    _require(len(data) == GRADIENT_BYTES and digest == _gradient_digest(case, weights, count, data),
             "Invalid practice gradient digest")
    values = np.frombuffer(data, dtype="<f8").reshape(GRADIENT_SHAPE).astype(np.float64, copy=True)
    gradient = Gradient(values=values, decisions=count)
    gradient.validate()
    return gradient


def _model_id(value):
    return re.fullmatch("[A-Za-z0-9_.-]{1,128}", _name(value))


def validate_case(case, *, legacy=False, holdout=False, stage_number=1, campaign_stage=False,
                  ppo=False, ppo_eval=False, independent=False, action=False):
    """Reject incomplete or contradictory results before publishing progress."""
    from .training.act_reward import validate_reward

    seeds = _seed_pool(holdout, ppo, ppo_eval, independent, action=action)
    if ppo or ppo_eval:
        _require(not legacy and isinstance(case, dict) and case.get("network") == 0
                 and (campaign_stage or "acts" in case), "Expected a PPO campaign")
    if not legacy and not holdout and isinstance(case, dict) and "acts" in case:
        from .campaign import validate_training
        return validate_training(case, ppo=ppo, ppo_eval=ppo_eval, independent=independent, action=action)

    fields = {"network", "seed", "draw", "opening", "outcome", "boss", "fights", "points", "steps",
              "route", "hp", "max_hp", "deck", "relics", "trace_sha256"}
    if not legacy:
        fields.update(("fitness", "elites", "damage_bonus"))
    _require(isinstance(case, dict) and case.keys() == fields, "Invalid Act case fields")
    limit = max(species.SIZES) if campaign_stage or holdout else NETWORKS
    _require(_number(case["network"]) < limit and isinstance(case["seed"], str) and case["seed"] in seeds
             and (not independent or _test_draw(case["seed"], case["draw"]))
             and _number(case["draw"]) < 2**32 and _model_id(case["boss"]) and _model_id(case["opening"])
             and re.fullmatch("[0-9a-f]{64}", _name(case["trace_sha256"])), "Invalid Act case identity")
    route = case["route"]
    steps = _number(case["steps"])
    _require(steps <= (CAMPAIGN_STEPS if campaign_stage else ACT_STEPS), "Exceeded Act step budget")
    max_rows = act_map.max_rows(stage_number - 1)
    _require(isinstance(route, list) and 1 <= len(route) <= max_rows
             and len(route) <= steps
             and 1 <= _number(case["fights"]) <= len(route), "Invalid Act route")
    # The pilot checks the boss against the native graph before reporting it.
    # Acts 2 and 3 can end early or extend one boss beyond the fixed grid.
    boss_row = max_rows
    if (stage_number in (2, 3) and act_map._ROWS - (stage_number - 1) <= len(route) < max_rows
            and isinstance(route[-1], dict) and route[-1].get("point_type") == "Boss"):
        boss_row = len(route)
    for i, node in enumerate(route, 1):
        _require(isinstance(node, dict) and node.keys() == {"row", "col", "point_type"},
                 "Invalid route node")
        col, row = _coord(node)
        kind = node["point_type"]
        _require(row == i and 0 <= col < act_map.ACTIONS and kind in act_map._ROOMS
                 and (kind == "Boss") == (row == boss_row),
                 f"Invalid route step on {case['seed']}, draw {case['draw']}, act {stage_number}, step {i}")
        if i > 1 and kind != "Boss":
            _require(abs(col - route[i - 2]["col"]) <= 1, "Disconnected route step")
    points = _number(case["points"])
    won = case["outcome"] == "boss_clear"
    abandoned = (case["outcome"] == "abandoned" and campaign_stage and (ppo or ppo_eval)
                 and stage_number == 3 and route[-1]["point_type"] == "Unknown" and case["damage_bonus"] == 0)
    _require((abandoned or case["outcome"] in ("death", "boss_clear")) and points <= 10000
             and (not won or (route[-1]["point_type"] == "Boss" and points > 0))
             and _number(case["hp"]) <= _number(case["max_hp"]) > 0
             and (case["hp"] > 0) is won, "Invalid Act outcome")
    if not legacy:
        validate_reward(case)
    _require(isinstance(case["deck"], list) and case["deck"] and isinstance(case["relics"], list)
             and all(_model_id(r) for r in case["relics"]),
             "Invalid Act inventory")
    for card in case["deck"]:
        _require(isinstance(card, dict) and card.keys() == {"model_id", "upgrades"}
                 and _model_id(card["model_id"]) and _number(card["upgrades"]) >= 0,
                 "Invalid Act deck card")


def run_population(runtime, population, draw, progress, cancelled, *, seeds=SEEDS):
    """Snapshot all weights, then publish each verified result on the caller thread."""
    lanes = runtime if isinstance(runtime, _Lanes) else None
    sizes = species.SIZES if lanes and lanes.campaign else (NETWORKS,)
    _require(isinstance(population, list) and len(population) in sizes, "Invalid Act population size")
    _require(type(draw) is int and 0 <= draw < 2**32, "Expected an unsigned 32-bit draw")
    widths = CAMPAIGN_WIDTHS if lanes and lanes.campaign else (2,)
    _require(len(seeds) == len(set(seeds)) in widths and set(seeds) <= set(TRAINING_POOL),
             "Expected a distinct set of training maps")
    return _run_trials(runtime, dict(enumerate(population)), draw, progress, cancelled, seeds)


def run_practice(runtime, population, seed, draw, progress, cancelled):
    """Collect outcome and readout evidence on one common training map. Weights stay frozen."""
    _require(isinstance(runtime, _Lanes) and runtime.campaign and runtime.lanes
             and isinstance(population, list) and len(population) in species.SIZES
             and all(type(model) is act.MenuPolicy for model in population)
             and seed in TRAINING_POOL and type(draw) is int and 0 <= draw < 2**32,
             "Expected pooled campaign practice with v4 policies and one training map")
    return _run_trials(runtime, dict(enumerate(population)), draw, progress, cancelled, (seed,), practice=True)


def run_rollouts(runtime, model, schedule, progress, cancelled, *, reserves=(), critic=None, pairs_per_area=0,
                 pair_version=counterfactual.VERSION):
    """Play independent draws using one frozen policy. Preserve schedule order for training."""
    attempts = [] if ppo_profile.active() else None
    if attempts is not None:
        started = perf_counter()
    combat = isinstance(model, act.CombatPolicy)
    action = isinstance(model, act.ActionPolicy)
    training = _seed_pool(False, True, False, combat=combat, action=action)
    pool = ACTION_POOL if action else COMBAT_POOL if combat else PPO_POOL
    _require(isinstance(runtime, _Lanes) and runtime.campaign and runtime.lanes
             and type(model) in _PPO_MODELS and isinstance(schedule, (list, tuple))
             and 1 <= len(schedule) <= 100
             and all(isinstance(item, (list, tuple)) and len(item) == 2
                     and item[0] in training and type(item[1]) is int and 0 <= item[1] < 2**32
                     for item in schedule)
             and len({draw for _, draw in schedule}) == len(schedule), "Invalid PPO rollout schedule")
    pairs = tuple((seed, draw) for seed, draw in schedule)
    _require(pair_version in counterfactual.VERSIONS
             and (not pairs_per_area or (pair_version in counterfactual.V10_PROTOCOLS) == (type(model) is act.V10Policy))
             and type(pairs_per_area) is int and 0 <= pairs_per_area <= len(pairs) // 2
             and (not pairs_per_area or runtime.mixed and critic is not None and action),
             "Counterfactual collection requires a matching mixed policy and replay protocol")
    _require(len(reserves) <= PPO_RESERVES and all(len(batch) == len(pairs) and
             all(seed in pool and type(draw) is int and 0 <= draw < 2**32 for seed, draw in batch)
             for batch in reserves), "Invalid PPO reserve schedule")
    order = {draw: i for batch in (pairs, *reserves) for i, (_, draw) in enumerate(batch)}
    _require(len(order) == len(pairs) * (1 + len(reserves)), "Duplicate PPO draw")
    fallback = {draw: batch[i] for prev, batch in zip((pairs, *reserves), reserves)
                for i, (_, draw) in enumerate(prev)}
    try:
        paired = {draw: pair_version for draw, index in order.items() if index < pairs_per_area * 2}
        rows = _run_trials(runtime, {0: model}, None, progress, cancelled, (), rollouts=pairs, fallback=fallback,
                           critic=critic, attempts=attempts, paired=paired)
    finally:
        if attempts is not None:
            joined = perf_counter()
            ppo_profile.record("rollout", joined - started)
            if attempts:
                _record_attempts(attempts, runtime.workers)
    if critic is not None:
        if attempts is not None:
            waiting = perf_counter()
        rows = [(case, pending.result()) for case, pending in rows]
        if attempts is not None:
            # Encoder work overlaps the rollout. Only this final wait adds wall time.
            ppo_profile.record("replay_wait", perf_counter() - waiting)
            for _, prepared in rows:
                for name, value in (prepared.timing or {}).items():
                    ppo_profile.record(name, value)
    return sorted(rows, key=lambda row: order[row[0]["draw"]])


def _record_attempts(attempts, workers):
    """Account for every attempted slot, including failed exchanges and parked worker capacity."""
    attempts.sort(key=lambda span: span[1])
    start, finish = attempts[-1]
    durations = [end - begin for begin, end in attempts]
    # Time spent with only the final attempt running. A retry can start after a gap.
    tail = finish - max(start, attempts[-2][1] if len(attempts) > 1 else start)
    ppo_profile.record("worker_tail", tail if workers > 1 else 0)
    ppo_profile.record("worker_capacity", workers * (finish - min(begin for begin, _ in attempts)))
    ppo_profile.record("worker_busy", sum(durations))
    ppo_profile.record("trial_max", max(durations))
    ppo_profile.record("attempts", len(attempts))


@lru_cache(maxsize=len(PPO_GROUP_IDS))
def evaluation_group(group):
    """Stable nested stages for both the frozen CLI and rotating development checks."""
    _require(type(group) is int and group in PPO_GROUP_IDS, "Invalid V8 evaluation group")
    prefix = f"SPIREQ{group - 1}"
    members = (seed for seed in _GROUP_MAPS if seed.startswith(prefix))
    return tuple(sorted(members, key=lambda seed: sha256(seed.encode("ascii")).digest()))


def evaluation_panel(model, *, fresh=False, group=None, per_group=None):
    """Keep staged V8 groups, the reserved final check and longitudinal comparisons disjoint."""
    _require(type(fresh) is bool and (not fresh or isinstance(model, act.ActionPolicy)), "Invalid fresh panel")
    if group is not None:
        _require(not fresh and isinstance(model, act.ActionPolicy)
                 and type(group) is int and group in PPO_GROUP_IDS
                 and type(per_group) is int and per_group in PPO_GROUP_SIZES, "Invalid V8 evaluation group")
        return evaluation_group(group)[:per_group]
    _require(per_group is None, "A staged sample requires a group")
    if fresh:
        return FRESH_MAPS
    return COMBAT_TEST_MAPS if isinstance(model, act.CombatPolicy) else PPO_TEST_MAPS


def run_ppo_holdout(lanes, model, draw, progress, cancelled, *, independent=False, fresh=False,
                    group=None, per_group=None):
    """Evaluate one frozen actor on every held-out campaign, without recording trajectories."""
    _require(isinstance(lanes, _Lanes) and lanes.campaign and lanes.lanes
             and type(model) in _PPO_MODELS
             and type(draw) is int and 0 <= draw < 2**32,
             "Invalid PPO evaluation")
    _require(type(independent) is bool and (not independent or draw in PPO_TEST_DRAWS),
             "Invalid independent evaluation draw")
    _require(independent or fresh is False, "Fresh maps require independent evaluation")
    _require((group is None and per_group is None) or (independent and draw == PPO_GROUP_DRAW),
             "Staged groups require a fixed independent draw")
    panel = (evaluation_panel(model, fresh=fresh, group=group, per_group=per_group) if independent else
             _seed_pool(False, False, True, combat=isinstance(model, act.CombatPolicy)))
    rows = _run_trials(lanes, {0: model}, draw, progress, cancelled, panel, ppo_eval=True, independent=independent)
    return _ordered_panel(rows, panel)


def _ordered_panel(rows, panel):
    by_seed = {row["seed"]: row for row in rows}
    _require(len(rows) == len(by_seed) == len(panel) and by_seed.keys() == set(panel), "Incomplete PPO panel")
    return [by_seed[seed] for seed in panel]


def run_generalization(lanes, model, panel, progress, cancelled):
    """Use the existing pinned builds with separate evaluation-only workers for each area."""
    _require(isinstance(lanes, _Lanes) and lanes.mixed and lanes.lanes and type(model) is act.V10Policy
             and len(panel) == len(set(panel)) == 50 and _GROUP_MAPS.issuperset(panel),
             "Expected mixed V10 development assessment")
    result = {}
    total = len(panel) * len(lanes.hosts)
    for index, (runtime, area) in enumerate(lanes.hosts):
        if cancelled.is_set():
            raise InterruptedError

        def report(done, count, case):
            progress(index * count + done, total, case)

        # Never send independent seeds to a training pipe. The outer owner
        # retains both builds and the read lease until these lanes close.
        with _Lanes(runtime, lanes.workers // len(lanes.hosts), campaign=True, returning_area=area) as pool:
            rows = _run_trials(pool, {0: model}, PPO_GROUP_DRAW, report, cancelled, panel,
                               ppo_eval=True, independent=True)
            result[area] = _ordered_panel(rows, panel)
    return result


def _run_trials(runtime, models, draw, progress, cancelled, seeds, *, practice=False, rollouts=None,
                ppo_eval=False, independent=False, fallback=None, critic=None, attempts=None, paired=()):
    """Schedule validated slots and maps, preserving the original slot for single-model panels."""
    lanes = runtime if isinstance(runtime, _Lanes) else None
    if cancelled.is_set():
        raise InterruptedError
    returning = lanes.returning_area if lanes else None
    _require(not returning or (independent and ppo_eval and not rollouts and not practice),
             "Returning player requires independent evaluation")
    if lanes and lanes.mixed:
        _require(not independent and not practice and models.keys() == {0}
                 and type(models[0]) in (act.ActionPolicy, act.V10Policy)
                 and ((ppo_eval and not rollouts and seeds == COMBAT_HOLDOUTS)
                      or (rollouts and not ppo_eval and len(rollouts) % len(MIXED_AREAS) == 0
                          and all(seed in ACTION_POOL for seed, _ in rollouts))),
                 "Expected mixed action policy rollouts or recurring campaign evaluation")
    hosts = lanes.hosts if lanes else ((runtime, None),)
    for (root, directory, digest), area in hosts:
        bridge.verify_sources(directory, act=True, campaign=bool(lanes and lanes.campaign), returning_area=area)
        _require(bridge._host_digest(directory) == digest, "Act host changed after startup")
    if not lanes:
        bridge.verified_runtime(root)
    def snapshot(model):
        data = pack_policy(model)
        return payload_version(data), sha256(data).hexdigest(), data if lanes else base64.b64encode(data).decode("ascii")

    if lanes and len(models) > 1:
        with ThreadPoolExecutor(max_workers=4) as pool:
            weights = dict(zip(models, pool.map(snapshot, models.values()), strict=True))
    else:
        weights = {slot: snapshot(model) for slot, model in models.items()}

    evidence = bool(rollouts or practice)
    if critic is not None:
        from .training.ppo import prepare_shared
        encoders = lanes.replay_pool(weights[0][2])
    extension = PPO_TEST if independent else PPO_EVAL if ppo_eval else None
    if evidence:
        extension = rollout.VERSION if rollouts else PRACTICE

    def execute(index, seed, network, trial_draw=draw):
        if cancelled.is_set():
            raise InterruptedError
        version, expected, payload = weights[network]
        request = [seed, trial_draw, network, version, expected]
        branch = trial_draw in paired
        if extension:
            request.append(paired[trial_draw] if branch else extension)
        request.append(payload)
        if lanes and lanes.mixed:
            validate_mixed_request(request)
        try:
            if lanes:
                reply = lanes.send(index, request)
            else:
                with bridge._lane(root, directory, act=True) as send:
                    reply = send(request)
        except InterruptedError:
            raise
        except (RuntimeError, OSError) as exc:
            if lanes and lanes.campaign:
                lanes.recycle(index, exc)
            if independent:
                return dict(seed=seed, draw=trial_draw, outcome="invalid", reason="worker_exchange")
            if ppo_eval:
                return dict(seed=seed, outcome="invalid")
            raise TrialFailure(seed, trial_draw, network) from exc
        timing = None
        if branch:
            _require(isinstance(reply, list) and len(reply) in (4, 5), "Missing counterfactual envelope")
            alternate = reply[3]
            _require(alternate is None or isinstance(alternate, list), "Invalid counterfactual envelope")
            if len(reply) == 5:
                timing = ppo_profile.pair_metrics(reply[4], played=bool(alternate))
            reply = reply[:3]
            if alternate is None:
                lanes.recycle(index, RuntimeError("Incomplete alternative"))
        elif rollouts and isinstance(reply, list) and len(reply) == 4:
            timing = ppo_profile.worker_metrics(reply[3])
            reply = reply[:3]
        _require(isinstance(reply, list) and len(reply) == (3 if evidence else 2) and reply[1] == expected,
                 "Wrong Act weight digest returned by restricted worker")
        case = reply[0]
        if independent and isinstance(case, dict) and case.get("outcome") == "invalid":
            _require(case.keys() == {"seed", "draw", "outcome", "reason"} and case["seed"] == seed
                     and type(case["draw"]) is int and case["draw"] == trial_draw
                     and case["reason"] in EvaluationFailure.REASONS, "Invalid evaluation failure")
            lanes.recycle(index, RuntimeError(case["reason"]))
            return case
        _require(isinstance(case, dict) and ("acts" in case) == bool(lanes and lanes.campaign),
                 "Unexpected training horizon")
        validate_case(case, ppo=bool(rollouts), ppo_eval=ppo_eval, independent=independent,
                      action=version in _ACTION_VERSIONS)
        _require((case["seed"], case["draw"], case["network"]) == (seed, trial_draw, network),
                 "Wrong Act case returned by restricted worker")
        if rollouts:
            if critic is not None:
                options = dict(profile=True, timing=timing) if attempts is not None else {}
                if branch:
                    options["paired"] = alternate
                    if paired[trial_draw] != counterfactual.VERSION:
                        options["pair_version"] = paired[trial_draw]
                return case, encoders.submit(prepare_shared, case, expected, reply[2], critic, **options)
            return case, rollout.unpack(case, expected, reply[2], models[network])
        return (case, _unpack_gradient(case, expected, reply[2])) if practice else case

    def timed_execute(*args):
        # The training thread reads these spans only after the executor has joined.
        started = perf_counter()
        try:
            return execute(*args)
        finally:
            attempts.append((started, perf_counter()))

    task = timed_execute if attempts is not None else execute
    # Interleave seeds to spread costly maps and reduce the tail of each batch.
    schedule = ((seed, slot) for slot, seed in product(models, seeds)) if lanes else product(seeds, models)
    total = len(seeds) * len(models)
    pair_maps = tuple(seeds) if lanes and not lanes.campaign and len(models) > 1 and len(seeds) == 2 else ()
    if pair_maps:
        # Start the longest games first when repeating a panel. Step counts
        # affect dispatch order only. Never reuse actions or trial results.
        schedule = [(pair_maps[(position + turn) % 2], slot)
                    for turn in range(2) for position, slot in enumerate(models)]
        steps = lanes.previous_steps
        if steps.keys() == set(schedule):
            schedule.sort(key=steps.__getitem__, reverse=True)
        else:
            steps = {}
    if rollouts:
        schedule = ((seed, 0, trial_draw) for seed, trial_draw in rollouts)
        total = len(rollouts)
    cases = []
    workers = lanes.workers if lanes else _WORKERS
    with ThreadPoolExecutor(max_workers=workers) as pool:
        # A cold host costs more than a warm generation. Keep exhausted lanes
        # parked and restart the group together when capacity runs low.
        grouped = lanes is not None and lanes.campaign and workers > 1
        # Each area has its own queue. A retry keeps the slot's area even when
        # the other area's workers are faster or a host needs recycling.
        groups = len(hosts)
        queues = [deque() for _ in hosts]
        for position, args in enumerate(schedule):
            queues[position % groups].append(args)
        indices = [range(group, workers, groups) for group in range(groups)]
        available = [list(group) for group in indices]
        recycle = []
        for group, slots in enumerate(indices):
            if grouped and fallback:
                # Avoid a cold start when 75% of the lanes can finish the schedule.
                warm = [i for i in slots if 0 < lanes.lanes[i]["count"] < LANE_LIMIT]
                if (4 * len(warm) >= 3 * len(slots)
                        and sum(LANE_LIMIT - lanes.lanes[i]["count"] for i in warm) >= len(queues[group])):
                    available[group] = warm
            if grouped and any(lanes.lanes[i]["count"] >= LANE_LIMIT for i in available[group]):
                recycle.extend(pool.submit(lanes.recycle, i) for i in slots)
        for future in recycle:
            future.result()
        pending = {}
        preferred = {}
        while len(cases) < total:
            if cancelled.is_set():
                raise InterruptedError
            for group, queue in enumerate(queues):
                free = available[group]
                if queue and not free and not any(i % groups == group for i in pending.values()):
                    # All lanes in this area failed or hit the lifetime cap.
                    free.extend(indices[group])
                while free and queue:
                    index = free.pop()
                    # Keep similarly sized work on the same pipe for weight
                    # reuse. Any idle lane can still take the second map.
                    args = preferred.get(index)
                    if args is not None and args in queue and (not steps or steps[args] >= 0.92 * steps[queue[0]]):
                        queue.remove(args)
                    else:
                        args = queue.popleft()
                    pending[pool.submit(task, index, *args)] = index
            done, _ = wait(pending, return_when=FIRST_COMPLETED)
            for future in done:
                index = pending.pop(future)
                group = index % groups
                try:
                    result = future.result()
                except TrialFailure as failure:
                    if not fallback or failure.draw not in fallback:
                        raise
                    # Park this failed process. Put its preassigned spare on
                    # the next warm lane to finish.
                    seed, new_draw = fallback[failure.draw]
                    # Log only scheduler data so a failed slot can be identified
                    # even when its restricted worker exited without a result.
                    logging.getLogger(__name__).warning(
                        "Replacing %s trial %s draw %d (actor %s) with %s draw %d",
                        hosts[group][1] or "original", failure.seed, failure.draw,
                        weights[failure.network][1], seed, new_draw)
                    queues[group].appendleft((seed, failure.network, new_draw))
                    continue
                if not grouped or lanes.lanes[index]["count"] < LANE_LIMIT:
                    available[group].append(index)
                if pair_maps:
                    other = pair_maps[1] if result["seed"] == pair_maps[0] else pair_maps[0]
                    preferred[index] = (other, result["network"])
                if cancelled.is_set():
                    raise InterruptedError
                cases.append(result)
                progress(len(cases), total, result[0] if evidence else result)
    if cancelled.is_set():
        raise InterruptedError
    if pair_maps:
        lanes.previous_steps = {(case["seed"], case["network"]): case["steps"] for case in cases}
    return cases
