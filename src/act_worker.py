"""Act 1 population bridge. Each trial owns a fresh restricted pilot process."""

import base64
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from hashlib import sha256
from itertools import product
import re

import numpy as np

from src import benchmark_worker as bridge
from src.training import act_map, act_policy as act
from src.training.act_one import _require
from src.training.room_choices import _coord
from src.training.two_fights import _name, _number
from tests.linked_diagnostic import SEEDS


NETWORKS = 25
_WORKERS = 4
_HIDDEN = 48
POLICY_BYTES = 8 * ((act.INPUTS + 1) * _HIDDEN + (_HIDDEN + 1) * act.ACTIONS)
ENCODED_SIZE = 4 * ((POLICY_BYTES + 2) // 3)


def prepared(root):
    return bridge.prepared(root, act=True)


def pack_policy(model: act.NeuralPolicy) -> bytes:
    """Act weights only: w1, b1, w2, b2 in C order, little-endian float64."""
    _require(type(model) is act.NeuralPolicy
             and model._topology() == (act.INPUTS, _HIDDEN, act.ACTIONS)
             and all(type(p) is np.ndarray and p.dtype == np.float64 for p in model._parameters()),
             "Expected a finite float64 Act policy with 48 hidden units")
    return b"".join(p.astype("<f8", copy=False).tobytes() for p in model._parameters())


def unpack_policy(data: bytes) -> act.NeuralPolicy:
    _require(type(data) is bytes and len(data) == POLICY_BYTES, "Invalid Act weight size")
    values = np.frombuffer(data, dtype="<f8")
    _require(np.isfinite(values).all(), "Nonfinite Act weights")
    model = act.policy(0)
    offset = 0
    for p in model._parameters():
        p[:] = values[offset:offset + p.size].reshape(p.shape)
        offset += p.size
    _require(offset == values.size, "Incompatible Act policy layout")
    return model


def _trial(play, call, request):
    seed, draw, network, version, digest, payload = request
    _require(seed in SEEDS and type(draw) is int and 0 <= draw < 2**32
             and type(network) is int and 0 <= network < NETWORKS
             and type(version) is int and version == act.VERSION
             and isinstance(payload, str) and len(payload) == ENCODED_SIZE, "Invalid Act request")
    data = base64.b64decode(payload, validate=True)
    _require(sha256(data).hexdigest() == digest, "Act weight digest mismatch")
    model = unpack_policy(data)
    case = play(call, model, seed, draw, network=network)
    return [case, sha256(pack_policy(model)).hexdigest()]


def _model_id(value):
    return re.fullmatch("[A-Za-z0-9_.-]{1,128}", _name(value))


def validate_case(case):
    """Reject incomplete or contradictory results before publishing progress."""
    fields = {"network", "seed", "draw", "opening", "outcome", "boss", "fights", "points", "steps",
              "route", "hp", "max_hp", "deck", "relics", "trace_sha256"}
    _require(isinstance(case, dict) and case.keys() == fields, "Invalid Act case fields")
    _require(_number(case["network"]) < NETWORKS and case["seed"] in SEEDS
             and _number(case["draw"]) < 2**32 and _model_id(case["boss"]) and _model_id(case["opening"])
             and re.fullmatch("[0-9a-f]{64}", _name(case["trace_sha256"])), "Invalid Act case identity")
    route = case["route"]
    _require(isinstance(route, list) and 1 <= len(route) <= act_map._ROWS
             and len(route) <= _number(case["steps"]) <= 1600
             and 1 <= _number(case["fights"]) <= len(route), "Invalid Act route")
    for i, node in enumerate(route, 1):
        _require(isinstance(node, dict) and node.keys() == {"row", "col", "point_type"},
                 "Invalid route node")
        col, row = _coord(node)
        kind = node["point_type"]
        _require(row == i and 0 <= col < act_map.ACTIONS and kind in act_map._ROOMS
                 and (kind == "Boss") == (row == act_map._ROWS), "Invalid route step")
        if i > 1 and kind != "Boss":
            _require(abs(col - route[i - 2]["col"]) <= 1, "Disconnected route step")
    points = _number(case["points"])
    won = case["outcome"] == "boss_clear"
    _require(case["outcome"] in ("death", "boss_clear") and points <= 10000
             and (not won or (route[-1]["point_type"] == "Boss" and points > 0))
             and _number(case["hp"]) <= _number(case["max_hp"]) > 0
             and (case["hp"] > 0) is won, "Invalid Act outcome")
    _require(isinstance(case["deck"], list) and case["deck"] and isinstance(case["relics"], list)
             and all(_model_id(r) for r in case["relics"]),
             "Invalid Act inventory")
    for card in case["deck"]:
        _require(isinstance(card, dict) and card.keys() == {"model_id", "upgrades"}
                 and _model_id(card["model_id"]) and _number(card["upgrades"]) >= 0,
                 "Invalid Act deck card")


def run_population(runtime, population, draw, progress, cancelled):
    """Snapshot all weights, then publish each verified result on the caller thread."""
    _require(isinstance(population, list) and len(population) == NETWORKS, "Expected 25 Act policies")
    _require(type(draw) is int and 0 <= draw < 2**32, "Expected an unsigned 32-bit draw")
    if cancelled.is_set():
        raise InterruptedError
    root, directory, digest = runtime
    bridge.verify_sources(directory, act=True)
    _require(bridge._host_digest(directory) == digest, "Act host changed after startup")
    bridge.verified_runtime(root)
    weights = []
    for model in population:
        data = pack_policy(model)
        weights.append((sha256(data).hexdigest(), base64.b64encode(data).decode("ascii")))

    def execute(seed, network):
        if cancelled.is_set():
            raise InterruptedError
        expected, payload = weights[network]
        with bridge._lane(root, directory, act=True) as send:
            reply = send([seed, draw, network, act.VERSION, expected, payload])
        _require(isinstance(reply, list) and len(reply) == 2 and reply[1] == expected,
                 "Wrong Act weight digest returned by restricted worker")
        case = reply[0]
        validate_case(case)
        _require((case["seed"], case["draw"], case["network"]) == (seed, draw, network),
                 "Wrong Act case returned by restricted worker")
        return case

    schedule = product(SEEDS, range(NETWORKS))
    total = len(SEEDS) * NETWORKS
    cases = []
    with ThreadPoolExecutor(max_workers=_WORKERS) as pool:
        pending = set()
        while len(cases) < total:
            if cancelled.is_set():
                raise InterruptedError
            while len(pending) < _WORKERS and len(cases) + len(pending) < total:
                pending.add(pool.submit(execute, *next(schedule)))
            done, pending = wait(pending, return_when=FIRST_COMPLETED)
            for future in done:
                case = future.result()
                if cancelled.is_set():
                    raise InterruptedError
                cases.append(case)
                progress(len(cases), total, case)
    if cancelled.is_set():
        raise InterruptedError
    return cases
