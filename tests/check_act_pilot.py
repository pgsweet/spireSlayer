"""Opt-in Act 1 pilot. One restricted Windows worker per attempt, no training."""

import argparse
import base64
from collections import Counter
from hashlib import sha256
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from src.training.act_one import _combat, _require, boss_result
from src.training.act_policy import encode_act, policy
from src.training.rewards import ActOneTrial
from src.training.room_choices import _coord
from src.training.two_fights import _credit, _enemy_roster, _link
from src.benchmark_worker import _lane, pack_policy, unpack_policy
from tests.check_divine_catalog import BUILD, RUNS, verified_runtime
from tests.check_linked import verify_decision
from tests.check_linked_build import build, verify_sources
from tests.linked_diagnostic import SEEDS


def play(call, model, seed, draw, *, verbose=False, limit=1600):
    hello = call("hello")
    _require(hello["server"] == "sts2-native-sim-godot" and hello["protocol_version"] == 1
             and hello["observation_schema_version"] == 2 and hello["certifying"] is False
             and hello["supported_subset"] == "Ironclad A0 Act 1 pilot v1"
             and hello["methods"] == ["hello", "run_reset", "run_step", "close"]
             and all(hello["game_build"][k] == v for k, v in BUILD.items()), "Wrong pilot host")
    rng = np.random.default_rng(draw)
    frames, route, decisions = [], [], Counter()
    ledger = ActOneTrial()
    legal = choice = roster = boss_start = None
    fights = 0
    trace = sha256()
    for i in range(limit + 1):
        if not i:
            frame = call("run_reset", dict(game_build=BUILD, seed=seed, character="IRONCLAD",
                         ascension=0, encounter="first", current_hp=80, max_hp=80, deck=[],
                         use_character_starting_loadout=True))
            verify_decision(frame, neural=True)
        else:
            frame = call("run_step", dict(action_id=choice))
            _require(frame["transition"]["action_id"] == choice, "Wrong step acknowledged")
        frames.append(frame)
        trace.update(json.dumps([choice, frame["state_hash"], frame.get("enemy_outcomes")],
                                sort_keys=True, allow_nan=False).encode())
        action, legal = _link(frames, i, legal, allow_prompt=True)
        obs = frame["observation"]
        kind = obs["decision"]["kind"]
        state = frame["scoring_features"]
        _require(obs["run"]["seed"] == seed and all(obs["game_build"][k] == v for k, v in BUILD.items())
                 and type(state["act_index"]) is int and state["act_index"] == 0
                 and state["character"] == "IRONCLAD", "Wrong run")
        if not i:
            _require(kind == "map_choice", "Expected opening map")
            first = obs["map"]
            if verbose:
                print(seed, first["boss"], len(first["points"]), "nodes", file=sys.stderr, flush=True)
        if action and action["kind"] == "choose_map":
            node = action["parameters"]
            route.append(node)
            if node["point_type"] == "Boss":
                _require(kind == "combat_action", "Boss did not start")
                boss_start = i - 1
        if route:
            _require((state["map_col"], state["map_row"]) == _coord(route[-1])
                     and state["act_floor"] == route[-1]["row"] + 1, "Wrong room")
        if kind == "map_choice":
            path = obs["map"]
            _require([_coord(p) for p in path["visited"]] == list(map(_coord, route))
                     and path["points"] == first["points"] and path["boss"] == first["boss"],
                     "Map or path changed")
        if kind == "run_terminal":
            _require(route and roster is None and boss_start is None and obs["terminal"] and not legal
                     and type(state["current_hp"]) is int and state["current_hp"] == 0,
                     "Unconfirmed noncombat death")
            return dict(seed=seed, draw=draw, outcome="death", boss=first["boss"], fights=fights,
                        points=ledger.enemy_points, route=route, actions=decisions, steps=i,
                        trace_sha256=trace.hexdigest())
        if "combat" in obs:
            if roster is None:
                _require(action and action["kind"] == "choose_map", "Unexpected combat entry")
                roster = _enemy_roster(obs)
                _require(roster, "Missing initial enemies")
                fights += 1
            for key, name in _enemy_roster(obs).items():
                _require(roster.setdefault(key, name) == name, "Reused combat ID")
            won = None if obs.get("outstanding_choice") else _combat(obs, legal)
            if won is not None:
                _credit(ledger, fights, roster, frame)
                _require((state["current_hp"] > 0) is won, "Inconsistent player result")
                roster = None
                if boss_start is not None:
                    _require(boss_result(frames[boss_start:], validate_prompt=encode_act) is won,
                             "Boss check disagrees")
                    _require(not won or any(e["outcome"] == "defeated" for e in frame["enemy_outcomes"]),
                             "No confirmed boss-room defeat")
                if not won or boss_start is not None:
                    return dict(seed=seed, draw=draw, outcome="boss_clear" if won else "death",
                                boss=first["boss"], fights=fights, points=ledger.enemy_points,
                                route=route, actions=decisions, steps=i, trace_sha256=trace.hexdigest())
                choice = "generate_room_rewards"
                if i == limit:
                    break
                continue
            _require("enemy_outcomes" not in frame, "Premature outcome")
        else:
            _require(roster is None and boss_start is None, "Abandoned combat")
        if i == limit:
            break
        choice = encode_act(frame).sample(model, rng)
        selected = legal[choice]
        decisions[selected["kind"]] += 1
        if verbose and kind != "combat_action":
            print(i, choice, file=sys.stderr, flush=True)
    raise ValueError("Act action budget exhausted; no result")


def pilot_request(call, request):
    seed, draw, network, data, verbose = request
    _require(seed in SEEDS and type(draw) is int and 0 <= draw < 2**32
             and type(network) is int and 0 <= network < 25 and type(verbose) is bool,
             "Invalid pilot request")
    parent = None if data is None else unpack_policy(base64.b64decode(data, validate=True))
    return play(call, policy(network, parent), seed, draw, verbose=verbose)


def check(root, *, network, draw, seeds, repeat, fresh, verbose):
    parent = None
    if not fresh:
        from src.dashboard import _read
        from src.linked_training import load
        models, state = load(RUNS / "simulator-dashboard/linked-training.bin", _read)
        parent = base64.b64encode(pack_policy(models[network])).decode("ascii")
        print("Combat initialization: generation", len(state["history"]), "slot", network, flush=True)
    verified_runtime(root)
    with TemporaryDirectory(dir=RUNS, prefix="act-") as temp:
        directory = Path(temp)
        build(directory, act=True)
        for seed in seeds:
            def execute():
                verify_sources(directory, act=True)
                with _lane(root, directory, act=True) as send:
                    return send([seed, draw, network, parent, verbose])

            result = execute()
            if repeat:
                _require(execute() == result, "Different pilot result on replay")
            print(json.dumps(result, allow_nan=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--isolated-simulator", type=Path, required=True)
    parser.add_argument("--network", type=int, choices=range(25), default=0)
    parser.add_argument("--draw", type=int, default=42)
    parser.add_argument("--seeds", nargs="+", choices=SEEDS, default=SEEDS)
    parser.add_argument("--repeat", action="store_true")
    parser.add_argument("--fresh", action="store_true")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()
    check(args.isolated_simulator, network=args.network, draw=args.draw, seeds=args.seeds,
          repeat=args.repeat, fresh=args.fresh, verbose=args.verbose)
