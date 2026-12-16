"""Evaluate a frozen Act 1 champion up to the Act 3 boss, never save or breed."""

import argparse
from contextlib import contextmanager
from hashlib import sha256
import json
from pathlib import Path

from src import act_worker, benchmark_worker
from src.frozen_champion import load_champion
from src.training import act_policy
from src.training.act_one import _require
from tests.check_divine_catalog import RUNS
from tests.check_linked_build import verify_sources
from tests.linked_diagnostic import SEEDS


@contextmanager
def prepared(root):
    with act_worker._read_lease(root), benchmark_worker.prepared(root, act=True, campaign=True) as runtime:
        yield runtime


def frozen_request(call, request):
    from tests.check_act_pilot import play

    def campaign(*args, **kwargs):
        return play(*args, **kwargs, campaign=True, limit=4800)

    return act_worker._trial(campaign, call, request)


def evaluate(runtime, model, info, seed, draw):
    root, directory, digest = runtime
    verify_sources(directory, act=True, campaign=True)
    _require(benchmark_worker._host_digest(directory) == digest, "Campaign host changed")
    data = act_worker.pack_policy(model)
    fingerprint = sha256(data).hexdigest()
    network = info["network"]
    with benchmark_worker._lane(root, directory, act=True, campaign=True) as send:
        result, after = send([seed, draw, network, act_policy.VERSION, fingerprint, data])
    _require(fingerprint == after and (result["seed"], result["draw"], result["network"])
             == (seed, draw, network), "Wrong frozen policy or trial")
    acts = result["acts"]
    _require(1 <= len(acts) <= 3 and [a["act"] for a in acts] == list(range(1, len(acts) + 1))
             and all(a["cleared"] is True for a in acts[:-1])
             and acts[-1]["trace_sha256"] == result["trace_sha256"], "Invalid campaign history")
    won = result["outcome"] == "victory"
    _require(result["outcome"] in ("victory", "death") and acts[-1]["cleared"] is won
             and (not won or len(acts) == 3) and (result["hp"] > 0) is won, "Invalid campaign result")
    for case in info["cases"]:
        if (seed, draw) == (case["seed"], case["draw"]):
            _require(acts[0]["trace_sha256"] == case["trace_sha256"], "Saved Act 1 trace did not match")
    return dict(result, generation=info["generation"], policy_sha256=fingerprint)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--isolated-simulator", type=Path, required=True)
    parser.add_argument("--history", type=Path, default=RUNS / "simulator-dashboard")
    parser.add_argument("--generation", type=int)
    parser.add_argument("--seeds", nargs="+", choices=SEEDS, default=SEEDS)
    parser.add_argument("--draw", type=int, help="override the recorded action draw")
    parser.add_argument("--repeat", action="store_true")
    args = parser.parse_args()
    model, info = load_champion(args.history, args.generation)
    draw = info["cases"][0]["draw"] if args.draw is None else args.draw
    if not 0 <= draw < 2**32:
        parser.error("Expected an unsigned 32-bit draw")
    with prepared(args.isolated_simulator) as runtime:
        for seed in args.seeds:
            result = evaluate(runtime, model, info, seed, draw)
            if args.repeat:
                _require(result == evaluate(runtime, model, info, seed, draw), "Campaign replay diverged")
            print(json.dumps(result, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
