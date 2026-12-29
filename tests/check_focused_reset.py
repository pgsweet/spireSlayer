"""Compare optimizer and prediction resets on disposable, matched Focused runs."""

import argparse
from dataclasses import replace
from functools import partial
import json
from pathlib import Path

from src import act_worker, ppo_checkpoint as store
from src.training import act_policy, counterfactual as cf, ppo
from src.training.act_one import _require
from tests.analyze_combat_grid import summary
from tests.check_divine_catalog import RUNS
from tests.check_learning import _load, _run
from tests.check_v10 import evaluate


def variants(state):
    fresh = ppo.initialize(state.actor)
    # update() makes a private copy before touching any weights.
    return {"intact": state, "reset_adam": replace(fresh, critic=state.critic, turn=state.turn),
            "warm": fresh}


def check_draws(runs, updates):
    draws = set()
    for run in runs:
        for n in range(1, updates + 1):
            for retry in range(act_worker.PPO_RESERVES + 1):
                slots = store.schedule(run, n, retry, history=[{}] * (n - 1), action=True, mixed=True)
                batch = {d for _, d in slots}
                _require(draws.isdisjoint(batch), "Overlapping training draws")
                draws.update(batch)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--isolated-simulator", required=True, type=Path)
    parser.add_argument("--history", type=Path, required=True)
    parser.add_argument("--folder", type=Path, required=True)
    parser.add_argument("--runs", type=int, nargs="+", required=True)
    parser.add_argument("--updates", type=int, choices=range(2, 101), default=6)
    parser.add_argument("--backend", choices=("cuda", "numpy"), default="numpy")
    args = parser.parse_args()
    folder = args.folder.resolve()
    _require(folder.parent == RUNS.resolve() and not folder.exists(), "Use a new directory under runs/")
    check_draws(args.runs, args.updates)
    parent, state, history, _ = store.Checkpoints(args.history).load()
    _require(parent not in args.runs and history and history[-1].get("focused"), "Expected a Focused source")
    folder.mkdir()
    actors = {"source": state.actor}
    original = ppo.pack(state)
    for run in args.runs:
        args.run_id = run
        first = None
        for mode, learner in variants(state).items():
            args.mode = mode
            name = f"{run}-{mode}"
            arm = folder / name
            arm.mkdir()
            _require(act_policy.pack(learner.actor) == act_policy.pack(state.actor), "Changed starting policy")
            _run(args, arm, learner, replay=(cf.V10_PER_AREA, cf.V10), update=partial(ppo.update, focused=True))
            with (arm / "results.jsonl").open() as log:
                _, *rows = map(json.loads, log)
            initial = rows[0]["cases"], rows[0]["pairs"]
            _require(first is None or first == initial, "Unmatched initial cases or branches")
            first = initial
            actors[name] = _load(arm, str(args.updates), rows[-1]["checkpoint"]).actor
            _require(ppo.pack(state) == original, "Source changed")
            print(json.dumps(dict(arm=name, probe=summary(actors[name]),
                                  reserves=sum(r["replacements"] for r in rows))), flush=True)
    evaluate(args.isolated_simulator, folder, actors)


if __name__ == "__main__":
    main()
