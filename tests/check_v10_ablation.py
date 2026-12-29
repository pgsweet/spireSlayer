"""Isolate Tactical target and paired prediction changes on matched, disposable V10 learners."""

import argparse
from contextlib import ExitStack
from dataclasses import replace
import json
from pathlib import Path
from unittest.mock import patch

from src import ppo_checkpoint as store
from src.training import act_policy, counterfactual as cf, ppo
from src.training.act_one import _require
from tests.check_divine_catalog import RUNS
from tests.check_learning import _load, _run


TACTICAL = ("conditioned", "turn", "paired", "tactical")
MODES = ("focused", "tactical-sampling", *TACTICAL, "coverage-sampling", "coverage")


def _options(mode):
    if mode == "focused":
        return cf.V10_PER_AREA, cf.V10
    if mode.startswith("coverage"):
        return cf.COVERAGE_PER_AREA, cf.COVERAGE
    return cf.TACTICAL_PER_AREA, cf.TACTICAL


def _learn(mode, state, paths, *args, **kwargs):
    # Keep these switches entirely outside the resumable learner. All four
    # Tactical arms use identical menu credit and action conditioning.
    _require(mode in MODES, "Unknown V10 comparison")
    if mode.endswith("-sampling"):
        paths = [replace(p, contrast=replace(p.contrast, other_outcomes=None)) if p.contrast else p for p in paths]
    with ExitStack() as stack:
        if mode in ("conditioned", "paired"):
            stack.enter_context(patch.object(ppo, "_turn_wins", lambda labels: None))
        if mode in ("conditioned", "turn"):
            stack.enter_context(patch.object(ppo, "_predict_pairs", lambda *args, **kw: None))
        objective = mode if mode == "coverage" else "tactical" if mode in TACTICAL else "focused"
        return ppo.update(state, paths, *args, **kwargs, **{objective: True})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--isolated-simulator", type=Path, required=True)
    parser.add_argument("--folder", type=Path, required=True)
    parser.add_argument("--history", type=Path, required=True)
    parser.add_argument("--update", type=int, required=True)
    parser.add_argument("--run-id", type=int, required=True)
    parser.add_argument("--updates", type=int, choices=range(2, 101), default=6)
    parser.add_argument("--backend", choices=["cuda", "numpy"], default="numpy")
    parser.add_argument("--modes", nargs="+", choices=MODES, default=MODES)
    args = parser.parse_args()
    folder = args.folder.resolve()
    _require(folder.parent == RUNS.resolve() and not folder.exists() and 0 < args.run_id < 2**52,
             "Use a new directory directly under runs/ and a valid run ID")
    parent, _, actor = store.Checkpoints(args.history).load_actor(update=args.update)
    _require(type(actor) is act_policy.V10Policy and parent != args.run_id, "Expected a separate V10 learner")
    folder.mkdir()
    initial = {}
    for mode in args.modes:
        args.mode = mode
        arm = folder / mode
        arm.mkdir()
        _run(args, arm, ppo.initialize(actor), replay=_options(mode),
             update=lambda *a, **kw: _learn(mode, *a, **kw))
        with (arm / "results.jsonl").open() as log:
            start, *rows = map(json.loads, log)
        _load(arm, str(args.updates), rows[-1]["checkpoint"])
        for key, value in (("source", start["source"]), ("cases", rows[0]["cases"]),
                           (_options(mode), rows[0]["pairs"])):
            _require(initial.setdefault(key, value) == value, "Mismatched first batch")


if __name__ == "__main__":
    main()
