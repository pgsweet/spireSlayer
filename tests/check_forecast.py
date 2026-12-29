"""Exercise previous-policy warm starts on two isolated copies of a saved dashboard."""

import argparse
from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path
import sqlite3
from unittest.mock import patch

from src import ppo_checkpoint as store
from src.dashboard import Runs
from src.ppo_training import PPOTraining
from src.training import act_policy, counterfactual
from src.training.act_one import _require
from tests.analyze_combat_grid import summary
from tests.check_divine_catalog import RUNS
from tests.check_mixed_ppo import _finish
from tests.check_v10 import _cases, evaluate, verify


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--isolated-simulator", required=True, type=Path)
    parser.add_argument("--history", type=Path, required=True)
    parser.add_argument("--folder", type=Path, required=True)
    parser.add_argument("--run-id", type=int, required=True)
    parser.add_argument("--updates", type=int, choices=range(2, 101), default=6)
    parser.add_argument("--cuda", action="store_true")
    args = parser.parse_args()
    folder = args.folder.resolve()
    root, run = args.isolated_simulator, args.run_id
    _require(folder.parent == RUNS.resolve() and not folder.exists() and 0 < run < 2**52,
             "Use a new directory under runs/ and a valid run ID")
    folder.mkdir()
    modes = ("coverage", "forecast")
    with store.Checkpoints(args.history)._reader() as db:
        for mode in modes:
            arm = folder / mode
            arm.mkdir()
            with closing(sqlite3.connect(store.Checkpoints(arm).path)) as copy:
                db.backup(copy)
    actors = {}
    reference = None
    for mode in modes:
        arm = folder / mode
        job = PPOTraining(Runs(arm), (root,), cuda=args.cuda)
        parent = job.parent_policy
        _require(job.tactical and not job.blocked and parent and run not in (job.run_id, parent["run_id"])
                 and not job._due(), "Expected a complete Tactical checkpoint and retained parent")
        source = dict(parent, via_run_id=job.run_id, via_update=job.update)
        if not actors:
            actors["source"] = job.store.load_parent(source)
            verify(root, actors["source"], run, counterfactual.COVERAGE)
        _require(sha256(act_policy.pack(actors["source"])).hexdigest() == parent["actor_sha256"],
                 "Changed previous policy")
        with patch("src.ppo_training.secrets") as generator:
            generator.randbelow.return_value = run - 1
            started = job.request(job.update, job.run_id, updates=args.updates, fresh=True, attention=True,
                                  mixed=True, warm=True, action=True, extended=True, relic_bonus=False,
                                  from_parent=True, **{mode: True})
        _require(started == run, "Warm start failed")
        actor, slots = _finish(job, root, arm, run, args.updates, args.cuda, mode)
        _require(job.source == source and all(row.get(mode) for row in job.history),
                 "Wrong source or objective")
        initial = _cases(arm, run)[:store.GAMES], job.history[0]["pairs"], slots
        _require(reference is None or initial == reference, "Unmatched first batch or training schedule")
        reference = initial
        actors[mode] = actor
    report = {name: dict(sha256=sha256(act_policy.pack(actor)).hexdigest(), probe=summary(actor))
              for name, actor in actors.items()}
    with (folder / "summary.json").open("x") as output:
        json.dump(dict(run=run, updates=args.updates, models=report), output, allow_nan=False, indent=2)
    evaluate(root, folder, actors)


if __name__ == "__main__":
    main()
