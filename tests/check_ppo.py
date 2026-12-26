"""Disposable PPO pilot or matched v4 comparison on the restricted campaign workers."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter

from src import act_worker, holdout, ppo_checkpoint as store
from src.dashboard import Runs
from src.ppo_training import PPOTraining
from src.training import act_policy, ppo
from src.training.act_one import _require
from tests import check_hybrid
from tests.check_curriculum import HOLDOUT_DRAW, _paired
from tests.check_divine_catalog import RUNS


def _learner(root, run, updates):
    with TemporaryDirectory(dir=RUNS) as temp, act_worker.prepared(root, campaign=True) as lanes:
        folder = Path(temp)
        job = PPOTraining(Runs(folder), (root,))
        job.run_id = run
        times = []
        for n in range(1, updates + 1):
            start = perf_counter()
            job._batch(lanes)
            times.append(perf_counter() - start)
            _require(not job.history[-1]["retries"], "A retry invalidated the matched game count")
            if job._due():
                # Keep dashboard assessment and checkpoint semantics. No selection on these scores.
                with act_worker.prepared(root) as panel:
                    job._assess(panel)
            if n in (1, updates) or n % store.INTERVAL == 0:
                resumed = PPOTraining(Runs(folder), (root,))
                _require(not resumed.blocked and resumed.run_id == job.run_id
                         and resumed.history == job.history and resumed.assessments == job.assessments
                         and ppo.pack(resumed.state) == ppo.pack(job.state), "Changed PPO state after restart")
                job = resumed
                print(f"PPO update {n}, {sum(times):.2f}s training", flush=True)
        weights = act_policy.pack(job.state.actor)
        digest = sha256(weights).hexdigest()
        report = dict(updates=updates, games=sum(row["games"] for row in job.history),
                      decisions=sum(row["decisions"] for row in job.history), optimizer_steps=job.state.step,
                      first=times[0], warm_median=median(times[1:]), training=sum(times),
                      assessments=job.assessments, digest=digest)
        return report, (dict(generation="ppo", network=0), digest, weights)


def experiment(root, run, *, compare=False):
    _require(type(run) is int and 0 < run < 2**52, "Invalid pilot run")
    # 42 x 40 = 14 x 120 = 24 x 70. Include qualification and practice in training costs.
    updates = 42 if compare else store.INTERVAL
    report, model = _learner(root, run, updates)
    results = dict(run_id=run, training=dict(ppo=report))
    if compare:
        _require(report["games"] == 1680, "Unmatched trial count")
        models = [model]
        for name in check_hybrid.LENGTHS:
            with act_worker.prepared(root, campaign=True) as lanes:
                results["training"][name], model = check_hybrid._arm(lanes, root, run, name)
                models.append(model)
        with act_worker.prepared(root) as lanes:
            results["act1_holdout"] = [
                _paired(holdout.compare(lanes, models, draw), arms=results["training"], draw=draw)
                for draw in (HOLDOUT_DRAW, HOLDOUT_DRAW + 1)
            ]
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--isolated-simulator", type=Path, required=True)
    parser.add_argument("--run-id", type=int, required=True)
    parser.add_argument("--compare", action="store_true",
                        help="Match training game counts with hybrid and evolution, then compare two frozen draws.")
    args = parser.parse_args()
    print(json.dumps(experiment(args.isolated_simulator, args.run_id, compare=args.compare), allow_nan=False))
