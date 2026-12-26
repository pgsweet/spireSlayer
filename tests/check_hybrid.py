"""Matched game-budget hybrid pilot using two disposable v4 campaigns."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter

from src import act_training, act_worker, frozen_champion, holdout
from src.dashboard import Runs
from src.training.act_one import _require
from tests.check_curriculum import HOLDOUT_DRAW, _paired
from tests.check_divine_catalog import RUNS

# 25 networks × two scored trials + 20 qualification trials per generation.
# Hybrid adds 50 practice trials. Both arms cross curriculum calibration.
LENGTHS = {"hybrid": 14, "evolution": 24}


def _arm(lanes, root, run, name):
    with TemporaryDirectory(dir=RUNS) as temp:
        folder = Path(temp)
        job = act_training.ActTraining(Runs(folder), (root,))
        job.run_id, job.species_size, job.target = run, 25, LENGTHS[name]
        job.adaptive = job.embeddings = job.selective = job.archive = True
        job.exposure = ()
        job.hybrid = name == "hybrid"
        times = []
        for n in range(1, job.target + 1):
            start = perf_counter()
            job._generation(lanes)
            times.append(perf_counter() - start)
            row = job.history[-1]
            _require(not row["retries"] and not row.get("practice", {}).get("retry"),
                     "A retry invalidated the matched game budget")
            if n in (1, 10, job.target):
                print(f"{name} generation {n}: {sum(times):.2f}s cumulative", flush=True)
            if n == 10 or n == job.target:
                reloaded = act_training.ActTraining(Runs(folder), (root,))
                _require(reloaded.history == job.history and reloaded.batches == job.batches
                         and reloaded.hybrid == job.hybrid and reloaded.exposure == job.exposure
                         and all(act_worker.pack_policy(a) == act_worker.pack_policy(b)
                                 for a, b in zip(job.population, reloaded.population, strict=True)),
                         "Changed hybrid state after reload")
                reloaded.target = job.target
                job = reloaded
        scored = sum(map(len, job.batches))
        qualifying = sum(h["qualification"]["maps"] for h in job.history)
        practice = sum(h.get("practice", {}).get("trials", 0) for h in job.history)
        _require(scored + qualifying + practice == 1680, "Unmatched trial count")
        model, info = frozen_champion.load_champion(folder)
        weights = act_worker.pack_policy(model)
        digest = sha256(weights).hexdigest()
        report = dict(generations=job.generation, scored=scored, qualification=qualifying,
                      practice=practice, updates=sum(h.get("practice", {}).get("updated", 0) for h in job.history),
                      champion=info["generation"], network=info["network"], digest=digest,
                      first=times[0], warm_median=median(times[1:]), training=sum(times))
        return report, (dict(generation=name, network=info["network"]), digest, weights)


def experiment(root, run):
    _require(type(run) is int and 0 < run < 2**52, "Invalid pilot run")
    reports, models = {}, []
    for name in LENGTHS:
        # Both start with fresh hosts and the same population seed.
        with act_worker.prepared(root, campaign=True) as lanes:
            reports[name], model = _arm(lanes, root, run, name)
            models.append(model)
    with act_worker.prepared(root) as lanes:
        rows = holdout.compare(lanes, models, HOLDOUT_DRAW)
    return dict(run_id=run, training=reports, act1_holdout=_paired(rows, arms=LENGTHS))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--isolated-simulator", type=Path, required=True)
    parser.add_argument("--run-id", type=int, required=True)
    args = parser.parse_args()
    print(json.dumps(experiment(args.isolated_simulator, args.run_id), allow_nan=False))
