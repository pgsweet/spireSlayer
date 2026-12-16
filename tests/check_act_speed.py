"""Opt-in Windows A/B: fixed parents, real restricted trials, disposable checkpoints."""

import argparse
from hashlib import sha256
import math
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from threading import Event
from time import perf_counter
from unittest.mock import patch

from src import act_training as training, act_worker as worker
from src.dashboard import Runs
from tests.check_divine_catalog import RUNS


RUN_ID = 182703461106885
DRAW = 20001
# Policy v2 makes separate decisions for each pick, unlike the v1 subset menu.
REFERENCES = {
    1: (3751, "415c3fd90089c1d6f568492b49fdc4c2c6a339ae814d9e0d8bb658a43c40a82a"),
    2: (3738, "d9e79c54012feb0ec7c2b329a1c61149117ae8f2f1033c74ebd1b51feadd8e83"),
}


def compare(reference, candidate):
    def ordered(rows):
        training.evaluate(RUN_ID, 1, rows)
        return sorted(rows, key=lambda r: (r["network"], r["seed"]))

    if ordered(reference) != ordered(candidate):
        raise ValueError("Changed Act trial or trace")


def measure(runtime, parents):
    start = perf_counter()
    rows = worker.run_population(runtime, parents, DRAW, lambda *_: None, Event())
    seconds = perf_counter() - start
    digest = sha256("".join(sorted(r["trace_sha256"] for r in rows)).encode()).hexdigest()
    if (sum(r["steps"] for r in rows), digest) != REFERENCES[training.act_policy.VERSION]:
        raise ValueError("Changed Act evidence for this policy version")
    return rows, seconds


def check(root, repeats, target):
    parents = [training.act_policy.policy(RUN_ID * training.SIZE + i) for i in range(training.SIZE)]
    start = perf_counter()
    with worker.prepared(root) as lanes:
        print(f"Build + verification: {perf_counter() - start:.3f}s", flush=True)
        rows, original = measure(lanes.runtime, parents)
        print(f"Fresh processes: {original:.3f}s", flush=True)
        cold, startup = measure(lanes, parents)
        compare(rows, cold)
        print(f"Pooled first batch: {startup:.3f}s ({original / startup:.2f}x)", flush=True)
        times = []
        for _ in range(repeats):
            batch, seconds = measure(lanes, parents)
            compare(rows, batch)
            times.append(seconds)
        speedup = original / median(times)
        print("Matched warm evaluations:", [round(t, 3) for t in times],
              f"median {median(times):.3f}s ({speedup:.2f}x)", flush=True)

        # Also measure the real training path, including new weights and disk writes.
        # Pin only the benchmark schedule to the same maps as the reference traces.
        with TemporaryDirectory(dir=RUNS) as temp, patch.object(training, "seed_pair", return_value=training.SEEDS):
            job = training.ActTraining(Runs(Path(temp)), (root,))
            job.run_id, job.live, job.target = RUN_ID, [], repeats
            elapsed = []
            for i in range(repeats):
                start = perf_counter()
                job._generation(lanes)
                elapsed.append(perf_counter() - start)
                if i == 0:
                    compare(rows, job.batches[0])
            if job.store.load()[3] != job.history:
                raise ValueError("Checkpoint did not round trip")
            print("Warm training including breeding + saves:", [round(t, 3) for t in elapsed],
                  f"median {median(elapsed):.3f}s", flush=True)
    if speedup < target:
        raise AssertionError(f"Median warm evaluation {speedup:.2f}x below {target:g}x target")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--isolated-simulator", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=5, choices=range(3, 11))
    parser.add_argument("--target", type=float, default=50)
    args = parser.parse_args()
    if not math.isfinite(args.target) or args.target <= 0:
        parser.error("Expected positive speedup")
    check(args.isolated_simulator, args.repeats, args.target)
