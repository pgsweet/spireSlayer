"""Opt-in Windows dashboard benchmark: run real trials, then compare with saved results."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

from src.benchmark import Benchmarks, _validate, config
from src.benchmark_worker import prepared
from src.dashboard import Runs, _read
from src.training.storage import unique_fields
from tests.check_divine_catalog import RUNS


def compare(reference, actual):
    """Timing and completion order may vary. Every other observable must match."""
    for run in (reference, actual):
        _validate(run, run["id"])
        if run["status"] != "completed" or not run["elapsed"] > 0:
            raise ValueError("Expected a timed completed benchmark")
    if reference["opening_sha256"] != actual["opening_sha256"]:
        raise ValueError("Opening fingerprint changed")

    def by_cell(run):
        return {(c["network"], c["seed"], c["draw_seed"]): c for c in run["cases"]}

    old, new = by_cell(reference), by_cell(actual)
    for key, case in old.items():
        if case != new.get(key):
            raise ValueError(f"Changed result at {key}: {case} vs {new.get(key)}")
    return reference["elapsed"] / actual["elapsed"]


def check(root, baseline, repeats=3):
    if not 1 <= repeats <= 10:
        raise ValueError("Expected 1 to 10 measured batches")
    reference = json.loads(_read(baseline, 512 * 1024), object_pairs_hook=unique_fields)
    compare(reference, reference)
    print(f"Baseline: {reference['elapsed']:.3f}s, {config()['target']} trials", flush=True)
    start = monotonic()
    speeds = []
    with prepared(root) as runtime, TemporaryDirectory(dir=RUNS) as temp:
        setup = monotonic() - start
        print(f"One-time dashboard preparation: {setup:.3f}s", flush=True)
        history = Runs(Path(temp))
        bench = Benchmarks(history, runtime, _read)
        for _ in range(repeats):
            number = bench.start()
            history.worker.join()
            actual = bench.view(number)["run"]
            speed = compare(reference, actual)
            speeds.append(speed)
            print(f"Batch {number}: {actual['elapsed']:.3f}s, {speed:.2f}x; "
                  f"all {len(actual['cases'])} cells and openings identical", flush=True)
            if number == 1:
                cold = monotonic() - start
                print(f"First batch including preparation: {cold:.3f}s, "
                      f"{reference['elapsed'] / cold:.2f}x", flush=True)
    if min(speeds) < 10:
        raise AssertionError("A measured dashboard batch missed the 10x target")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--isolated-simulator", type=Path, required=True, metavar="GAME_ROOT")
    parser.add_argument("--baseline", type=Path, default=RUNS / "simulator-dashboard/benchmark-1.json")
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    check(args.isolated_simulator, args.baseline, args.repeats)
