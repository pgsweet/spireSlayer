"""Time full campaign generations against a read-only snapshot, including retries and saves."""

import argparse
from contextlib import closing
from hashlib import sha256
import json
import math
from pathlib import Path
import shutil
import sqlite3
from statistics import mean, median
from tempfile import TemporaryDirectory
from time import perf_counter

from src import act_training, act_worker, measurements
from src.dashboard import Runs
from tests.check_act_speed import campaign_digest
from tests.check_divine_catalog import RUNS


class TimedCampaign(act_training.ActTraining):
    def __init__(self, directory, root):
        super().__init__(Runs(directory), (root,))
        self.elapsed = []
        self.assessment_times = []

    def _generation(self, runtime):
        start = perf_counter()
        super()._generation(runtime)
        seconds = perf_counter() - start
        self.elapsed.append(seconds)
        steps = sum(c["steps"] for c in self.batches[-1])
        print(f"Generation {self.generation}  {seconds:.3f}s  {steps} steps  {self.retry} retries", flush=True)

    def _assess(self, prepare=None):
        before = len(self.measurements)
        start = perf_counter()
        super()._assess(prepare)
        if len(self.measurements) > before:
            self.assessment_times.append(perf_counter() - start)


def timing(seconds):
    if len(seconds) < 2 or not all(math.isfinite(t) and t > 0 for t in seconds):
        raise ValueError("Expected cold and warm generation timings")
    return dict(first=seconds[0], warm_median=median(seconds[1:]), mean=mean(seconds), maximum=max(seconds),
                within_two=sum(t <= 2 for t in seconds), under_one=sum(t < 1 for t in seconds))


def copy_run(source, target):
    path = act_training.Checkpoints(source).path
    if path.is_symlink() or not path.is_file():
        raise ValueError("Missing or unexpected campaign checkpoint")
    destination = act_training.Checkpoints(target).path
    destination.touch(exist_ok=False)
    with (closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as old,
          closing(sqlite3.connect(destination)) as new):
        old.execute("PRAGMA trusted_schema=OFF")
        old.backup(new)
        new.execute("PRAGMA trusted_schema=OFF")
        run, last, spec = new.execute("SELECT run,gen,spec FROM active WHERE id=1").fetchone()
        act_training.campaign_options(spec)
    # Only the current boundary can trigger a catch-up evaluation on resume.
    if last % measurements.INTERVAL == 0 and measurements.read(source, run, last) is not None:
        report = measurements._path(source, run, last)
        with report.open("rb") as src, (target / report.name).open("xb") as dst:
            shutil.copyfileobj(src, dst)


def verify(report, expected, maximum):
    if expected is not None and report["sha256"] != expected:
        raise ValueError("Changed campaign summaries or traces")
    if maximum is not None and report["seconds"]["maximum"] > maximum:
        raise AssertionError(f"Slowest full generation exceeded {maximum:g}s")


def check(root, history, generations, expected=None, maximum=None):
    if not 2 <= generations <= act_training.LIMIT or (maximum is not None and
                                                       not (math.isfinite(maximum) and maximum > 0)):
        raise ValueError("Expected at least two generations and a positive time limit")
    with TemporaryDirectory(dir=RUNS) as temp:
        directory = Path(temp)
        copy_run(history, directory)
        job = TimedCampaign(directory, root)
        first = job.generation
        start = perf_counter()
        if not job.request(first, job.run_id, generations=generations):
            raise RuntimeError("Campaign did not start")
        job.runs.worker.join()
        wall = perf_counter() - start
        if job.status != "completed" or len(job.elapsed) != generations or job.measurement_error:
            raise RuntimeError(job.error or job.measurement_error or "Incomplete campaign")
        run, batches, population, winners = job.store.load()
        if (run != job.run_id or winners != job.history or batches != job.batches or
                any(act_worker.pack_policy(a) != act_worker.pack_policy(b)
                    for a, b in zip(population, job.population, strict=True))):
            raise ValueError("Changed results or offspring on checkpoint reload")
        digests = [campaign_digest(run, n, cases, adaptive=job.adaptive, size=job.population_size,
                                   archive=job.archive, exposure=job.exposure)
                   for n, cases in enumerate(batches[first:], first + 1)]
        digest = sha256("".join(digests).encode()).hexdigest()
        report = dict(run=run, first_generation=first + 1, generations=generations, sha256=digest,
                      trials=sum(map(len, batches[first:])), seconds=timing(job.elapsed),
                      job_seconds=wall, assessments=job.assessment_times, reload_verified=True)
        if job.hybrid:
            report["practice_trials"] = sum(h["practice"]["trials"] for h in winners[first:])
        print(json.dumps(report, allow_nan=False), flush=True)
        verify(report, expected, maximum)
        return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--isolated-simulator", type=Path, required=True)
    parser.add_argument("--history", type=Path, default=RUNS / "simulator-dashboard")
    parser.add_argument("--generations", type=int, default=16)
    parser.add_argument("--expect-digest")
    parser.add_argument("--max-seconds", type=float)
    args = parser.parse_args()
    check(args.isolated_simulator, args.history, args.generations, args.expect_digest, args.max_seconds)
