"""Opt-in Windows A/B: fixed parents, real restricted trials, disposable checkpoints."""

import argparse
from contextlib import closing
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import median
import sqlite3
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


def campaign_digest(run, generation, cases, *, adaptive=False, size=training.SIZE, archive=False, exposure=None):
    seeds = training.generation_seeds(run, generation, adaptive, archive=archive, exposure=exposure)
    training.evaluate(run, generation, cases, seeds=seeds, size=size)
    ordered = sorted(cases, key=lambda c: (c["seed"], c["network"]))
    return sha256(json.dumps(ordered, sort_keys=True, allow_nan=False).encode()).hexdigest()


def snapshot(directory, *, include_archive=False):
    """Read the next campaign population without opening the checkpoint for writing."""
    path = training.Checkpoints(directory).path
    if path.is_symlink():
        raise ValueError("Unexpected campaign database link")
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        db.execute("PRAGMA trusted_schema=OFF")
        db.execute("BEGIN")
        active = db.execute("SELECT run,gen,spec FROM active WHERE id=1").fetchone()
        if active is None:
            raise ValueError("Missing active campaign")
        run, last, spec = active
        if not (type(run) is int and 0 < run < 2**52 and type(last) is int and 1 <= last < training.LIMIT):
            raise ValueError("Expected a resumable campaign")
        config = training.campaign_config(spec)
        training.verify_exposure(db, run, last, config)
        adaptive, embeddings = config.adaptive, config.embeddings
        parents = []
        for slot, data, checksum in db.execute("SELECT slot,model,digest FROM population ORDER BY slot"):
            if slot != len(parents) or sha256(data).digest() != checksum:
                raise ValueError("Invalid population")
            model = worker.unpack_policy(data)
            if not training.model_matches(model, embeddings, config.exposure):
                raise ValueError("Campaign policy does not match checkpoint")
            parents.append(model)
    if len(parents) != config.size:
        raise ValueError("Incomplete population")
    result = run, last + 1, parents, adaptive
    return (*result, config.archive, config.exposure, config.hybrid) if include_archive else result


def preflight(lanes, run, generation, parents, adaptive=False, archive=False, exposure=None, hybrid=False):
    """Exercise the frozen population on every training map with each scheduled draw."""
    upcoming = training.generation_seeds(run, generation, adaptive, archive=archive, exposure=exposure)
    if hybrid:
        parents, _ = training.learning.learn(lanes, parents, run, generation, upcoming, Event(), lambda _: None)
    width = len(upcoming)
    if archive and (adaptive or exposure is not None):
        # Exercise the exact upcoming batch. A stage may end mid-shuffle,
        # and three-map groups leave a final pair in the 20-map pool.
        rest = tuple(seed for seed in worker.TRAINING_POOL if seed not in upcoming)
        batches = [upcoming, *(rest[i:i+width] for i in range(0, len(rest), width))]
    else:
        size = len(worker.TRAINING_POOL) // width
        start = generation - (generation - 1) % size
        batches = [training.generation_seeds(run, start + i, adaptive, archive=archive) for i in range(size)]
        offset = generation - start
        batches = batches[offset:] + batches[:offset]
    if sorted(s for seeds in batches for s in seeds) != sorted(worker.TRAINING_POOL):
        raise ValueError("Incomplete preflight map schedule")
    failed = steps = completed = 0
    for attempt in range(training.MAX_RETRIES + 1):
        draw = training.SPEC["draw_start"] + generation + attempt * training.LIMIT
        for seeds in batches:
            try:
                rows = worker.run_population(lanes, parents, draw, lambda *_: None, Event(), seeds=seeds)
            except worker.TrialFailure as exc:
                print(f"Incomplete batch on {seeds}: {exc}", flush=True)
                failed += 1
                continue
            expected = {(seed, slot, draw) for seed in seeds for slot in range(len(parents))}
            if (len(rows) != len(expected) or
                    {(r["seed"], r["network"], r["draw"]) for r in rows} != expected):
                raise ValueError("Incomplete preflight results")
            completed += len(rows)
            steps += sum(row["steps"] for row in rows)
        print(f"Through draw {draw}, completed batches cover {completed} trials and {steps} steps.", flush=True)
    if failed:
        unit = "batch" if failed == 1 else "batches"
        raise RuntimeError(f"{failed} incomplete {unit}. See the first worker error for each failure.")


def replay_next(root, directory, repeats, expected):
    """Time identical full batches from a read-only snapshot, including host rollovers."""
    run, n, parents, adaptive, archive, exposure, hybrid = snapshot(directory, include_archive=True)
    seeds = training.generation_seeds(run, n, adaptive, archive=archive, exposure=exposure)
    elapsed = []
    with worker.prepared(root, campaign=True) as lanes:
        for i in range(repeats):
            start = perf_counter()
            frozen = parents
            if hybrid:
                frozen, practice = training.learning.learn(lanes, parents, run, n, seeds, Event(), lambda _: None)
            rows = worker.run_population(lanes, frozen, training.SPEC["draw_start"] + n,
                                         lambda *_: None, Event(), seeds=seeds)
            elapsed.append(perf_counter() - start)
            digest = campaign_digest(run, n, rows, adaptive=adaptive, size=len(parents),
                                     archive=archive, exposure=exposure)
            if hybrid:
                evidence = sha256((digest + training._json(practice)).encode())
                for model in frozen:
                    evidence.update(worker.pack_policy(model))
                digest = evidence.hexdigest()
            if expected is None:
                expected = digest
            if expected != digest:
                raise ValueError("Campaign result or trace changed")
            if not i:
                print(f"Generation {n}: {seeds}, {sum(c['steps'] for c in rows)} steps, {digest}", flush=True)
    print(f"{repeats} batches: {sum(elapsed):.3f}s total, {elapsed[0]:.3f}s first, "
          f"{median(elapsed[1:]):.3f}s median after startup")


def campaign_check(root, generations, population_size=None, *, reward_curriculum=False, hybrid=False):
    """Time the production campaign path without touching the dashboard checkpoint."""
    with TemporaryDirectory(dir=RUNS) as temp:
        job = training.ActTraining(Runs(Path(temp)), (root,))
        job.run_id, job.target = RUN_ID, generations
        job.species_size = population_size
        job.selective = job.archive = population_size is not None
        job.embeddings = population_size is not None
        job.exposure = () if reward_curriculum else None
        job.hybrid = hybrid
        elapsed = []
        start = perf_counter()
        with worker.prepared(root, campaign=True) as lanes:
            print(f"Campaign build + verification: {perf_counter() - start:.3f}s", flush=True)
            for n in range(1, generations + 1):
                start = perf_counter()
                job._generation(lanes)
                elapsed.append(perf_counter() - start)
                if reward_curriculum and n in (training.curriculum.CALIBRATION, training.curriculum.CALIBRATION + 1):
                    print(f"Generation {n} exposure totals: {job.exposure}, next pair: {job.view()['upcoming']}",
                          flush=True)
                if n % 10 == 0 or n == generations:
                    print(f"Generation {n}: {sum(elapsed):.2f}s cumulative, "
                          f"{sum(h['retries'] for h in job.history)} retries", flush=True)
        _, _, restored, history = job.store.load()
        if (history != job.history or job.store.exposure != job.exposure or job.store.hybrid != job.hybrid or
                any(worker.pack_policy(a) != worker.pack_policy(b)
                    for a, b in zip(job.population, restored, strict=True))):
            raise ValueError("Campaign checkpoint did not round trip")
        trials = sum(map(len, job.batches))
        if hybrid:
            print(f"{sum(h['practice']['trials'] for h in history)} practice trials, "
                  f"{sum(h['practice']['updated'] for h in history)} updates, "
                  f"{sum(h['practice']['retry'] for h in history)} practice retries")
        reached = [sum(h["reached"][i] for h in job.history) for i in range(2)]
        victories = sum(h["victories"] for h in job.history)
        steps = sum(c["steps"] for batch in job.batches for c in batch)
        if reward_curriculum:
            print("Fights after optional rewards:", sum(c["metrics"]["reward_fights"]
                                                       for batch in job.batches for c in batch))
            print(f"First training generation: {elapsed[0]:.3f}s, full training: {sum(elapsed):.3f}s")
        print(f"{trials} scored trials, {steps} steps, {trials / sum(elapsed):.2f} trials/s, "
              f"{median(elapsed):.3f}s median generation, {sum(elapsed) / generations:.3f}s mean")
        print(f"Act 2: {reached[0]}, Act 3: {reached[1]}, victories: {victories}")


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
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--campaign-generations", type=int,
                      help="Measure fresh campaign training instead of the fixed Act 1 speed ratio")
    mode.add_argument("--replay-next", type=Path, help="Read-only campaign checkpoint directory")
    mode.add_argument("--preflight", type=Path, help="Check all training maps on frozen checkpoint weights")
    parser.add_argument("--batches", type=int, help="Replay repetitions, default 24")
    parser.add_argument("--expect-digest")
    parser.add_argument("--population-size", type=int, choices=training.species.SIZES,
                        help="Test a fresh species campaign with learned embeddings")
    parser.add_argument("--reward-curriculum", action="store_true",
                        help="Exercise v4 shared menus and the reward curriculum with a fresh species campaign")
    parser.add_argument("--hybrid", action="store_true", help="Practice twice per parent before frozen scoring")
    args = parser.parse_args()
    if args.hybrid and not args.reward_curriculum:
        parser.error("--hybrid requires --reward-curriculum")
    if args.reward_curriculum and args.population_size is None:
        parser.error("--reward-curriculum requires --population-size")
    if args.population_size is not None and args.campaign_generations is None:
        parser.error("--population-size requires --campaign-generations")
    if not math.isfinite(args.target) or args.target <= 0:
        parser.error("Expected positive speedup")
    if args.replay_next is None and (args.expect_digest is not None or args.batches is not None):
        parser.error("--expect-digest and --batches require --replay-next")
    if args.preflight is not None:
        current = snapshot(args.preflight, include_archive=True)
        with worker.prepared(args.isolated_simulator, campaign=True) as runtime:
            preflight(runtime, *current)
        print(f"Preflight passed for the frozen generation {current[1]} population.", flush=True)
    elif args.replay_next is not None:
        batches = 24 if args.batches is None else args.batches
        if not 2 <= batches <= 100:
            parser.error("Replay needs 2..100 batches and cannot train")
        replay_next(args.isolated_simulator, args.replay_next, batches, args.expect_digest)
    elif args.campaign_generations is None:
        check(args.isolated_simulator, args.repeats, args.target)
    elif 1 <= args.campaign_generations <= training.LIMIT:
        campaign_check(args.isolated_simulator, args.campaign_generations, args.population_size,
                       reward_curriculum=args.reward_curriculum, hybrid=args.hybrid)
    else:
        parser.error(f"Expected 1 to {training.LIMIT} campaign generations")
