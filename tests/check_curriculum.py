"""Opt-in paired campaign pilot with frozen Act 1 assessment. No checkpoints."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from threading import Event
from time import perf_counter

from src import act_training as training, act_worker as worker, holdout
from src.training import act_genetics, act_policy, curriculum
from src.training.act_one import _require


ARMS = ("shuffled", "curriculum")
BLOCK = len(worker.TRAINING_POOL) // 2
ENDPOINT = 2 * BLOCK + 1
HOLDOUT_DRAW = 71001


def _panel(lanes, run, n, parents, seeds):
    draw = training.SPEC["draw_start"] + n
    cases = worker.run_population(lanes, parents, draw, lambda *_: None, Event(), seeds=seeds)
    _require(all("acts" in c and c["draw"] == draw for c in cases), "Unexpected campaign trial")
    scores, winner = training.evaluate(run, n, cases, seeds=seeds)
    return cases, scores, winner


def _advance(lanes, run, parents, history, seeds):
    n = len(history) + 1
    cases, scores, winner = _panel(lanes, run, n, parents, seeds)
    training._metrics(history, winner, act_genetics.diversity(parents))
    children = act_genetics.breed(parents, scores, rng=training._rng(run, n),
                                  temperature=winner["temperature"])
    history.append(winner)
    return children, cases


def _paired(rows, arms=ARMS, *, draw=HOLDOUT_DRAW):
    by_key = {(r["generation"], r["seed"]): r for r in rows}
    expected = {(arm, seed) for arm in arms for seed in worker.HOLDOUTS}
    _require(len(rows) == len(expected) and by_key.keys() == expected and
             all(r["outcome"] in ("death", "boss_clear", "invalid") for r in rows),
             "Incomplete or invalid Act 1 assessment")
    valid = [s for s in worker.HOLDOUTS if all(by_key[a, s]["outcome"] != "invalid" for a in arms)]
    _require(valid, "No valid paired holdouts")
    return dict(draw=draw, paired=len(valid),
                excluded=[s for s in worker.HOLDOUTS if s not in valid],
                scores={a: holdout.summarize([by_key[a, s] for s in valid]) for a in arms})


def experiment(root, run):
    _require(type(run) is int and 0 < run < 2**52, "Invalid run ID")
    started = perf_counter()
    models, endpoints, seconds = [], {}, {}
    with worker.prepared(root, campaign=True) as lanes:
        seconds["campaign_startup"] = perf_counter() - started
        before = perf_counter()
        shared = [act_policy.policy(run * training.SIZE + i) for i in range(training.SIZE)]
        history, calibration = [], []
        for n in range(1, BLOCK + 1):
            shared, cases = _advance(lanes, run, shared, history, training.seed_pair(run, n))
            calibration.append(cases)
        schedules = curriculum.paired_block(run, BLOCK + 1, calibration)
        seconds["calibration"] = perf_counter() - before
        for arm, schedule in zip(ARMS, schedules, strict=True):
            before = perf_counter()
            # The original breeder clones parents. Neither arm updates shared weights.
            parents, branch = shared, history.copy()
            for seeds in schedule:
                parents, _ = _advance(lanes, run, parents, branch, seeds)
            seconds[arm] = perf_counter() - before
            before = perf_counter()
            _, _, winner = _panel(lanes, run, ENDPOINT, parents, worker.TRAINING_POOL)
            slot = winner["network"]
            data = worker.pack_policy(parents[slot])
            digest = sha256(data).hexdigest()
            endpoints[arm] = dict(network=slot, policy=digest, clears=winner["clears"],
                                  fitness=winner["fitness"], schedule=schedule)
            # compare echoes this opaque label. Both candidates have the same generation.
            models.append((dict(generation=arm, network=slot), digest, data))
            seconds[arm + "_endpoint"] = perf_counter() - before

    before = perf_counter()
    with worker.prepared(root) as lanes:
        assessment = _paired(holdout.compare(lanes, models, HOLDOUT_DRAW))
    seconds["act1_assessment"] = perf_counter() - before
    seconds["total"] = perf_counter() - started
    return dict(run_id=run, endpoint_generation=ENDPOINT, endpoint_draw=training.SPEC["draw_start"] + ENDPOINT,
                endpoints=endpoints, act1_holdout=assessment, seconds=seconds)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--isolated-simulator", type=Path, required=True)
    parser.add_argument("--run-id", type=int, required=True)
    args = parser.parse_args()
    print(json.dumps(experiment(args.isolated_simulator, args.run_id), allow_nan=False))


if __name__ == "__main__":
    main()
