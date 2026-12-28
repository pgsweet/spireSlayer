"""Matched campaign collection measurement on a frozen V8, with no training or saves."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
from threading import Event
from time import perf_counter

from src import act_worker, ppo_checkpoint, ppo_profile
from src.training import act_policy
from src.training.act_one import _require


def collect_panel(lanes, state, schedule, digest):
    with ppo_profile.collect() as metrics:
        trials = act_worker.run_rollouts(lanes, state.actor, schedule[0], lambda *_: None, Event(),
                                         reserves=schedule[1:], critic=state.critic)
    cases = [case for case, _ in trials]
    _require(len(cases) == len(schedule[0]) and all(
        (case["seed"], case["draw"]) in options
        for case, options in zip(cases, zip(*schedule, strict=True), strict=True)),
        "Incomplete campaign panel or wrong reserve")
    digest.update(json.dumps(cases, sort_keys=True, allow_nan=False).encode())
    return dict(cumulative_digest=digest.hexdigest(), steps=sum(case["steps"] for case in cases),
                seconds=metrics["rollout"] + metrics["replay_wait"], games=len(cases), **metrics)


def measure(root, state, schedules, *, expected=None):
    _require(type(state.actor) is act_policy.ActionPolicy and len(schedules) >= 2, "Expected V8 and warm panels")
    digest = sha256(act_policy.pack(state.actor))
    start = perf_counter()
    rows = []
    with act_worker.prepared(root, campaign=True) as lanes:
        setup = perf_counter() - start
        for n, schedule in enumerate(schedules):
            rows.append(dict(batch=n, **collect_panel(lanes, state, schedule, digest)))
            print(json.dumps(rows[-1]), flush=True)
    _require(expected is None or digest.hexdigest() == expected, "Campaign trace mismatch")
    warm = rows[1:]
    total = sum(row["seconds"] for row in warm)
    return dict(digest=digest.hexdigest(), setup_s=setup, cold_s=rows[0]["seconds"],
                warm_mean_s=total / len(warm), warm_median_s=median(row["seconds"] for row in warm),
                warm_steps_s=sum(row["steps"] for row in warm) / total,
                retries=sum(row["attempts"] - row["games"] for row in rows))


def frozen_panels(directory, batches):
    run, state, history, _ = ppo_checkpoint.Checkpoints(directory).load()
    _require(history and history[-1].get("extended"), "Expected expanded training")
    _require(not history[-1].get("mixed"), "This single-host benchmark requires an original V8 run")
    # Replay recent training panels with the same frozen actor throughout.
    _require(len(history) >= batches, "Insufficient training history")
    schedules = [[ppo_checkpoint.schedule(run, n, retry, history=history[:n-1], context=True, combat=True, action=True)
                  for retry in range(act_worker.PPO_RESERVES + 1)]
                 for n in range(len(history) - batches + 1, len(history) + 1)]
    return state, schedules


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--isolated-simulator", type=Path, required=True)
    parser.add_argument("--history", type=Path, required=True)
    parser.add_argument("--batches", type=int, default=6, choices=range(2, 17))
    parser.add_argument("--expect-digest")
    args = parser.parse_args()
    state, schedules = frozen_panels(args.history, args.batches)
    print(json.dumps(measure(args.isolated_simulator, state, schedules, expected=args.expect_digest)))


if __name__ == "__main__":
    main()
