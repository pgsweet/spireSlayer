"""Compare one expanded V8 update on identical rollouts without saving either learner."""

import argparse
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
from threading import Event
from time import perf_counter

import numpy as np

from src import act_worker, ppo_checkpoint as store, ppo_profile
from src.training import act_policy, ppo
from src.training.act_one import _require
from tests.check_divine_catalog import RUNS


def _collect(root, run, state, history):
    n = len(history) + 1
    mixed = history[-1].get("mixed", False)
    options = dict(history=history, context=True, combat=True, action=True, mixed=mixed)
    batches = [store.schedule(run, n, i, **options) for i in range(act_worker.PPO_RESERVES + 1)]
    start = perf_counter()
    pool = act_worker.prepared_mixed(root) if mixed else act_worker.prepared(root, campaign=True)
    with pool as lanes, ppo_profile.collect() as profile:
        setup = perf_counter() - start
        rows = act_worker.run_rollouts(lanes, state.actor, batches[0], lambda *_: None, Event(),
                                       reserves=batches[1:], critic=state.critic)
    cases, paths = zip(*rows, strict=True)
    depth = {draw: i for i, batch in enumerate(batches) for _, draw in batch}
    retry = max(depth[case["draw"]] for case in cases)
    plan = store.validate_batch(run, n, retry, cases, **options)
    for case, path in rows:
        _require(isinstance(path, ppo.Prepared) and 0 < len(path) <= case["steps"]
                 and sum(path.rewards) == case["fitness"], "Invalid PPO reward evidence")
    return paths, dict(build_s=setup, games=len(paths), **plan, profile=dict(profile))


def _difference(reference, actual):
    def maximum(xs, ys):
        return max(float(np.max(np.abs(x - y))) for x, y in zip(xs, ys, strict=True))

    base, expected = reference
    result, stats = actual
    _require(result.step == base.step and stats.keys() == expected.keys()
             and stats["decisions"] == expected["decisions"], "Different PPO step or sample count")
    return dict(parameters=maximum(base.parameters(), result.parameters()),
                first=maximum(base.first, result.first), second=maximum(base.second, result.second),
                metrics={k: abs(stats[k] - v) for k, v in expected.items()})


def benchmark(root, directory, repeats):
    _require(type(repeats) is int and repeats > 0, "Expected a positive warm repeat count")
    start = perf_counter()
    import torch
    _require(torch.cuda.is_available(), "CUDA is unavailable")
    setup = perf_counter() - start
    run, state, history, _ = store.Checkpoints(directory).load()
    _require(history and type(state.actor) is act_policy.ActionPolicy and history[-1].get("extended"),
             "Expected an expanded V8 checkpoint")
    if state.turn is None:
        state = ppo.upgrade_turn(state)
    source = ppo.pack(state)
    paths, collection = _collect(root, run, state, history)
    seed = [run, len(history) + 1]
    settings = dict(extended=True, relic_bonus=history[-1]["relic_bonus"], v9=history[-1].get("v9", False))
    timings = {"numpy": [], "cuda": []}
    differences = []
    reference = None
    for i in range(repeats + 1):
        for name in timings:
            # Each learner sees fresh Sample.lookups caches, just like a new rollout.
            data = [replace(path, samples=[replace(s) for s in path.samples]) for path in paths]
            backend = {"backend": "cuda"} if name == "cuda" else {}
            start = perf_counter()
            actual = ppo.update(state, data, seed, Event(), **settings, **backend)
            if name == "cuda":
                torch.cuda.synchronize()
            timings[name].append(perf_counter() - start)
            result, stats = actual
            _require(ppo.pack(state) == source, "Benchmark changed source learner")
            payload = ppo.pack(result)
            _require(ppo.pack(ppo.unpack(payload)) == payload, "Changed learner on reload")
            _require(result.step > state.step and stats["decisions"] == sum(map(len, paths)),
                     "Incomplete PPO update")
            if name == "numpy":
                if i:
                    _require(ppo.pack(reference[0]) == payload and reference[1] == stats,
                             "Changed NumPy reference")
                reference = actual
            else:
                differences.append(_difference(reference, actual))

    warm = {k: median(v[1:]) for k, v in timings.items()}
    return dict(run_id=run, update=seed[1], source_sha256=sha256(source).hexdigest(),
                collection=collection, steps=reference[0].step - state.step, reference=reference[1],
                torch_version=torch.__version__, device=torch.cuda.get_device_name(), torch_setup_s=setup,
                first_learning_s={k: v[0] for k, v in timings.items()},
                warm_learning_s={k: v[1:] for k, v in timings.items()}, median_warm_s=warm,
                learning_speedup=warm["numpy"] / warm["cuda"], max_absolute_differences=differences)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--isolated-simulator", type=Path, required=True, metavar="GAME_ROOT")
    parser.add_argument("--history", type=Path, default=RUNS / "simulator-dashboard")
    parser.add_argument("--repeats", type=int, default=2, help="Warm repetitions after the first comparison.")
    args = parser.parse_args()
    result = benchmark(args.isolated_simulator, args.history, args.repeats)
    print(json.dumps(result, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
