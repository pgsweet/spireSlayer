"""Compare frozen V8 worker pools on identical panels. No dashboard or learner writes."""
import argparse
from contextlib import nullcontext
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean
from time import sleep

from src import act_worker
from src.ppo_resources import Resources
from src.training import act_policy
from src.training.act_one import _require
from tests import cpu_affinity
from tests.benchmark_simulator import collect_panel, frozen_panels


def _encoders(lanes, payload, count):
    # All futures have joined before the previous pool is closed. The actor is frozen.
    if lanes.encoders is not None:
        lanes.encoders.shutdown(wait=True)
        lanes.encoders = None
    lanes.replay_workers = count
    pool = lanes.replay_pool(payload)
    # Start every process under the requested mask, outside the measured panels.
    list(pool.map(sleep, [0.12] * count))


def compare(root, state, panels, workers, encoders, *, replay_cores=0, expected=None):
    _require(type(state.actor) is act_policy.ActionPolicy and len(panels) >= 2, "Expected frozen V8 panels")
    _require(workers and encoders and 1 <= min(encoders) <= max(encoders) <= min(workers)
             and max(workers) <= act_worker.CAMPAIGN_WORKERS, "Unsupported worker counts")
    sim, replay = cpu_affinity.split_masks(replay_cores) if replay_cores else (None, None)
    payload = act_policy.pack(state.actor)
    with act_worker._read_lease(root), act_worker.bridge.prepared(root, act=True, campaign=True) as runtime:
        for i, count in enumerate(workers):
            # Rotate pool order to spread the cost of the first warm panel.
            shift = i % len(encoders)
            order = encoders[shift:] + encoders[:shift]
            with act_worker._Lanes(runtime, count, campaign=True) as lanes:
                start = sha256(payload)
                with cpu_affinity.affinity(replay) if replay else nullcontext():
                    _encoders(lanes, payload, order[0])
                with cpu_affinity.affinity(sim) if sim else nullcontext():
                    cold = collect_panel(lanes, state, panels[0], start)
                print(json.dumps(dict(workers=count, cold=cold)), flush=True)
                for j, size in enumerate(order):
                    if j:
                        with cpu_affinity.affinity(replay) if replay else nullcontext():
                            _encoders(lanes, payload, size)
                    digest = start.copy()
                    resources = Resources()
                    resources.start()
                    try:
                        with cpu_affinity.affinity(sim) if sim else nullcontext():
                            rows = [collect_panel(lanes, state, panel, digest) for panel in panels[1:]]
                    finally:
                        resources.stop()
                    if expected is None:
                        expected = digest.hexdigest()
                    _require(digest.hexdigest() == expected, "Campaign trace mismatch")
                    print(json.dumps(dict(workers=count, encoders=size, replay_cores=replay_cores,
                                          warm_s=mean(row["seconds"] for row in rows),
                                          occupancy=sum(r["worker_busy"] for r in rows)
                                          / sum(r["worker_capacity"] for r in rows),
                                          resources=resources.view(), digest=expected, warm=rows)), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--isolated-simulator", type=Path, required=True)
    parser.add_argument("--history", type=Path, required=True)
    parser.add_argument("--workers", type=int, nargs="+", default=[16, 12, 8, 10, 14])
    parser.add_argument("--encoders", type=int, nargs="+", default=[4, 6, 3])
    parser.add_argument("--replay-cores", type=int, choices=range(8), default=0)
    parser.add_argument("--panels", type=int, choices=range(2, 7), default=3)
    parser.add_argument("--expect-digest")
    args = parser.parse_args()
    state, panels = frozen_panels(args.history, 6)
    compare(args.isolated_simulator, state, panels[:args.panels], args.workers, args.encoders,
            replay_cores=args.replay_cores, expected=args.expect_digest)


if __name__ == "__main__":
    main()
