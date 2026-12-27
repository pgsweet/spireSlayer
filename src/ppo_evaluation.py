"""Evaluate a frozen PPO checkpoint on independent campaign maps and two fixed draws."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from threading import Event
from time import perf_counter

from . import act_worker as worker, ppo_checkpoint
from .training import act_policy
from .training.act_one import _require
from tests.check_divine_catalog import RUNS
from tests.check_linked_build import CAMPAIGN_PIN


def _summary(rows):
    """Funnel counts use only verified campaigns. Repeated draws are separate attempts."""
    valid = [case for case in rows if case["outcome"] != "invalid"]
    acts = []
    for index in range(3):
        entered = [case["acts"][index] for case in valid if len(case["acts"]) > index]
        deaths = Counter()
        bosses = {}
        for stage in entered:
            room = stage["route"][-1]["point_type"]
            if not stage["cleared"]:
                deaths[room] += 1
            if room == "Boss":
                boss = bosses.setdefault(stage["boss"], dict(attempts=0, wins=0))
                boss["attempts"] += 1
                boss["wins"] += stage["cleared"]
        acts.append(dict(act=index + 1, entered=len(entered), deaths=dict(deaths), bosses=bosses,
                         reached_boss=sum(b["attempts"] for b in bosses.values()),
                         cleared=sum(b["wins"] for b in bosses.values())))
    return dict(valid=len(valid), invalid=len(rows) - len(valid), victories=acts[-1]["cleared"], acts=acts)


def evaluate(root, directory, *, run_id=None, update=None, fresh=False):
    """Read one immutable actor. No checkpoint writes, curriculum changes or replacement maps."""
    run, update, actor = ppo_checkpoint.Checkpoints(directory).load_actor(run_id, update)
    panel = worker.evaluation_panel(actor, fresh=fresh)
    weights = act_policy.pack(actor)
    rows, draws = [], []
    start = perf_counter()
    with worker.prepared(root, campaign=True) as lanes:
        build = perf_counter() - start
        for draw in worker.PPO_TEST_DRAWS:
            started = perf_counter()
            cases = worker.run_ppo_holdout(lanes, actor, draw, lambda *_: None, Event(), independent=True, fresh=fresh)
            seconds = perf_counter() - started
            _require(act_policy.pack(actor) == weights, "Independent evaluation changed the actor")
            _require(tuple(c["seed"] for c in cases) == panel
                     and all(c["draw"] == draw for c in cases), "Incomplete independent panel")
            digest = sha256(json.dumps(cases, sort_keys=True, allow_nan=False).encode()).hexdigest()
            draws.append(dict(draw=draw, seconds=seconds, results_sha256=digest, **_summary(cases)))
            rows.extend(cases)
    failures = [case for case in rows if case["outcome"] == "invalid"]
    failed_maps = {case["seed"] for case in failures}
    return dict(run_id=run, update=update, policy=act_policy.version(actor), actor_sha256=sha256(weights).hexdigest(),
                campaign_host=CAMPAIGN_PIN, build_seconds=build, maps=len(panel),
                valid_on_both_draws=len(panel) - len(failed_maps), total=_summary(rows),
                fresh=fresh, common_200=None if fresh else _summary([c for c in rows if c["seed"] in worker.PPO_TEST_MAPS]),
                draws=draws, failures=failures)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--isolated-simulator", type=Path, required=True, metavar="GAME_ROOT")
    parser.add_argument("--history", type=Path, default=RUNS / "simulator-dashboard")
    parser.add_argument("--run-id", type=int, help="Require this active PPO run.")
    parser.add_argument("--update", type=int, help="Retained update of that run. Defaults to the latest.")
    parser.add_argument("--fresh", action="store_true", help="Use only the reserved 500-map V8 panel.")
    args = parser.parse_args()
    result = evaluate(args.isolated_simulator, args.history, run_id=args.run_id, update=args.update, fresh=args.fresh)
    print(json.dumps(result, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
