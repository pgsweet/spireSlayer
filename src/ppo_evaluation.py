"""Evaluate a frozen PPO checkpoint on independent campaign maps with fixed draws."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from math import sqrt
from pathlib import Path
from threading import Event
from time import perf_counter

from . import act_worker as worker, ppo_checkpoint
from .training import act_policy
from .training.act_one import _require
from tests.check_divine_catalog import RUNS
from tests.check_linked_build import CAMPAIGN_PIN, RETURNING_HOSTS


def _summary(rows, total=None):
    """Accumulate complete campaigns while retaining at most one group of raw data."""
    if total is None:
        total = dict(valid=0, invalid=0, victories=0,
                     acts=[dict(act=i, entered=0, deaths=Counter(), bosses={}, reached_boss=0, cleared=0)
                           for i in range(1, 4)])
    for case in rows:
        if case["outcome"] == "invalid":
            total["invalid"] += 1
            continue
        total["valid"] += 1
        for index, stage in enumerate(case["acts"]):
            act = total["acts"][index]
            act["entered"] += 1
            room = stage["route"][-1]["point_type"]
            if not stage["cleared"] and case["outcome"] == "abandoned":
                act["abandoned"] = act.get("abandoned", 0) + 1
            elif not stage["cleared"]:
                act["deaths"][room] += 1
            if room == "Boss":
                boss = act["bosses"].setdefault(stage["boss"], dict(attempts=0, wins=0))
                boss["attempts"] += 1
                boss["wins"] += stage["cleared"]
                act["reached_boss"] += 1
                act["cleared"] += stage["cleared"]
    total["victories"] = total["acts"][-1]["cleared"]
    return total


def _rates(summary):
    """Wilson interval for one independent draw per valid map. Never pool repeated draws here."""
    n = summary["valid"]
    if not n:
        return dict(summary, win_rate=None, win_wilson95=None)
    p, z = summary["victories"] / n, 1.959963984540054
    scale = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / scale
    radius = z * sqrt((p * (1 - p) + z * z / (4 * n)) / n) / scale
    # Round-off at either boundary can otherwise exclude the observed 0% or 100%.
    bounds = [0.0 if p == 0 else centre - radius, 1.0 if p == 1 else centre + radius]
    return dict(summary, win_rate=p, win_wilson95=bounds)


def evaluate(root, directory, *, run_id=None, update=None, fresh=False, groups=None, per_group=None,
             returning_player=False, underdocks=False):
    """Read one immutable actor. No checkpoint writes, curriculum changes or replacement maps."""
    _require(type(returning_player) is bool, "Expected a boolean returning-player option")
    _require(type(underdocks) is bool, "Expected a boolean Underdocks option")
    area = "underdocks" if underdocks else "overgrowth" if returning_player else None
    if groups is not None:
        _require(fresh is False and isinstance(groups, (tuple, list)) and groups
                 and all(type(g) is int and g in worker.PPO_GROUP_IDS for g in groups)
                 and len(set(groups)) == len(groups), "Expected distinct V8 evaluation groups")
        if per_group is None:
            per_group = worker.PPO_GROUP_SIZES[0]
        plan = [(worker.PPO_GROUP_DRAW, dict(group=g, per_group=per_group)) for g in groups]
    else:
        _require(per_group is None, "A staged sample requires groups")
        plan = [(draw, dict(fresh=fresh)) for draw in worker.PPO_TEST_DRAWS]
    run, update, actor = ppo_checkpoint.Checkpoints(directory).load_actor(run_id, update)
    panels = [worker.evaluation_panel(actor, **options) for _, options in plan]
    weights = act_policy.pack(actor)
    reports, failures = [], []
    total = common = None
    start = perf_counter()
    with worker.prepared(root, campaign=True, returning_area=area) as lanes:
        build = perf_counter() - start
        for (draw, options), panel in zip(plan, panels, strict=True):
            started = perf_counter()
            cases = worker.run_ppo_holdout(lanes, actor, draw, lambda *_: None, Event(), independent=True, **options)
            seconds = perf_counter() - started
            _require(act_policy.pack(actor) == weights, "Independent evaluation changed the actor")
            _require(tuple(c["seed"] for c in cases) == panel
                     and all(c["draw"] == draw for c in cases), "Incomplete independent panel")
            digest = sha256(json.dumps(cases, sort_keys=True, allow_nan=False).encode()).hexdigest()
            report = dict(draw=draw, seconds=seconds, results_sha256=digest, **_summary(cases))
            total = _summary(cases, total)
            failures.extend(c for c in cases if c["outcome"] == "invalid")
            if groups is not None:
                report = _rates(dict(report, group=options["group"]))
            elif not fresh:
                common = _summary((c for c in cases if c["seed"] in worker.PPO_TEST_MAPS), common)
            reports.append(report)
            del cases
    result = dict(run_id=run, update=update, policy=act_policy.version(actor), actor_sha256=sha256(weights).hexdigest(),
                  campaign_host=RETURNING_HOSTS[area] if area else CAMPAIGN_PIN,
                  first_area=area or "overgrowth", prior_runs=int(area is not None),
                  build_seconds=build, failures=failures)
    if groups is not None:
        return dict(result, maps=len(groups) * per_group, per_group=per_group, draw=worker.PPO_GROUP_DRAW,
                    groups=reports, total=_rates(dict(total, seconds=sum(r["seconds"] for r in reports))))
    failed_maps = {case["seed"] for case in failures}
    return dict(result, maps=len(panels[0]), valid_on_both_draws=len(panels[0]) - len(failed_maps),
                total=total, fresh=fresh, common_200=common, draws=reports)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--isolated-simulator", type=Path, required=True, metavar="GAME_ROOT")
    parser.add_argument("--history", type=Path, default=RUNS / "simulator-dashboard")
    parser.add_argument("--run-id", type=int, help="Require this active PPO run.")
    parser.add_argument("--update", type=int, help="Retained update of that run. Defaults to the latest.")
    parser.add_argument("--returning-player", action="store_true",
                        help="Use one prior run for native reward generation in this frozen evaluation only.")
    parser.add_argument("--underdocks", action="store_true",
                        help="Start in Underdocks with its epoch unlocked. Implies --returning-player.")
    panel = parser.add_mutually_exclusive_group()
    panel.add_argument("--fresh", action="store_true", help="Use only the reserved 500-map V8 panel.")
    panel.add_argument("--groups", type=int, nargs="+", choices=worker.PPO_GROUP_IDS,
                       help="Evaluate the specified V8 groups on one fixed draw per map.")
    parser.add_argument("--per-group", type=int, choices=worker.PPO_GROUP_SIZES,
                        help="Nested prefix of each selected group. Defaults to 50. Larger stages replay earlier maps.")
    args = parser.parse_args()
    if args.per_group and not args.groups:
        parser.error("--per-group requires --groups")
    if args.groups and len(set(args.groups)) != len(args.groups):
        parser.error("Each group may appear only once")
    result = evaluate(args.isolated_simulator, args.history, run_id=args.run_id, update=args.update,
                      fresh=args.fresh, groups=args.groups, per_group=args.per_group,
                      returning_player=args.returning_player, underdocks=args.underdocks)
    print(json.dumps(result, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
