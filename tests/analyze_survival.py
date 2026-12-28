"""Compare frozen V8 survival on common area/seed pairs across rate replications."""

import argparse
from collections import Counter
from itertools import combinations
import json
from pathlib import Path
from statistics import mean

from src import act_worker as worker, ppo_checkpoint, ppo_evaluation
from src.training.act_one import _require
from tests import analyze_learning as learning


def check_schedules(runs, *, updates=100):
    """Check every possible slot, including reserves, before starting rate replications."""
    _require(len(runs) >= 2 and len(set(runs)) == len(runs), "Supply distinct run IDs")
    seen = set()
    for run in runs:
        for n in range(1, updates + 1):
            for depth in range(worker.PPO_RESERVES + 1):
                slots = ppo_checkpoint.schedule(run, n, depth, history=[{}] * (n - 1), action=True, mixed=True)
                for _, draw in slots:
                    _require(draw not in seen, f"Action draw overlap at run {run}, update {n}, reserve {depth}")
                    seen.add(draw)
    return dict(runs=runs, updates=updates, draws_per_run=len(seen) // len(runs))


def training_pairs(run, records):
    """Verify completed slots against their own primary and reserve schedules."""
    pairs = set()
    for record in records:
        n = record["update"]
        history = [{}] * (n - 1)  # The mixed schedule uses only the number of prior updates.
        pending = {i: (case[0], case[1]) for i, case in enumerate(record["cases"])}
        replacements = 0
        for depth in range(worker.PPO_RESERVES + 1):
            batch = ppo_checkpoint.schedule(run, n, depth, history=history, mixed=True, action=True)
            pending = {i: pair for i, pair in pending.items() if pair != batch[i]}
            if not pending:
                break
            replacements += len(pending)
        _require(not pending, "Training pair outside the run schedule")
        _require(replacements == record["replacements"], "Inconsistent training replacements")
        pairs.update((c[0], c[1]) for c in record["cases"])
    return pairs


def overlap(pairs):
    """Repeated draws need not correspond to the same map. Count both intersections."""
    rows = []
    for left, right in combinations(pairs, 2):
        for mode, a in pairs[left].items():
            b = pairs[right][mode]
            draws = {d for _, d in a} & {d for _, d in b}
            rows.append(dict(runs=[left, right], mode=mode, slots=[len(a), len(b)],
                             shared_draws=len(draws), shared_pairs=len(a & b)))
    return rows


def _entry(visits):
    return dict(samples=len(visits), hp=round(mean(v["hp"] for v in visits), 2) if visits else None,
                deck=round(mean(len(v["cards"]) for v in visits), 2) if visits else None)


def summary(cases):
    result = ppo_evaluation._summary(cases)
    for i, act in enumerate(result["acts"]):
        reached = act["reached_boss"]
        act["boss_conversion"] = act["cleared"] / reached if reached else None
        act["deaths_before_boss"] = act["entered"] - reached
        act["room_visits"] = Counter(point["point_type"] for c in cases if len(c["acts"]) > i
                                     for point in c["acts"][i]["route"])
        visits = [(c["metrics"]["bosses"][i], c["acts"][i]) for c in cases
                  if len(c.get("metrics", {}).get("bosses", [])) > i]
        act["boss_entry"] = _entry([v for v, _ in visits])
        act["entry_won"] = _entry([v for v, stage in visits if stage["cleared"]])
        act["entry_lost"] = _entry([v for v, stage in visits if not stage["cleared"]])
        for name, boss in act["bosses"].items():
            damage = [v["damage_bp"] for v, stage in visits if not stage["cleared"]
                      and stage["boss"] == name and v["damage_bp"] is not None]
            boss.update(loss_samples=len(damage), loss_damage_pct=round(mean(damage) / 100, 2) if damage else None)
    return result


def compare(panels):
    """Intersect globally. Keep a seed seen in both areas as two paired conditions."""
    valid = set.intersection(*({k for k, c in panel.items() if c["outcome"] != "invalid"}
                               for panel in panels.values()))
    by_area = {area: sorted(k for k in valid if k[0] == area) for area in worker.MIXED_AREAS}
    _require(all(by_area.values()), "No comparable outcomes in a starting area")
    failures, policies = [], []
    reference = None
    for (run, mode), panel in panels.items():
        for area in by_area:
            errors = Counter(c["reason"] for (a, _), c in panel.items() if a == area and c["outcome"] == "invalid")
            if errors:
                failures.append(dict(run=run, mode=mode, area=area, errors=errors))
        cases = [panel[k] for k in sorted(valid)]
        if mode == "source":
            if reference is not None:
                _require(cases == reference, "Frozen source changed on a shared map")
                continue
            reference = cases
        areas = {area: ppo_evaluation._summary(panel[k] for k in keys) for area, keys in by_area.items()}
        policies.append(dict(run=None if mode == "source" else run, mode=mode, by_area=areas, **summary(cases)))
    return dict(area_seed_pairs=len(valid), unique_seed_names=len({s for _, s in valid}),
                invalid=failures, policies=policies)


def analyze(folders):
    _require(folders, "At least one experiment folder is required")
    pairs, panels = {}, {}
    for folder in folders:
        info, actors, histories = learning.learners(folder, rate_only=True)
        run = info["run"]
        _require(type(run) is int and run not in pairs, "Expected distinct training run IDs")
        spec = {k: info[k] for k in ("source", "backend", "updates")}
        if not pairs:
            baseline = spec
        _require(spec == baseline, "Training source, backend or length changed")
        pairs[run] = {mode: training_pairs(run, records) for mode, records in histories.items()}
        for name, actor in actors.items():
            panels[run, name] = {
                (area, seed): c for area in worker.MIXED_AREAS
                for seed, c in learning.panel_cases(folder, area, name, actor).items()
            }
    return dict(**baseline, training_overlap=overlap(pairs), **compare(panels), notes=[
        "Areas share seed names. Replications reuse the same maps. Interpret each policy separately.",
        "Training overlap compares completed slots in the same arm across runs.",
        "Entry HP and deck size cover measured boss visits only. Survivor groups differ by policy.",
        "Damage on losses is HP removed from the sole starting enemy, where measurable.",
        "Room visits include repeat visits to a room type. Deaths identify the final map room only.",
        "Survival and route choices affect exposure. Non-boss killers are unavailable.",
    ])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", type=Path, nargs="*", help="Complete experiment folders")
    parser.add_argument("--check-schedules", nargs="+", type=int, metavar="RUN_ID",
                        help="Check action draws before 100-update replications")
    args = parser.parse_args()
    if bool(args.check_schedules) == bool(args.folders):
        parser.error("Supply experiment folders or --check-schedules")
    report = check_schedules(args.check_schedules) if args.check_schedules else analyze(args.folders)
    print(json.dumps(report, indent=2, allow_nan=False))
