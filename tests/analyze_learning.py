"""Summarize matched experiments without running the simulator or modifying a learner."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean, median

from src import act_worker as worker, ppo_checkpoint
from src.training import act_policy
from src.training.act_one import _require
from tests.check_learning import _load, comparison_modes
from tests.check_linked_build import RETURNING_HOSTS


def _training(records):
    times = [r["seconds"] for r in records[1:]]
    games = [row for r in records for row in r["cases"]]
    choices = Counter()
    for row in records:
        choices.update(row["choices"])
    pairs = [pair for row in records for pair in row.get("pairs", ())]
    summary = dict(games=len(games), replacements=sum(r["replacements"] for r in records),
                   warm_mean=mean(times), warm_median=median(times), steps=sum(row[5] for row in games),
                   clears=[sum(row[4] >= act for row in games) for act in (1, 2, 3)],
                   choices=choices, kl=mean(r["metrics"]["kl"] for r in records),
                   entropy=mean(r["metrics"]["entropy"] for r in records))
    if any(r.get("reached") for r in records):
        summary.update(reached=sum(r["reached"] for r in records), pairs=len(pairs),
                       alternate_better=sum(p["delta"] < 0 for p in pairs),
                       ties=sum(p["delta"] == 0 for p in pairs),
                       kinds=Counter(p["kind"] for p in pairs))
    return summary


def panel_cases(folder, area, name, actor):
    """Return the full frozen panel, including explicitly unscored attempts."""
    panel = json.loads((folder / f"{area}-{name}.json").read_text())
    _require(panel["area"] == area and panel["host"] == RETURNING_HOSTS[area] and panel["mode"] == name
             and panel["actor"] == sha256(act_policy.pack(actor)).hexdigest(), "Wrong evaluation lineage")
    expected = [seed for group in worker.PPO_GROUP_IDS
                for seed in worker.evaluation_panel(actor, group=group, per_group=50)]
    rows = {}
    for seed, case in zip(expected, panel["cases"], strict=True):
        _require(case["seed"] == seed and seed not in rows and type(case["draw"]) is int
                 and case["draw"] == worker.PPO_GROUP_DRAW, "Changed evaluation map")
        if case["outcome"] == "invalid":
            _require(case.keys() == {"seed", "draw", "outcome", "reason"}
                     and case["reason"] in worker.EvaluationFailure.REASONS + ("worker_exchange",),
                     "Invalid evaluation failure")
        else:
            worker.validate_case(case, ppo_eval=True, independent=True, action=True)
        rows[seed] = case
    return rows


def _panel(folder, area, name, actor):
    cases = panel_cases(folder, area, name, actor)
    return {seed: (c["clears"], len(c["acts"]) == 3 and c["acts"][-1]["route"][-1]["point_type"] == "Boss")
            for seed, c in cases.items() if c["outcome"] != "invalid"}


def _paired(rows):
    # One common denominator for every model in this area. Never convert invalid to lost.
    common = set.intersection(*(set(r) for r in rows.values()))
    _require(common, "No comparable outcomes")
    for name, results in rows.items():
        yield dict(model=name, valid=len(results), common=len(common),
                   clears=[sum(results[s][0] >= act for s in common) for act in (1, 2, 3)],
                   final_boss=sum(results[s][1] for s in common),
                   gained_vs_control=sum(results[s][0] > 0 and rows["control"][s][0] == 0 for s in common),
                   lost_vs_control=sum(rows["control"][s][0] > 0 and results[s][0] == 0 for s in common))


def learners(folder, *, rate_only, include_prompts=False):
    """Verify aligned histories and load the exact source and final actors."""
    actors, histories = {}, {}
    modes = comparison_modes(rate_only) + (("prompts",) if include_prompts else ())
    for mode in modes:
        sub = folder / mode
        info, *records = [json.loads(line) for line in (sub / "results.jsonl").read_text().splitlines()]
        key = tuple(info[k] for k in ("source", "run", "backend", "updates"))
        _require(info["mode"] == mode and type(info["updates"]) is int and 1 < info["updates"] == len(records)
                 and [r["update"] for r in records] == list(range(1, info["updates"] + 1))
                 and all(len(r["cases"]) == ppo_checkpoint.GAMES for r in records), "Mismatched learning histories")
        if mode == "control":
            baseline, first, reference = key, records[0]["cases"], info
            actors["source"] = _load(sub, "initial", info["source"]).actor
        _require(key == baseline and records[0]["cases"] == first, "Mismatched learning histories")
        actors[mode] = _load(sub, info["updates"], records[-1]["checkpoint"]).actor
        histories[mode] = records
    return reference, actors, histories


def analyze(folder, *, rate_only=False):
    _, actors, histories = learners(folder, rate_only=rate_only)
    for mode, records in histories.items():
        print(json.dumps(dict(arm=mode, **_training(records))))
    for area in worker.MIXED_AREAS:
        rows = {name: _panel(folder, area, name, actor) for name, actor in actors.items()}
        for result in _paired(rows):
            print(json.dumps(dict(area=area, **result)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, required=True)
    parser.add_argument("--rate-only", action="store_true", help="Compare only control and rate with the source")
    args = parser.parse_args()
    analyze(args.folder, rate_only=args.rate_only)
