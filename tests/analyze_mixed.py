"""Read-only reproduction of the mixed V8 regression study. No simulation or training."""

import argparse
from collections import Counter, defaultdict
import json
from math import comb
from pathlib import Path

from src import act_worker
from src.ppo_checkpoint import Checkpoints


def _paired(folder):
    for area in ("overgrowth", "underdocks"):
        panels = [json.loads((folder / f"recovered-{area}-{n}.json").read_text(encoding="utf-8"))
                  for n in (500, 2500)]
        if any(len(rows) != 250 or len({c["seed"] for c in rows}) != 250 for rows in panels):
            raise ValueError("Missing or duplicate frozen maps")
        results = defaultdict(Counter)
        for i, (a, b) in enumerate(zip(*panels, strict=True)):
            if a["seed"] != b["seed"] or a["draw"] != 73001 or b["draw"] != 73001:
                raise ValueError("Unpaired frozen maps")
            for case in (a, b):
                if case["outcome"] != "invalid":
                    act_worker.validate_case(case, ppo_eval=True, independent=True, action=True)
            if "invalid" in (a["outcome"], b["outcome"]):
                continue
            for key, read in (
                ("boss", lambda c: c["acts"][0]["route"][-1]["point_type"] == "Boss"),
                ("act1", lambda c: c["acts"][0]["cleared"]),
                ("act3", lambda c: len(c["acts"]) == 3),
                ("final", lambda c: len(c["acts"]) == 3 and c["acts"][-1]["route"][-1]["point_type"] == "Boss"),
                ("win", lambda c: c["outcome"] == "victory"),
                (f"group{i // 50 + 1}", lambda c: c["acts"][0]["cleared"]),
            ):
                results[key][read(a), read(b)] += 1
        for key, counts in results.items():
            old, new, both = counts[True, False], counts[False, True], counts[True, True]
            n = old + new
            p = min(1, 2 * sum(comb(n, i) for i in range(min(old, new) + 1)) / 2**n)
            print(area, key, dict(pairs=counts.total(), earlier=old + both, later=new + both,
                                  earlier_only=old, later_only=new, paired_p=round(p, 5)))


def _associations(cells):
    # Standardize to strata occupied by exposed games, dropping strata without a comparator.
    data = defaultdict(Counter)
    for cell in cells.values():
        total, wins = cell[None]
        for item, (n, cleared) in cell.items():
            if item is not None and n < total:
                data[item].update(games=n, wins=cleared, expected=n * (wins - cleared) / (total - n))
    for item, row in sorted(data.items()):
        if row["games"] >= 2000:
            print(item, row["wins"], row["games"],
                  round(100 * (row["wins"] - row["expected"]) / row["games"], 2))


def _training(db, run):
    phases = defaultdict(Counter)
    scores = defaultdict(list)
    bosses = defaultdict(Counter)
    cells = defaultdict(lambda: defaultdict(lambda: [0, 0]))
    sizes = defaultdict(lambda: defaultdict(lambda: [0, 0]))
    stmt = "SELECT n,record,assessment FROM batches WHERE run=? ORDER BY n"
    for n, raw, report in db.execute(stmt, (run,)):
        row = json.loads(raw)
        k = (n - 1) // 500
        phase = phases[k]
        phase.update(row["decisions"])
        phase.update(row["metrics"])
        if report:
            panel = json.loads(report)
            phase.update(panel["probe"])
            rows = panel["results"]
            for c in rows["campaign"] if isinstance(rows, dict) else ():
                if c["outcome"] != "invalid":
                    phase.update(valid=1, first=c["acts"][0]["cleared"], third=len(c["acts"]) == 3)
        for i, case in enumerate(row["cases"]):
            score = case["fitness"] / 10
            scores[case["clears"]].append(score)
            phase.update(fitness=score, act1=case["acts"][0]["cleared"], act3=len(case["acts"]) == 3,
                         wins=case["outcome"] == "victory")
            phase[f"area{i % 2}"] += case["acts"][0]["cleared"]
            snapshots = case["metrics"].get("bosses", ())
            if len(snapshots) != sum(act["route"][-1]["point_type"] == "Boss" for act in case["acts"]):
                raise ValueError("Incomplete boss coverage")
            for j, snapshot in enumerate(snapshots):
                act = case["acts"][j]
                cleared = act["cleared"]
                cards = snapshot["cards"]
                boss = act["boss"]
                bosses[j + 1, boss].update(entries=1, hp=snapshot["hp"], wins=cleared)
                if j == 0:
                    key = (k, boss, snapshot["hp"] // 10)
                    size = len(cards) // 5
                    items = [("card", name) for name in sorted(set(cards))]
                    items.extend(("relic", name) for name in case["metrics"]["held"][0])
                    for cell, tags in ((cells[key, size], items), (sizes[key], [("size", size * 5)])):
                        for item in [None, *tags]:
                            cell[item][0] += 1
                            cell[item][1] += cleared
                    phase.update(deck=len(cards), entered=1)
    for k, rows in phases.items():
        print((k + 1) * 500, dict(rows))
    for level, values in sorted(scores.items()):
        print("fitness", level, len(values), min(values), sum(values) / len(values), max(values))
    for boss, counts in sorted(bosses.items()):
        print(boss, dict(counts))
    _associations(cells)
    _associations(sizes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", type=Path, required=True)
    parser.add_argument("--panels", type=Path, required=True)
    args = parser.parse_args()
    _paired(args.panels)
    with Checkpoints(args.history)._snapshot() as (connection, (run_id, _, history, _)):
        if len(history) != 2500 or not history[-1].get("mixed") or history[-1].get("v9"):
            raise ValueError("Expected a complete mixed V8 run")
        _training(connection, run_id)
