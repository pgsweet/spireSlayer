"""Compare frozen Act 1 champions on fixed maps excluded from selection."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path
import sqlite3

from src import act_worker as worker
from src.act_training import CampaignConfig, Checkpoints, campaign_config, is_campaign_spec
from src.training.act_genetics import comparable_score
from src.frozen_champion import _winner, load_champion
from src.training.act_one import _require
from src.training.storage import atomic_output
from tests.check_divine_catalog import RUNS


def candidates(directory, count):
    path = Checkpoints(directory).path
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        db.execute("BEGIN")
        run, last, spec = db.execute("SELECT run,gen,spec FROM active WHERE id=1").fetchone()
        options = campaign_config(spec) if is_campaign_spec(spec) else CampaignConfig()
        rows = db.execute("SELECT gen,cases FROM champions WHERE run=? AND gen<=? AND model IS NOT NULL", (run, last))
        ranked = [_winner(run, gen, raw, options) for gen, raw in rows]
    seen = set()
    for winner in sorted((w for w in ranked if "fitness" in w),
                         key=lambda w: (comparable_score(w), w["generation"]), reverse=True):
        model, info = load_champion(directory, winner["generation"])
        _require(info["run_id"] == run, "Checkpoint changed")
        data = worker.pack_policy(model)
        digest = sha256(data).hexdigest()
        if digest not in seen:
            seen.add(digest)
            yield info, digest, data
            if len(seen) == count:
                return


def compare(lanes, models, draw, *, cancelled=None):
    _, directory, digest = lanes.runtime
    worker.bridge.verify_sources(directory, act=True)
    _require(worker.bridge._host_digest(directory) == digest, "Act host changed")

    def lane(index):
        results = []
        for seed in worker.HOLDOUTS[index::lanes.workers]:
            for info, fingerprint, data in models:
                if cancelled is not None and cancelled.is_set():
                    raise InterruptedError
                network = info["network"]
                request = [seed, draw, network, worker.payload_version(data), fingerprint, data]
                row = dict(generation=info["generation"], seed=seed)
                try:
                    case, after = lanes.send(index, request)
                except (RuntimeError, OSError) as exc:
                    lanes.recycle(index, exc)
                    results.append(dict(row, outcome="invalid"))
                    continue
                worker.validate_case(case, holdout=True)
                _require(after == fingerprint and (case["seed"], case["network"], case["draw"])
                         == (seed, network, draw), "Wrong holdout result")
                results.append(dict(row, outcome=case["outcome"], hp=case["hp"], kills=case["points"],
                                    floor=len(case["route"]), boss=case["route"][-1]["point_type"] == "Boss",
                                    trace=case["trace_sha256"]))
        return results

    with ThreadPoolExecutor(lanes.workers) as pool:
        return [row for batch in pool.map(lane, range(lanes.workers)) for row in batch]


def summarize(rows):
    valid = [r for r in rows if r["outcome"] != "invalid"]
    wins = [r for r in valid if r["outcome"] == "boss_clear"]

    def mean(group, field):
        return round(sum(r[field] for r in group) / len(group), 2) if group else None

    return dict(valid=len(valid), invalid=len(rows) - len(valid), wins=len(wins),
                bosses=sum(r["boss"] for r in valid), floor=mean(valid, "floor"),
                kills=mean(valid, "kills"), win_hp=mean(wins, "hp"))


def leaderboard(report, history):
    groups = {}
    for row in report["trials"]:
        gen = row["generation"]
        _require(type(gen) is int and 1 <= gen <= len(history), "Invalid generation")
        _require(row["outcome"] in ("invalid", "death", "boss_clear"), "Unknown result")
        groups.setdefault(gen, []).append(row)
    _require(1 <= len(groups) <= 10, "Invalid comparison")
    scores = []
    for gen, rows in groups.items():
        _require(sorted(r["seed"] for r in rows) == list(worker.HOLDOUTS), "Incomplete comparison")
        scores.append(dict(summarize(rows), generation=gen))
    scores.sort(key=lambda s: (-s["wins"], -s["valid"]))
    return dict(run_id=report["run_id"], scores=scores)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--isolated-simulator", type=Path, required=True)
    parser.add_argument("--history", type=Path, default=RUNS / "simulator-dashboard")
    args = parser.parse_args()
    models = list(candidates(args.history, 10))
    _require(models, "No scored champions")
    draw = 71001
    with worker.prepared(args.isolated_simulator) as lanes:
        rows = compare(lanes, models, draw)
    scores = []
    for info, fingerprint, _ in models:
        gen = info["generation"]
        score = summarize([r for r in rows if r["generation"] == gen])
        scores.append(dict(score, generation=gen, network=info["network"], policy=fingerprint))
        print(gen, score)
    report = dict(run_id=models[0][0]["run_id"], draw=draw, scores=scores, trials=rows)
    with atomic_output(args.history / "holdout.json") as output:
        output.write(json.dumps(report, allow_nan=False).encode())


if __name__ == "__main__":
    main()
