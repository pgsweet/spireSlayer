"""Compare two consecutive completed Focused blocks on the same development campaigns."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

from src import act_worker, ppo_checkpoint as store, ppo_evaluation
from src.training import act_policy
from src.training.act_one import _require
from tests.analyze_focused_reset import read_cases
from tests.check_divine_catalog import RUNS
from tests.check_focused_continuation import average
from tests.check_v10 import evaluate, panel


def windows(checkpoints, run, end):
    """Use exactly the last two blocks. Never sample checkpoints by evaluation scores."""
    span = store.CAMPAIGN_INTERVAL
    _require(2 * span <= end <= store.LIMIT and end % span == 0, "Expected two complete blocks")
    start = end - 2 * span
    with checkpoints._snapshot() as (db, (actual, state, history, assessments)):
        _require(actual == run and len(history) == end and assessments and assessments[-1]["update"] == end
                 and all(row.get("focused") for row in history[start:]), "Wrong Focused baseline")
        snapshots = [(n, act_policy.unpack(raw)) for n, raw in db.execute(
            "SELECT n,actor FROM batches WHERE run=? AND n>? AND actor IS NOT NULL ORDER BY n", (run, start))]
        _require([n for n, _ in snapshots] == list(range(start + store.INTERVAL, end + 1, store.INTERVAL))
                 and act_policy.pack(snapshots[-1][1]) == act_policy.pack(state.actor), "Missing retained actors")
    # The frozen panel driver uses the name 'source' to choose the common cohort.
    older = [a for n, a in snapshots if n <= end - span]
    newer = [a for n, a in snapshots if n > end - span]
    return {"source": newer[-1], "average": average(newer), "previous": older[-1],
            "previous-average": average(older)}


def compare(rows):
    common = set.intersection(*(set(data) for data in rows.values()))
    result = {}
    for area in (*act_worker.MIXED_AREAS, "all"):
        keys = sorted(k for k in common if area == "all" or k[0] == area)
        _require(keys, "No matched development campaigns in one or both areas")
        result[area] = {}
        for name, data in rows.items():
            report = ppo_evaluation._summary(data[k] for k in keys)
            result[area][name] = dict(matched=len(keys), bosses=[a["reached_boss"] for a in report["acts"]],
                                      clears=[a["cleared"] for a in report["acts"]])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--isolated-simulator", type=Path, required=True)
    parser.add_argument("--history", type=Path, required=True)
    parser.add_argument("--run-id", type=int, required=True)
    parser.add_argument("--update", type=int, required=True)
    parser.add_argument("--folder", type=Path, required=True)
    parser.add_argument("--secondary", action="store_true")
    args = parser.parse_args()
    folder = args.folder.resolve()
    _require(folder.parent == RUNS.resolve() and not folder.exists(), "Use a new directory under runs/")
    actors = windows(store.Checkpoints(args.history), args.run_id, args.update)
    fingerprints = {name: sha256(act_policy.pack(actor)).hexdigest() for name, actor in actors.items()}
    folder.mkdir()
    evaluate(args.isolated_simulator, folder, actors, secondary=args.secondary)
    seeds = panel(actors["source"], secondary=args.secondary)
    rows = {name: read_cases(folder, name, fingerprint, seeds) for name, fingerprint in fingerprints.items()}
    report = dict(run=args.run_id, update=args.update, previous=args.update - store.CAMPAIGN_INTERVAL,
                  secondary=args.secondary, actors=fingerprints, valid={name: len(v) for name, v in rows.items()},
                  comparison=compare(rows))
    with (folder / "summary.json").open("x") as output:
        json.dump(report, output, indent=2, allow_nan=False)
    print(json.dumps(report, allow_nan=False))


if __name__ == "__main__":
    main()
