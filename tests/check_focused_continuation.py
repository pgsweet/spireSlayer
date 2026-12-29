"""One intact Focused block in a new store, then frozen four-checkpoint averaging."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

from src import ppo_archive, ppo_checkpoint as store
from src.dashboard import Runs
from src.ppo_training import PPOTraining
from src.training import act_policy, ppo
from src.training.act_one import _require
from tests.analyze_combat_grid import summary
from tests.check_divine_catalog import RUNS
from tests.check_v10 import evaluate


def average(actors):
    """Equal weights, same training lineage. Never blend optimizers or affect collection."""
    _require(len(actors) == 4 and all(type(a) is act_policy.V10Policy for a in actors),
             "Expected four V10 policies")
    result = act_policy.unpack(act_policy.pack(actors[0]))
    for actor in actors[1:]:
        actor._topology()
        for dest, src in zip(result._parameters(), actor._parameters(), strict=True):
            dest += src
    for param in result._parameters():
        param /= len(actors)
    return act_policy.unpack(act_policy.pack(result))


def frozen(checkpoints, run, start, expected):
    with checkpoints._snapshot() as (db, (actual, state, history, assessments)):
        end = start + store.CAMPAIGN_INTERVAL
        _require(actual == run and len(history) == end and history[-1].get("focused")
                 and assessments[-1]["update"] == end and ppo.pack(state) == expected,
                 "Changed or incomplete Focused continuation")
        snapshots = [(n, act_policy.unpack(raw)) for n, raw in db.execute(
            "SELECT n,actor FROM batches WHERE run=? AND n>? AND actor IS NOT NULL ORDER BY n", (run, start))]
        _require([n for n, _ in snapshots] == list(range(start + store.INTERVAL, end + 1, store.INTERVAL))
                 and act_policy.pack(snapshots[-1][1]) == act_policy.pack(state.actor),
                 "Missing retained policies")
        return state.actor, average([a for _, a in snapshots])


def confirm(root, history, folder, run, start):
    """Reconstruct only the three frozen actors from a completed isolated block."""
    summary = json.loads((history / "summary.json").read_text())
    end = start + store.CAMPAIGN_INTERVAL
    _require((summary["run"], summary["start"], summary["end"]) == (run, start, end),
             "Wrong comparison block")
    checkpoints = store.Checkpoints(history / "continuation")
    with checkpoints._snapshot() as (db, (actual, state, rows, assessments)):
        _require(actual == run and len(rows) == end and rows[-1].get("focused")
                 and assessments[-1]["update"] == end, "Changed continuation")
        retained = [act_policy.unpack(db.execute(
            "SELECT actor FROM batches WHERE run=? AND n=?", (run, n)).fetchone()[0])
            for n in range(start, end + 1, store.INTERVAL)]
        actors = {"source": retained[0], "last": state.actor, "average": average(retained[1:])}
    _require(all(sha256(act_policy.pack(actor)).hexdigest() == summary["models"][name]["sha256"]
                 for name, actor in actors.items()), "Changed frozen comparison")
    evaluate(root, folder, actors, secondary=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--isolated-simulator", type=Path, required=True)
    parser.add_argument("--history", type=Path, required=True)
    parser.add_argument("--run-id", type=int, required=True)
    parser.add_argument("--update", type=int, required=True)
    parser.add_argument("--folder", type=Path, required=True)
    parser.add_argument("--cuda", action="store_true")
    parser.add_argument("--confirm", action="store_true",
                        help="Use a completed comparison folder as history and evaluate a second panel only")
    args = parser.parse_args()
    root, start, run = args.isolated_simulator, args.update, args.run_id
    folder = args.folder.resolve()
    _require(folder.parent == RUNS.resolve() and not folder.exists() and start % store.CAMPAIGN_INTERVAL == 0
             and 0 < start <= store.LIMIT - store.CAMPAIGN_INTERVAL, "Use a new runs directory and complete block")
    folder.mkdir()
    if args.confirm:
        return confirm(root, args.history, folder, run, start)
    arm = folder / "continuation"
    checkpoints = ppo_archive.restore(store.Checkpoints(args.history), arm, start, run_id=run)
    job = PPOTraining(Runs(arm), (root,), cuda=args.cuda)
    _require(job.run_id == run and job.focused and job.update == start and not job._due(),
             "Expected a complete Focused source")
    source = act_policy.unpack(act_policy.pack(job.state.actor))
    _require(job.request(start, run, updates=store.CAMPAIGN_INTERVAL) == run, "Continuation did not start")
    job.runs.worker.join()
    _require(job.status == "completed", job.error or "Incomplete job")
    last, mean = frozen(checkpoints, run, start, ppo.pack(job.state))
    actors = {"source": source, "last": last, "average": mean}
    measures = {name: dict(probe=summary(actor), sha256=sha256(act_policy.pack(actor)).hexdigest())
                for name, actor in actors.items()}
    rows = job.history[start:]
    result = dict(run=run, start=start, end=job.update, models=measures, timing=job.profile.view(),
                  behavior=sum((Counter(row["behavior"]) for row in rows), Counter()),
                  replacements=sum(row["replacements"] for row in rows))
    with (folder / "summary.json").open("x") as output:
        json.dump(result, output, indent=2, allow_nan=False)
    evaluate(root, folder, actors)


if __name__ == "__main__":
    main()
