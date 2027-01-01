"""Compare a mixed V10 policy to its verified starting actor on the third development panel."""

import argparse
from hashlib import sha256
from pathlib import Path

from src.ppo_checkpoint import Checkpoints
from src.training import act_policy
from src.training.act_one import _require
from tests.check_divine_catalog import RUNS
from tests.check_mixed_ppo import _emit
from tests.check_v10 import evaluate


def selected(store, run, update):
    with store._snapshot() as (db, (actual, state, rows, assessments)):
        _require(actual == run and 0 < update <= len(rows) and rows[-1].get("v10")
                 and rows[-1].get("mixed") and rows[-1].get("source"), "Expected a mixed V10 warm start")
        if update == len(rows):
            actor = state.actor
        else:
            _require(any(row["update"] == update for row in assessments), "Missing retained assessment")
            raw, = db.execute("SELECT actor FROM batches WHERE run=? AND n=?", (run, update)).fetchone()
            actor = act_policy.unpack(raw)
        source = {k: rows[-1]["source"][k] for k in ("run_id", "update", "actor_sha256")}
    parent = store.load_parent(dict(source, via_run_id=run, via_update=len(rows)))
    _require(type(actor) is type(parent) is act_policy.V10Policy and
             sha256(act_policy.pack(parent)).hexdigest() == source["actor_sha256"], "Wrong V10 parent")
    return source, {"source": parent, "candidate": actor}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--isolated-simulator", type=Path, required=True)
    parser.add_argument("--history", type=Path, required=True)
    parser.add_argument("--run-id", type=int, required=True)
    parser.add_argument("--update", type=int, required=True)
    parser.add_argument("--folder", type=Path, required=True)
    args = parser.parse_args()
    folder = args.folder.resolve()
    _require(folder.parent == RUNS.resolve() and not folder.exists(), "Choose a new folder directly under runs/")
    source, actors = selected(Checkpoints(args.history), args.run_id, args.update)
    _emit(source=source, run=args.run_id, update=args.update)
    folder.mkdir()
    evaluate(args.isolated_simulator, folder, actors, third=True)


if __name__ == "__main__":
    main()
