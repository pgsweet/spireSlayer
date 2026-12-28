"""List saved PPO learners or restore one into a new, separate directory."""

import argparse
from contextlib import closing
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from . import ppo_checkpoint as store
from .training.act_one import _require


def _available(db, run_id):
    if run_id is None:
        row = db.execute("SELECT run,n FROM learners ORDER BY id DESC LIMIT 1").fetchone()
    else:
        _require(type(run_id) is int and 0 < run_id < 2**52, "Invalid PPO run ID")
        row = db.execute("SELECT run,n FROM learners WHERE run=?", (run_id,)).fetchone()
    _require(row is not None, "Missing PPO run")
    run, head = row
    _require(type(run) is int and 0 < run < 2**52 and type(head) is int and 1 <= head <= store.LIMIT,
             "Invalid PPO run")
    # A pre-retention database can still export its latest complete state.
    earlier = []
    if db.execute("SELECT 1 FROM sqlite_schema WHERE type='table' AND name='learner_archive'").fetchone():
        earlier = [n for n, in db.execute("SELECT n FROM learner_archive WHERE run=? ORDER BY n", (run,))]
        _require(all(type(n) is int and 0 < n < head and n % store.CAMPAIGN_INTERVAL == 0 for n in earlier),
                 "Invalid PPO archive index")
    return run, [*earlier, head]


def available(source, run_id=None):
    """List full learner positions. Restoration verifies the actual state and history."""
    with source._reader() as db:
        return _available(db, run_id)


def restore(source, output, update, *, run_id=None):
    """Publish one checked history prefix. Never rewind the source or overwrite a destination."""
    _require(type(update) is int and 1 <= update <= store.LIMIT, "Invalid PPO update")
    output = Path(output)
    _require(not output.exists() and not output.is_symlink(), "Expected a new PPO directory")
    with TemporaryDirectory(dir=output.parent) as work:
        staging = Path(work) / "verified"
        staging.mkdir()
        target = store.Checkpoints(staging)
        with source._reader() as db, closing(db.cursor()) as rows, closing(target._connect()) as copy, copy:
            run, positions = _available(db, run_id)
            _require(update in positions, "Full PPO learner unavailable for that update")
            latest = update == positions[-1]
            query = ("SELECT run,n,spec,state,digest FROM learners WHERE run=? AND n=?" if latest else
                     "SELECT run,n,spec,state,digest FROM learner_archive WHERE run=? AND n=?")
            row = db.execute(query, (run, update)).fetchone()
            copy.execute("BEGIN IMMEDIATE")
            store._create_tables(copy)
            copy.execute("INSERT INTO learners(run,n,spec,state,digest) VALUES (?,?,?,?,?)", row)
            # Stream only this learner's evidence. Keep the same run and update
            # keys so the schedule, assessment cadence and optimizer RNG resume.
            rows.execute("SELECT run,n,record,actor,fingerprint,digest,assessment,assessment_digest "
                         "FROM batches WHERE run=? AND n<=? ORDER BY n", (run, update))
            copy.executemany("INSERT INTO batches(run,n,record,actor,fingerprint,digest,assessment,assessment_digest) "
                             "VALUES (?,?,?,?,?,?,?,?)", rows)
        # Release the source read transaction before the expensive checkpoint audit.
        restored, _, history, panels = target.load()
        _require((restored, len(history)) == (run, update), "Unexpected PPO learner")
        if not latest and update % store.INTERVAL == 0:
            _require(panels and panels[-1]["update"] == update, "Missing archived PPO assessment")
        staging.rename(output)
    return store.Checkpoints(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", type=Path, required=True, help="Source checkpoint directory (read only)")
    parser.add_argument("--run-id", type=int, help="Defaults to the latest run")
    parser.add_argument("--update", type=int, help="Full learner position to restore")
    parser.add_argument("--output", type=Path, help="New directory for the verified learner and history")
    args = parser.parse_args()
    if (args.update is None) != (args.output is None):
        parser.error("Supply --update and --output together, or omit both to list full checkpoints")
    source = store.Checkpoints(args.history)
    if args.output is None:
        run, positions = available(source, args.run_id)
        print(json.dumps(dict(run_id=run, updates=positions)))
    else:
        saved = restore(source, args.output, args.update, run_id=args.run_id)
        print(f"Verified PPO learner at update {args.update} in {saved.path}")


if __name__ == "__main__":
    main()
