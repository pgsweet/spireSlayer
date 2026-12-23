"""Periodic frozen Act 1 evaluation. Never write to the training store or select on results."""

import argparse
from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path
import re
import sqlite3

from . import act_worker as worker
from .act_training import ACT_HOSTS, Checkpoints, LIMIT
from .frozen_champion import WeightsEvicted, load_champion
from .holdout import compare, summarize
from .training.act_one import _require, _same_json
from .training.storage import atomic_output, unique_fields
from tests.check_divine_catalog import RUNS
from tests.check_linked_build import ACT_PIN

INTERVAL = 25
DRAW = 71001


def _path(directory, run, generation):
    return directory / f"measurement-{run}-{generation}.json"


def _frozen(directory, run, generation):
    _require(1 <= generation <= LIMIT and generation % INTERVAL == 0, "Not a measurement generation")
    model, info = load_champion(directory, generation)
    _require((info["run_id"], info["generation"]) == (run, generation), "Changed campaign")
    data = worker.pack_policy(model)
    digest = sha256(data).hexdigest()
    header = dict(run_id=run, generation=generation, network=info["network"], draw=DRAW,
                  policy=digest, host=ACT_PIN)
    return header, (info, digest, data)


def _summary(header, rows):
    _require(isinstance(rows, list) and len(rows) == len(worker.HOLDOUTS), "Missing evaluation trials")
    pending = set(worker.HOLDOUTS)
    for row in rows:
        _require(isinstance(row, dict) and row["seed"] in pending and
                 row["generation"] == header["generation"], "Unexpected evaluation trial")
        pending.remove(row["seed"])
        if row["outcome"] == "invalid":
            _require(set(row) == {"generation", "seed", "outcome"}, "Invalid trial has a score")
            continue
        _require(row["outcome"] in ("death", "boss_clear") and
                 all(type(row[k]) is int and row[k] >= 0 for k in ("floor", "kills", "hp"))
                 and 1 <= row["floor"] <= 16 and row["boss"] is (row["floor"] == 16)
                 and (row["hp"] > 0) == (row["outcome"] == "boss_clear")
                 and (not row["hp"] or row["boss"]) and re.fullmatch("[0-9a-f]{64}", row["trace"]),
                 "Invalid measurement result")
    return dict(summarize(rows), generation=header["generation"], network=header["network"])


def read(directory, run, generation):
    path = _path(directory, run, generation)
    if not path.is_file():
        return None
    _require(not path.is_symlink() and path.stat().st_size <= 128 * 1024, "Invalid measurement file")
    report = json.loads(path.read_bytes(), object_pairs_hook=unique_fields)
    try:
        header, _ = _frozen(directory, run, generation)
    except WeightsEvicted as saved:
        _require((saved.run_id, saved.generation) == (run, generation), "Changed campaign")
        header = dict(run_id=run, generation=generation, network=saved.network,
                      draw=DRAW, policy=saved.policy_hash, host=ACT_PIN)
    _require(any(_same_json(report["header"], dict(header, host=pin)) for pin in ACT_HOSTS),
             "Measurement does not match the frozen champion")
    return _summary(header, report["rows"])


def measure(lanes, directory, run, generation, cancelled=None):
    header, model = _frozen(directory, run, generation)
    rows = compare(lanes, [model], DRAW, cancelled=cancelled)
    result = _summary(header, rows)
    if cancelled is not None and cancelled.is_set():
        raise InterruptedError
    with atomic_output(_path(directory, run, generation)) as output:
        output.write(json.dumps(dict(header=header, rows=rows), allow_nan=False).encode())
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--isolated-simulator", type=Path, required=True)
    parser.add_argument("--history", type=Path, default=RUNS / "simulator-dashboard")
    args = parser.parse_args()
    path = Checkpoints(args.history).path
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        run, last = db.execute("SELECT run,gen FROM active WHERE id=1").fetchone()
    _require(INTERVAL <= last <= LIMIT, "No completed measurement interval")
    with worker.prepared(args.isolated_simulator) as lanes:
        for n in range(INTERVAL, last + 1, INTERVAL):
            try:
                result = read(args.history, run, n) or measure(lanes, args.history, run, n)
            except WeightsEvicted:
                result = dict(generation=n, unavailable="Champion weights no longer retained")
            print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
