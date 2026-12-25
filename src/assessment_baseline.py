"""Compare saved Act 1 assessments without launching workers or selecting policies."""

import argparse
from collections import Counter, defaultdict
from contextlib import closing
import json
from pathlib import Path
import sqlite3
from statistics import mean, median

from . import act_training, measurements, qualification
from .act_worker import HOLDOUTS
from .training import champion_archive, species
from .training.act_one import _require
from .training.storage import unique_fields


def _winner(raw, run, gen):
    # Historical runs can have different map schedules, population sizes and
    # selection rules. Only the archived record describes this generation.
    record = json.loads(raw, object_pairs_hook=unique_fields)
    legacy = isinstance(record, list)
    cases = record if legacy else record["cases"]
    seeds = act_training.SEEDS if legacy else record.get("seeds", act_training.SEEDS)
    _require(isinstance(seeds, (list, tuple)) and seeds and isinstance(cases, list), "Invalid trial panel")
    size = len(cases) // len(seeds)
    selective = not legacy and "qualification" in record
    _, winner = act_training.evaluate(run, gen, cases, seeds=seeds, size=size, legacy=legacy, selective=selective)
    if selective:
        qualification.summary(record["qualification"], winner["network"])
    return winner["network"]


def _read(path, db):
    _require(not path.is_symlink() and path.stat().st_size <= 128 * 1024, "Invalid assessment file")
    data = json.loads(path.read_bytes(), object_pairs_hook=unique_fields)
    header, rows = data["header"], data["rows"]
    run, gen, slot = header["run_id"], header["generation"], header["network"]
    _require(type(run) is int and 0 < run < 2**52 and type(gen) is int and 1 <= gen <= act_training.LIMIT
             and gen % measurements.INTERVAL == 0 and type(slot) is int and 0 <= slot < max(species.SIZES)
             and type(header["draw"]) is int and header["draw"] == measurements.DRAW
             and header["host"] in act_training.ACT_HOSTS
             and path == measurements._path(path.parent, run, gen), "Unexpected assessment identity")
    champion = db.execute("SELECT cases,model,digest FROM champions WHERE run=? AND gen=?", (run, gen)).fetchone()
    _require(champion and champion_archive.verify(*champion) == header["policy"], "Unmatched champion policy")
    _require(_winner(champion[0], run, gen) == slot, "Unmatched champion network")
    measurements._summary(header, rows)
    return header, {r["seed"]: r for r in rows}


def _stats(rows):
    deaths = [r["floor"] for r in rows if r["outcome"] == "death"]
    return dict(valid=len(rows), boss_reaches=sum(r["boss"] for r in rows),
                clears=len(rows) - len(deaths), deaths=len(deaths),
                mean_death_floor=mean(deaths) if deaths else None,
                median_death_floor=median(deaths) if deaths else None,
                death_floors=dict(sorted(Counter(deaths).items())))


def _valid(rows):
    return {s for s, row in rows.items() if row["outcome"] != "invalid"}


def _run(header, rows, common=None):
    seeds = _valid(rows)
    result = dict(run_id=header["run_id"], generation=header["generation"], network=header["network"],
                  policy=header["policy"], invalid=sorted(set(HOLDOUTS) - seeds),
                  observed=_stats([rows[s] for s in seeds]))
    if common is not None:
        result["matched"] = _stats([rows[s] for s in common])
    return result


def _panel(reports):
    common = set.intersection(*(_valid(rows) for _, rows in reports))
    return dict(matched_seeds=sorted(common), runs=[_run(header, rows, common) for header, rows in reports])


def baseline(directory):
    path = act_training.Checkpoints(directory).path
    _require(path.is_file() and not path.is_symlink(), "Missing or linked training database")
    groups = defaultdict(lambda: defaultdict(dict))
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        db.execute("PRAGMA trusted_schema=OFF")
        db.execute("BEGIN")
        for file in sorted(directory.glob("measurement-*.json")):
            header, rows = _read(file, db)
            groups[header["host"]][header["run_id"]][header["generation"]] = header, rows
    _require(groups, "No independent assessments")
    panels = []
    for host, by_run in sorted(groups.items()):
        histories = [by_run[k] for k in sorted(by_run)]
        common = set.intersection(*(set(h) for h in histories))
        panels.append(dict(host=host, assessments=sum(map(len, histories)),
                           latest=[_run(*h[max(h)]) for h in histories],
                           latest_common=_panel([h[max(common)] for h in histories]) if common else None))
    return dict(draw=measurements.DRAW, scheduled_per_panel=len(HOLDOUTS), hosts=panels, limitations=[
        "Saved generation champions only. Slots and policy hashes checked against archived records, no trace replay.",
        "Act 1 only, one fixed draw on reused maps. Do not infer campaign wins or rank training methods.",
        "Compare matched results within a host and generation. Invalid trials are excluded, possibly unevenly.",
        "Floor is the final map row. Death statistics exclude clears. Boss reaches include clears."])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", type=Path, default=measurements.RUNS / "simulator-dashboard")
    args = parser.parse_args()
    print(json.dumps(baseline(args.history), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
