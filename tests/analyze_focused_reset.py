"""Read-only matched campaign report for tests.check_focused_reset."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean

from src import act_worker, ppo_checkpoint, ppo_evaluation
from src.training import act_policy, ppo
from src.training.act_one import _require
from src.training.storage import unique_fields
from tests.analyze_ppo_decks import _cases
from tests.check_focused_reset import check_draws, variants
from tests.check_learning import _load
from tests.check_linked_build import OPENING_HOSTS, RETURNING_HOSTS, THORNS_HOSTS
from tests.check_v10 import panel


MODES = ("intact", "reset_adam", "warm")
AREAS = (*act_worker.MIXED_AREAS, "all")


def read_cases(folder, name, fingerprint, seeds, *, hosts=None):
    panels = {area: json.loads((folder / f"{area}-{name}.json").read_text(), object_pairs_hook=unique_fields)
              for area in act_worker.MIXED_AREAS}
    actual = {area: data["host"] for area, data in panels.items()}
    _require(actual in (RETURNING_HOSTS, OPENING_HOSTS, THORNS_HOSTS) and hosts in (None, actual), "Wrong panel hosts")
    # The shared deck audit also validates map membership, draw, actor and every case.
    return {(area, case["seed"]): case for area, case in _cases(panels, name, fingerprint, seeds)
            if case["outcome"] != "invalid"}


def read_arm(arm, run, mode):
    with (arm / "results.jsonl").open() as stream:
        header, *rows = [json.loads(line, object_pairs_hook=unique_fields) for line in stream]
    n = len(rows)
    _require(header["mode"] == mode and header["run"] == run and header["updates"] == n and 2 <= n <= 100
             and header["backend"] in ("cuda", "numpy")
             and all(r["update"] == i and len(r["cases"]) == ppo_checkpoint.GAMES
                     for i, r in enumerate(rows, 1)), "Inconsistent reset training log")
    source = _load(arm, "initial", header["source"])
    final = _load(arm, str(n), rows[-1]["checkpoint"]).actor
    _require(type(source.actor) is type(final) is act_policy.V10Policy, "Expected V10 learner")
    return header, (rows[0]["cases"], rows[0]["pairs"]), source, final


def summarize(cases):
    stats = ppo_evaluation._summary(cases)
    second = stats["acts"][1]
    rooms = dict(second["deaths"])
    boss_deaths = rooms.pop("Boss", 0)
    return dict(campaigns=stats["valid"], act2=second["entered"], pre_boss_deaths=rooms,
                abandoned_act2=second.get("abandoned", 0), boss_visits=second["reached_boss"],
                boss_deaths=boss_deaths, act3=stats["acts"][2]["entered"], wins=stats["victories"])


def _change(pairs):
    """Average within-schedule count differences on the same matched maps."""
    rooms = sorted({room for pair in pairs for row in pair for room in row["pre_boss_deaths"]})
    delta = {k: mean(new[k] - old[k] for old, new in pairs)
             for k in pairs[0][0] if k not in ("campaigns", "pre_boss_deaths")}
    delta["pre_boss_deaths"] = {
        room: mean(new["pre_boss_deaths"].get(room, 0) - old["pre_boss_deaths"].get(room, 0)
                   for old, new in pairs) for room in rooms}
    return delta


def compare(rows, runs):
    common = set.intersection(*(set(data) for data in rows.values()))
    _require(all(any(a == area for a, _ in common) for area in act_worker.MIXED_AREAS),
             "No matched campaigns in one or both areas")
    groups = {area: [key for key in common if area == "all" or key[0] == area] for area in AREAS}
    arms = {name: {area: summarize(data[k] for k in keys) for area, keys in groups.items()}
            for name, data in rows.items()}
    changes = {mode: {area: _change([(arms[f"{run}-intact"][area], arms[f"{run}-{mode}"][area])
                                     for run in runs]) for area in AREAS} for mode in MODES[1:]}
    return dict(matched=len(common), unique_seeds=len({s for _, s in common}),
                valid_before_matching={name: len(data) for name, data in rows.items()},
                arms=arms, mean_change_vs_intact=changes,
                note="Changes are mean count differences per schedule. Areas and schedules reuse seeds.")


def analyze(folder):
    runs = sorted({int(p.name.split("-")[0]) for p in folder.glob("[0-9]*-*") if p.is_dir()})
    _require(runs and all((folder / f"{run}-{mode}").is_dir() for run in runs for mode in MODES),
             "Incomplete reset experiment")
    fingerprints = {}
    settings = None
    for run in runs:
        first = None
        for mode in MODES:
            name = f"{run}-{mode}"
            header, evidence, source, final = read_arm(folder / name, run, mode)
            if settings is None:
                settings = header["updates"], header["backend"]
                seeds = panel(source.actor)
                fingerprints["source"] = sha256(act_policy.pack(source.actor)).hexdigest()
                expected = {key: sha256(ppo.pack(state)).hexdigest() for key, state in variants(source).items()}
                check_draws(runs, settings[0])
            _require(settings == (header["updates"], header["backend"]), "Mismatched reset settings")
            _require(first is None or first == evidence, "Different initial training cases or branches")
            first = evidence
            _require(expected[mode] == header["source"], "Unexpected reset initialization")
            fingerprints[name] = sha256(act_policy.pack(final)).hexdigest()
    # Historical reports remain readable, but never compare different host generations.
    hosts = {area: json.loads((folder / f"{area}-source.json").read_text(), object_pairs_hook=unique_fields)["host"]
             for area in act_worker.MIXED_AREAS}
    rows = {name: read_cases(folder, name, digest, seeds, hosts=hosts) for name, digest in fingerprints.items()}
    return dict(runs=runs, updates=settings[0], backend=settings[1], hosts=hosts, **compare(rows, runs))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(analyze(args.folder), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
