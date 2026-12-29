"""Describe boss entry decks in a frozen V10 panel and an optional training window."""

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean

from src import act_worker as worker, ppo_checkpoint as store
from src.training import act_policy
from src.training.act_one import _require
from src.training.storage import unique_fields
from tests import check_v10
from tests.check_linked import STARTER_CARDS
from tests.check_linked_build import RETURNING_HOSTS


@dataclass(slots=True)
class _Visit:
    area: str
    won: bool
    hp: int
    relics: int
    cards: Counter
    increases: Counter


def _profile(visits):
    def average(values):
        return round(mean(values), 2) if visits else None

    return dict(visits=len(visits), hp=average(v.hp for v in visits), relics=average(v.relics for v in visits),
                deck=average(v.cards.total() for v in visits), unique=average(len(v.cards) for v in visits),
                starter_ids=average(sum(v.cards[c] for c in STARTER_CARDS) for v in visits))


def _counts(visits):
    return dict(visits=len(visits), wins=sum(v.won for v in visits))


def _overlap(bands, name):
    """Within each area and 20-HP band, weight the gap by n_with * n_without / n."""
    present = absent = 0
    total = weight = 0.0
    for visits in bands.values():
        yes = [v.won for v in visits if name in v.cards]
        no = [v.won for v in visits if name not in v.cards]
        if yes and no:
            w = len(yes) * len(no) / len(visits)
            total += w * (mean(yes) - mean(no))
            weight += w
            present += len(yes)
            absent += len(no)
    return dict(with_card=present, without_card=absent, gap_pp=round(100 * total / weight, 2) if weight else None)


def _boss(visits):
    bands, areas, cards = defaultdict(list), defaultdict(list), defaultdict(list)
    for visit in visits:
        areas[visit.area].append(visit)
        bands[visit.area, (visit.hp - 1) // 20].append(visit)
        for name in visit.cards:
            cards[name].append(visit)
    totals = _counts(visits)
    rows = {}
    for name, held in sorted(cards.items()):
        yes = _counts(held)
        rows[name] = dict(with_card=yes, without_card={k: totals[k] - yes[k] for k in totals},
                          copies=sum(v.cards[name] for v in held), increases=sum(v.increases[name] for v in held),
                          overlap=_overlap(bands, name))
    return dict(measured=len(visits), areas={a: _counts(group) for a, group in areas.items()},
                won=_profile([v for v in visits if v.won]), lost=_profile([v for v in visits if not v.won]),
                cards=rows)


def summary(cases):
    """Use actual visits only. Retain missing deck coverage separately from losses."""
    valid = abandoned = 0
    attempts, wins, invalid = Counter(), Counter(), Counter()
    groups = defaultdict(list)
    for area, case in cases:
        if case["outcome"] == "invalid":
            invalid[case["reason"]] += 1
            continue
        valid += 1
        abandoned += case["outcome"] == "abandoned"
        metrics = case.get("metrics", {})
        entries = metrics.get("bosses", [])
        previous = Counter(STARTER_CARDS)
        for i, stage in enumerate(case["acts"]):
            if stage["route"][-1]["point_type"] != "Boss":
                continue
            key = i + 1, stage["boss"]
            attempts[key] += 1
            wins[key] += stage["cleared"]
            if i < len(entries):
                deck = Counter(entries[i]["cards"])
                groups[key].append(_Visit(area, stage["cleared"], entries[i]["hp"], metrics["floors"][i][-1],
                                          deck, deck - previous))
                previous = deck
    bosses = [dict(act=k[0], boss=k[1], visits=attempts[k], wins=wins[k], **_boss(groups[k]))
              for k in sorted(attempts)]
    return dict(valid=valid, abandoned=abandoned, invalid=invalid, bosses=bosses)


def _cases(panels, mode, fingerprint, seeds):
    for area, panel in panels.items():
        _require(panel["area"] == area and panel["mode"] == mode and panel["actor"] == fingerprint,
                 "Wrong development panel lineage")
        cases = panel["cases"]
        _require(len(cases) == len(seeds) and {c["seed"] for c in cases} == set(seeds), "Wrong development maps")
        for case in cases:
            _require(type(case["draw"]) is int and case["draw"] == worker.PPO_GROUP_DRAW, "Wrong evaluation draw")
            if case["outcome"] == "invalid":
                _require(case.keys() == {"seed", "draw", "outcome", "reason"}
                         and case["reason"] in worker.EvaluationFailure.REASONS + ("worker_exchange",),
                         "Invalid evaluation failure")
            else:
                worker.validate_case(case, ppo_eval=True, independent=True, action=True)
            yield area, case


def frozen(folder, mode, fingerprint, seeds, hosts):
    """Verify both full development panels, allowing an older checkpoint's own host pair."""
    panels = {area: json.loads((folder / f"{area}-{mode}.json").read_text(), object_pairs_hook=unique_fields)
              for area in worker.MIXED_AREAS}
    actual = {area: panel["host"] for area, panel in panels.items()}
    _require(actual in (hosts, RETURNING_HOSTS), "Wrong development panel hosts")
    return dict(mode=mode, hosts=actual, **summary(_cases(panels, mode, fingerprint, seeds)))


def _training(db, run, first):
    # The read-only checkpoint snapshot already verified these batches, including reserve slots.
    for raw, in db.execute("SELECT record FROM batches WHERE run=? AND n>=? ORDER BY n", (run, first)):
        for i, case in enumerate(json.loads(raw)["cases"]):
            yield worker.MIXED_AREAS[i % len(worker.MIXED_AREAS)], case


def analyze(folder, history, *, mode=None, window=0):
    with store.Checkpoints(history)._snapshot() as (db, (run, state, records, _)):
        last = len(records)
        _require(records[-1].get("mixed") and 0 <= window <= last, "Expected a complete mixed PPO window")
        fingerprint = sha256(act_policy.pack(state.actor)).hexdigest()
        spec, = db.execute("SELECT spec FROM learners WHERE run=?", (run,)).fetchone()
        hosts = json.loads(spec)["area_hosts"]
        result = dict(run=run, update=last, actor=fingerprint)
        if window:
            first = last - window + 1
            result["training"] = dict(first=first, last=last, **summary(_training(db, run, first)))
    seeds = check_v10.panel(state.actor)
    result["frozen"] = frozen(folder, mode or str(last), fingerprint, seeds, hosts)
    result["notes"] = [
        "Training pools changing pre-update collectors. The frozen policy reuses seed names across areas.",
        "Only measured boss entries contribute to deck and area splits. A win means clearing that boss.",
        "Increases count additional copies since the last boss entry or starter deck. Pick sources and upgrades "
        "are unknown. Starter IDs can include later copies.",
        "Overlap compares win rates with and without a card inside the same starting area and 20 HP band "
        "(1–20, 21–40, etc.). Each difference is weighted by the two group sizes multiplied and divided by "
        "their sum. Missing comparisons are null.",
        "These are descriptive associations. Small groups, repeated maps, routes, relics, other cards and "
        "survival to each boss limit interpretation.",
    ]
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, required=True, help="Saved V10 development panel files")
    parser.add_argument("--history", type=Path, required=True, help="Read-only checkpoint for the frozen actor")
    parser.add_argument("--mode", help="Panel filename suffix, defaults to the checkpoint update number")
    parser.add_argument("--window", type=int, default=0, help="Also summarize this many final training updates")
    args = parser.parse_args()
    print(json.dumps(analyze(**vars(args)), indent=2, allow_nan=False))
