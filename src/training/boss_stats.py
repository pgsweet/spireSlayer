"""Descriptive boss-room evidence. Never used as policy input or fitness."""

from collections import Counter, defaultdict
import re

from .act_one import _require

_TEST_SUBJECT = "TEST_SUBJECT_BOSS"


def _damage(frames):
    """Basis points of the sole starting enemy's HP removed, excluding summons."""
    enemies = [c for c in frames[1]["observation"]["combat"]["creatures"] if c["side"] == "Enemy"]
    if len(enemies) != 1 or enemies[0]["hp"] <= 0:
        return None
    target = enemies[0]["combat_id"]
    initial = enemies[0]["hp"]
    end = frames[-1]
    # _credit has linked every outcome to its combat ID before we run.
    outcome = next(e["outcome"] for e in end["enemy_outcomes"] if e["combat_id"] == target)
    if outcome == "defeated":
        return 10000
    if outcome == "alive":
        remaining = next(c["hp"] for c in end["observation"]["combat"]["creatures"]
                         if c["combat_id"] == target)
        return round(10000 * max(0, initial - remaining) / initial)
    return None


def _subject_phases(frames):
    """Observe the two native down/revive pairs, never infer them from HP loss or a win."""
    outcomes = frames[-1]["enemy_outcomes"]
    if len(outcomes) != 1 or outcomes[0]["model_id"] != "TEST_SUBJECT" or outcomes[0]["outcome"] == "escaped":
        return None
    target = outcomes[0]["combat_id"]
    downed = revived = 0
    for frame in frames[1:]:
        obs = frame["observation"]
        if frame is frames[-1] and outcomes[0]["outcome"] == "defeated":
            # The ledger can confirm the final kill even when the enemy has disappeared.
            if revived != 2 and (not obs["terminal"] or downed == revived):
                return None
            break
        if obs.get("outstanding_choice") or obs.get("outstanding_rewards"):
            continue  # Only use decisions verified by act_one._combat.
        combat = obs["combat"]
        enemies = [c for c in combat["creatures"] if c["side"] == "Enemy"]
        if len(enemies) != 1 or enemies[0]["model_id"] != "TEST_SUBJECT" or enemies[0]["combat_id"] != target:
            return None
        enemy = enemies[0]
        if combat.get("reviving") is True and not enemy["alive"] and enemy["hp"] == 0 and revived < 2:
            downed = revived + 1  # Multiple decisions while down are one transition.
        elif enemy["alive"] and enemy["hp"] > 0 and "reviving" not in combat:
            revived = downed
        else:
            return None
        # Pinned A0 single-player TestSubject.Revive sets MaxHp to 200 then 300.
        # A skipped state or unexpected modifier leaves this visit unmeasured.
        if enemy.get("max_hp") != (100, 200, 300)[revived]:
            return None
    return dict(downed=downed, revived=revived)


def snapshot(frames):
    """Called after boss_result verifies the contiguous map-to-result segment."""
    entry = frames[0]["observation"]["visible"]
    energy = turns = 0
    for i in range(2, len(frames)):
        if frames[i]["transition"]["kind"] == "end_turn":
            energy += frames[i - 1]["observation"]["combat"]["energy"]
            turns += 1
    row = dict(hp=entry["current_hp"], cards=[c["model_id"] for c in entry["deck"]],
               energy=energy, turns=turns, damage_bp=_damage(frames))
    if entry.get("boss") == _TEST_SUBJECT and frames[0]["observation"]["run"]["act_index"] == 2:
        phases = _subject_phases(frames)
        if phases is not None:
            row["phases"] = phases
    return row


def validate(rows, acts):
    # A campaign can only continue to the next act via a cleared boss.
    _require(isinstance(rows, list) and 1 <= len(rows) <= 3, "Invalid boss coverage")
    if acts is not None:
        _require(len(rows) <= len(acts) and all(
            (act["route"][-1]["point_type"] == "Boss") == (i < len(rows)) for i, act in enumerate(acts)),
                 "Boss observations disagree with route")
    fields = {"hp", "cards", "energy", "turns", "damage_bp"}
    for i, row in enumerate(rows):
        _require(isinstance(row, dict) and fields <= row.keys() <= fields | {"phases"}
                 and all(type(row[k]) is int and row[k] >= 0 for k in ("hp", "energy", "turns"))
                 and row["hp"] > 0 and (row["turns"] > 0 or row["energy"] == 0)
                 and (row["damage_bp"] is None or type(row["damage_bp"]) is int and 0 <= row["damage_bp"] <= 10000)
                 and isinstance(row["cards"], list) and row["cards"]
                 and all(isinstance(c, str) and re.fullmatch(r"[A-Za-z0-9_.-]{1,128}", c) for c in row["cards"]),
                 "Invalid boss observation")
        if "phases" in row:
            phases = row["phases"]
            _require(i == 2 and isinstance(phases, dict) and phases.keys() == {"downed", "revived"}
                     and all(type(v) is int for v in phases.values())
                     and 0 <= phases["revived"] <= phases["downed"] <= min(2, phases["revived"] + 1)
                     and (acts is None or (acts[i].get("boss") == _TEST_SUBJECT
                          and (not acts[i]["cleared"] or phases["revived"] == 2))),
                     "Invalid Test Subject phase evidence")


def add_phases(counts, row, won):
    """Accumulate only visits with a complete chain of evidence, including known zeroes."""
    if "phases" in row:
        phases = row["phases"]
        counts["phase_samples"] += 1
        counts["phase_wins"] += won
        for field in ("downed", "revived"):
            counts[field + "_once"] += phases[field] >= 1
            counts[field + "_twice"] += phases[field] == 2


def phase_report(counts):
    n = counts["phase_samples"]
    if not n:
        return {}
    second, third, wins = counts["revived_once"], counts["revived_twice"], counts["phase_wins"]
    return dict(phases=dict(samples=n, downed_once=counts["downed_once"], revived_once=second,
                            downed_twice=counts["downed_twice"], revived_twice=third, wins=wins,
                            deaths=[n - second, second - third, third - wins]))


def summarize(cases):
    """Pool only measured observations, including legacy attempts and entry relic counts."""
    groups = defaultdict(list)
    for case in cases:
        data = case.get("metrics")
        if data is None:
            continue
        for i, stage in enumerate(case["acts"]):
            if stage["route"][-1]["point_type"] == "Boss" and "boss" in stage:
                observed = data["bosses"][i] if "bosses" in data else None
                groups[i + 1, stage["boss"]].append((stage["cleared"], data["floors"][i][-1], observed))
    result = []
    for (act, boss), visits in sorted(groups.items()):
        rows = [r for _, _, r in visits if r is not None]
        damage = [r["damage_bp"] for r in rows if r["damage_bp"] is not None]
        turns = sum(r["turns"] for r in rows)
        cards = Counter(c for r in rows for c in r["cards"])
        counts = Counter()
        for won, _, row in visits:
            if row is not None:
                add_phases(counts, row, won)
        result.append(dict(
            act=act, boss=boss, attempts=len(visits), wins=sum(won for won, _, _ in visits),
            **phase_report(counts),
            relics=round(sum(n for _, n, _ in visits) / len(visits), 2),
            hp=round(sum(r["hp"] for r in rows) / len(rows), 2) if rows else None,
            damage=round(sum(damage) / (100 * len(damage)), 2) if damage else None,
            damage_samples=len(damage),
            energy=round(sum(r["energy"] for r in rows) / turns, 2) if turns else None,
            deck=round(cards.total() / len(rows), 2) if rows else None,
            cards=[dict(model_id=name, count=cards[name])
                   for name in sorted(cards, key=lambda name: (-cards[name], name))] if rows else None))
    return result
