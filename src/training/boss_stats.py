"""Descriptive boss-room evidence. Never used as policy input or fitness."""

from collections import Counter, defaultdict
import re

from .act_one import _require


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


def snapshot(frames):
    """Called after boss_result verifies the contiguous map-to-result segment."""
    entry = frames[0]["observation"]["visible"]
    energy = turns = 0
    for i in range(2, len(frames)):
        if frames[i]["transition"]["kind"] == "end_turn":
            energy += frames[i - 1]["observation"]["combat"]["energy"]
            turns += 1
    return dict(hp=entry["current_hp"], cards=[c["model_id"] for c in entry["deck"]],
                energy=energy, turns=turns, damage_bp=_damage(frames))


def validate(rows, acts):
    # A campaign can only continue to the next act via a cleared boss.
    _require(isinstance(rows, list) and 1 <= len(rows) <= 3, "Invalid boss coverage")
    if acts is not None:
        _require(len(rows) <= len(acts) and all(
            (act["route"][-1]["point_type"] == "Boss") == (i < len(rows)) for i, act in enumerate(acts)),
                 "Boss observations disagree with route")
    for row in rows:
        _require(isinstance(row, dict) and row.keys() == {"hp", "cards", "energy", "turns", "damage_bp"}
                 and all(type(row[k]) is int and row[k] >= 0 for k in ("hp", "energy", "turns"))
                 and row["hp"] > 0 and (row["turns"] > 0 or row["energy"] == 0)
                 and (row["damage_bp"] is None or type(row["damage_bp"]) is int and 0 <= row["damage_bp"] <= 10000)
                 and isinstance(row["cards"], list) and row["cards"]
                 and all(isinstance(c, str) and re.fullmatch(r"[A-Za-z0-9_.-]{1,128}", c) for c in row["cards"]),
                 "Invalid boss observation")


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
        result.append(dict(
            act=act, boss=boss, attempts=len(visits), wins=sum(won for won, _, _ in visits),
            relics=round(sum(n for _, n, _ in visits) / len(visits), 2),
            hp=round(sum(r["hp"] for r in rows) / len(rows), 2) if rows else None,
            damage=round(sum(damage) / (100 * len(damage)), 2) if damage else None,
            damage_samples=len(damage),
            energy=round(sum(r["energy"] for r in rows) / turns, 2) if turns else None,
            deck=round(cards.total() / len(rows), 2) if rows else None,
            cards=[dict(model_id=name, count=cards[name])
                   for name in sorted(cards, key=lambda name: (-cards[name], name))] if rows else None))
    return result
