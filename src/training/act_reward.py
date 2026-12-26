"""Act 1 outcome rewards in integer tenths. Never used as policy input."""

from .act_one import _require
from .two_fights import _number


def damage_bonus(frames: list[dict], start: int) -> int:
    """Score only the last lost fight, after _combat and _credit verified its feed.

    Compare survivors with their first observed HP, not max HP or accumulated
    hits. Kills already earn points. Escapes and unseen HP earn nothing.
    """
    end = frames[-1]
    survivors = {e["combat_id"] for e in end["enemy_outcomes"] if e["outcome"] == "alive"}
    remaining = {c["combat_id"]: c["hp"] for c in end["observation"]["combat"]["creatures"]
                 if c["side"] == "Enemy" and c["combat_id"] in survivors}
    removed = total = 0
    # Usually all survivors appear on entry. Only search further for summons.
    for i in range(start, len(frames) - 1):
        if not remaining:
            break
        for c in frames[i]["observation"]["combat"]["creatures"]:
            if c["side"] == "Enemy" and c["combat_id"] in remaining:
                hp = _number(c["hp"])
                total += hp
                removed += max(0, hp - remaining.pop(c["combat_id"]))
    return (100 * removed + total // 2) // total if total else 0


def progress_fitness(completed: int, kills: int, elites: int, boss: bool, cleared: bool, damage: int = 0) -> int:
    """Cumulative verified outcome in tenths, shared by campaign results and PPO."""
    return 100 * completed + 30 * kills + 150 * elites + 300 * boss + 2000 * cleared + damage


def fitness(case: dict) -> int:
    """Recalculate tenths from a terminal summary, independent of stored fitness."""
    route = case["route"]
    clear = case["outcome"] == "boss_clear"
    boss = route[-1]["point_type"] == "Boss"
    completed = len(route) if clear else len(route) - 1
    return progress_fitness(completed, case["points"], case["elites"], boss, clear, case["damage_bonus"])


def validate_reward(case: dict) -> None:
    """Check reward evidence against the worker-validated route and outcome."""
    elites = _number(case.get("elites"))
    damage = _number(case.get("damage_bonus"))
    route = case["route"]
    last = route[-1]["point_type"]
    clear = case["outcome"] == "boss_clear"
    final_combat = last in ("Monster", "Elite", "Boss") or damage > 0
    _require(elites <= sum(node["point_type"] == "Elite" for node in route[:-1])
             and elites + clear <= case["points"]
             and elites + final_combat <= case["fights"],
             "Invalid Act elite wins")
    _require(damage <= 100 and (not damage or (not clear and last in ("Monster", "Elite", "Boss", "Unknown"))),
             "Invalid Act damage bonus")
    _require(_number(case.get("fitness")) == fitness(case), "Invalid Act fitness")
