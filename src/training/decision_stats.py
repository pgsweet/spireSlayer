"""Descriptive counts on decoded PPO decisions. Never used for scoring or action selection."""

from itertools import combinations

from src.knowledge.cards import lookup
from .act_one import _require
from .act_policy import MAX_MENU


_FIELDS = ("strike_lethal", "lethal_defend", "lethal_strike", "no_attack", "no_attack_defend",
           "full_hp_rest_site", "full_hp_rest", "full_hp_upgrade", "gold_take", "gold_skip",
           "cheese_search", "cheese_gorge")
_CHEESE = {"ROOM_FULL_OF_CHEESE.pages.INITIAL.options.SEARCH": "cheese_search",
           "ROOM_FULL_OF_CHEESE.pages.INITIAL.options.GORGE": "cheese_gorge"}
_DAMAGE = tuple(lookup(name).effects[0].amount for name in ("Strike", "Strike+"))


def _quiet(enemy):
    intents = enemy["next_move"]["intents"]
    return bool(intents) and all(intent["intent_type"] in ("Buff", "Debuff", "Defend", "StatusCard")
                                 and not intent.get("damage") for intent in intents)


def _combat(stats, combat, actions, selected):
    # Compare choices only where the basic Defend was legal. Resolve cards by
    # both IDs and targets in the verified menu, independent of slot order.
    hand, = [p["cards"] for p in combat["piles"] if p["name"] == "Hand"]
    playable = {(a["parameters"]["card_id"], a["parameters"]["instance_id"]): a
                for a in actions if a["kind"] == "play_card"}
    defend = []
    strikes = []
    for card in hand:
        action = playable.get((card["net_id"], card["instance_id"]))
        if action is None:
            continue
        if card["model_id"] == "DEFEND_IRONCLAD":
            defend.append(action["action_id"])
        elif card["model_id"] == "STRIKE_IRONCLAD":
            strikes.append((card, action))
    if not defend:
        return
    enemies = [c for c in combat["creatures"] if c["side"] == "Enemy" and c["alive"]]
    if enemies and all(map(_quiet, enemies)):
        stats["no_attack"] += 1
        stats["no_attack_defend"] += selected in defend
    # A printed-damage estimate only. Exclude powers, multi-enemy fights,
    # variable costs and unknown upgrades. Relic and on-play effects can
    # still change actual damage, energy or the second card's legality.
    if not strikes or len(enemies) != 1 or any(c["powers"] for c in combat["creatures"] if c["alive"]):
        return
    enemy = enemies[0]
    need = enemy["hp"] + enemy["block"]
    energy = combat["energy"]
    options = [(a["action_id"], card["energy_cost"], _DAMAGE[card["upgrades"]])
               for card, a in strikes if a["parameters"]["target_id"] == enemy["combat_id"]
               and card["upgrades"] in (0, 1) and not card["costs_x"] and 0 <= card["energy_cost"] <= energy]
    finishing = {key for key, _, damage in options if damage >= need}
    for (a, cost, damage), (b, other_cost, other_damage) in combinations(options, 2):
        if cost + other_cost <= energy and damage + other_damage >= need:
            finishing.update((a, b))
    if finishing:
        stats["strike_lethal"] += 1
        stats["lethal_defend"] += selected in defend
        stats["lethal_strike"] += selected in finishing


def _gold(stats, actions, chosen):
    # A card pick can reopen the same menu. Count only the group resolved
    # now, or all remaining groups on leaving. Linked alternatives share IDs.
    groups = {a["parameters"]["reward_index"] for a in actions if a["parameters"].get("reward_kind") == "gold"}
    item = chosen["parameters"]
    if chosen["kind"] in ("leave_room_rewards", "skip_custom_rewards"):
        stats["gold_skip"] += len(groups)
    elif item["reward_index"] in groups:
        stats["gold_take" if item["reward_kind"] == "gold" else "gold_skip"] += 1


def count(path):
    """Count nonforced decisions from the already validated rollout."""
    stats = dict.fromkeys(_FIELDS, 0)
    for frame, selected, _ in path:
        obs = frame["observation"]
        prompt = obs["decision"]["kind"]
        actions = frame["legal_actions"]
        if prompt == "combat_action":
            _combat(stats, obs["combat"], actions, selected)
        elif prompt in ("room_reward_choice", "custom_reward_choice"):
            _gold(stats, actions, next(a for a in actions if a["action_id"] == selected))
        elif prompt == "rest_choice" and obs["visible"]["current_hp"] == obs["visible"]["max_hp"]:
            choices = {a["parameters"]["option_id"]: a["action_id"] for a in actions if a["kind"] == "choose_rest"}
            if {"HEAL", "SMITH"} <= choices.keys():
                stats["full_hp_rest_site"] += 1
                stats["full_hp_rest"] += choices["HEAL"] == selected
                stats["full_hp_upgrade"] += choices["SMITH"] == selected
        elif prompt == "event_choice" and obs["event"]["model_id"] == "ROOM_FULL_OF_CHEESE":
            choices = {a["parameters"]["text_key"]: a["action_id"] for a in actions if a["kind"] == "choose_event"}
            if _CHEESE.keys() <= choices.keys():
                for key, counter in _CHEESE.items():
                    stats[counter] += choices[key] == selected
    validate(stats, len(path))
    return stats


def combine(rows):
    result = dict.fromkeys(_FIELDS, 0)
    for row in rows:
        _counts(row)
        for field in _FIELDS:
            result[field] += row[field]
    return result


def _counts(stats):
    _require(isinstance(stats, dict) and stats.keys() == set(_FIELDS)
             and all(type(v) is int and v >= 0 for v in stats.values()), "Invalid decision counters")


def validate(stats, decisions):
    _counts(stats)
    _require(type(decisions) is int and decisions >= 0, "Invalid decision count")
    # A single leave can decline multiple groups. Combat categories overlap.
    minimum_skips = (stats["gold_skip"] + MAX_MENU - 2) // (MAX_MENU - 1)
    defenses = max(stats["lethal_defend"], stats["no_attack_defend"])
    others = max(stats["strike_lethal"] - stats["lethal_defend"], stats["no_attack"] - stats["no_attack_defend"])
    needed = (defenses + others + stats["gold_take"] + minimum_skips + stats["full_hp_rest_site"]
              + stats["cheese_search"] + stats["cheese_gorge"])
    _require(stats["lethal_defend"] + stats["lethal_strike"] <= stats["strike_lethal"]
             and stats["no_attack_defend"] <= stats["no_attack"]
             and stats["full_hp_rest"] + stats["full_hp_upgrade"] <= stats["full_hp_rest_site"]
             and needed <= decisions, "Inconsistent decision counters")
