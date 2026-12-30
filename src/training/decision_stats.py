"""Descriptive counts on decoded PPO decisions. Never used for scoring or action selection."""

from itertools import combinations

from src.knowledge.cards import lookup
from .act_one import _require
from .act_policy import MAX_MENU


_FIELDS = ("strike_lethal", "lethal_defend", "lethal_strike", "no_attack", "no_attack_defend",
           "full_hp_rest_site", "full_hp_rest", "full_hp_upgrade", "gold_take", "gold_skip",
           "cheese_search", "cheese_gorge")
_GROUPS = ("strict", "surplus", "quiet")
_DETAILED = _FIELDS + tuple(group + suffix for group in _GROUPS
                            for suffix in ("", "_defend", "_defend_win", "_other_win"))
_TYPES = {"Attack": "attack", "Skill": "skill", "Power": "power"}
_ALTERNATIVES = (*_TYPES.values(), "unknown")
_CONDITIONS = ("only", *_ALTERNATIVES, "finish", "synergy")
_ORDER = ("quiet_alone", "quiet_first", "quiet_middle", "quiet_last")
_CONTEXT = _DETAILED + _ORDER + ("quiet_only_after",) + tuple(
    "quiet_" + key + suffix for key in _CONDITIONS for suffix in ("", "_defend"))
_FORMATS = tuple(map(frozenset, (_FIELDS, _DETAILED, _CONTEXT)))
_CHEESE = {"ROOM_FULL_OF_CHEESE.pages.INITIAL.options.SEARCH": "cheese_search",
           "ROOM_FULL_OF_CHEESE.pages.INITIAL.options.GORGE": "cheese_gorge"}
_DAMAGE = tuple(lookup(name).effects[0].amount for name in ("Strike", "Strike+"))


def _quiet(enemy):
    intents = enemy["next_move"]["intents"]
    return bool(intents) and all(intent["intent_type"] in ("Buff", "Debuff", "Defend", "StatusCard")
                                 and not intent.get("damage") for intent in intents)


def _observe(stats, group, defended, won):
    stats[group] += 1
    stats[group + "_defend"] += defended
    if won:
        stats[group + ("_defend_win" if defended else "_other_win")] += 1


def _condition(stats, key, defended):
    stats["quiet_" + key] += 1
    stats["quiet_" + key + "_defend"] += defended


def _options(stats, combat, hand, playable, defended, plays):
    # Count a card type once per decision, even with several copies or targets.
    # A missing type is still a playable alternative. Never infer it from targeting.
    kinds = set()
    for card in hand:
        if card["model_id"] == "DEFEND_IRONCLAD" or (card["net_id"], card["instance_id"]) not in playable:
            continue
        kind = "attack" if card["model_id"] == "STRIKE_IRONCLAD" else _TYPES.get(card.get("card_type"), "unknown")
        kinds.add(kind)
    if not kinds:
        _condition(stats, "only", defended)
        stats["quiet_only_after"] += defended and len(plays) > 1
    for kind in kinds:
        _condition(stats, kind, defended)
    if any(power["model_id"] in ("BARRICADE_POWER", "JUGGERNAUT_POWER") and power["amount"] > 0
           for player in combat["creatures"] if player["side"] == "Player" and player["alive"]
           for power in player["powers"]):
        _condition(stats, "synergy", defended)


def _finish_turn(stats, plays):
    # One flag per observed card play. Ignore potions, nested choices and End Turn.
    for i, defended in enumerate(plays):
        if defended:
            key = ("quiet_alone" if len(plays) == 1 else "quiet_first" if i == 0
                   else "quiet_last" if i == len(plays) - 1 else "quiet_middle")
            stats[key] += 1
    plays.clear()


def _combat(stats, combat, actions, selected, won, plays):
    # Compare choices only where the basic Defend was legal. Resolve cards by
    # both IDs and targets in the verified menu, independent of slot order.
    hand, = [p["cards"] for p in combat["piles"] if p["name"] == "Hand"]
    playable = {(a["parameters"]["card_id"], a["parameters"]["instance_id"]): a
                for a in actions if a["kind"] == "play_card"}
    defend = []
    strikes = []
    strict = won is not None and combat["energy"] == 1
    for card in hand:
        action = playable.get((card["net_id"], card["instance_id"]))
        if action is None:
            continue
        if strict and (card["energy_cost"] != 1 or card["costs_x"]):
            strict = False
        if card["model_id"] == "DEFEND_IRONCLAD":
            defend.append(action["action_id"])
        elif card["model_id"] == "STRIKE_IRONCLAD":
            strikes.append((card, action))
    if not defend:
        return
    defended = selected in defend
    enemies = [c for c in combat["creatures"] if c["side"] == "Enemy" and c["alive"]]
    quiet = enemies and all(map(_quiet, enemies))
    if quiet:
        stats["no_attack"] += 1
        stats["no_attack_defend"] += defended
        if won is not None:
            _observe(stats, "quiet", defended, won)
            if defended:
                plays[-1] = True
            _options(stats, combat, hand, playable, defended, plays)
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
        if quiet and won is not None:
            _condition(stats, "finish", defended)
        stats["strike_lethal"] += 1
        stats["lethal_defend"] += defended
        stats["lethal_strike"] += selected in finishing
        if won is not None:
            # A usable potion can change what is possible after spending the last energy.
            strict = strict and not any(a["kind"] == "use_potion" for a in actions)
            _observe(stats, "strict" if strict else "surplus", defended, won)


def _gold(stats, actions, chosen):
    # A card pick can reopen the same menu. Count only the group resolved
    # now, or all remaining groups on leaving. Linked alternatives share IDs.
    groups = {a["parameters"]["reward_index"] for a in actions if a["parameters"].get("reward_kind") == "gold"}
    item = chosen["parameters"]
    if chosen["kind"] in ("leave_room_rewards", "skip_custom_rewards"):
        stats["gold_skip"] += len(groups)
    elif item["reward_index"] in groups:
        stats["gold_take" if item["reward_kind"] == "gold" else "gold_skip"] += 1


def count(path, outcomes=None):
    """Count nonforced decisions, including multiple decisions within a turn.

    With raw V8+ labels, split estimated Strike finishes into one-energy
    choices with no free plays, X cards or usable potions and all others.
    Quiet decisions can overlap either group. A win means the verified fight
    ended before another player turn, including during the enemy response.
    """
    if outcomes is not None:
        _require(len(path) == len(outcomes), "Misaligned decision outcomes")
    stats = dict.fromkeys(_FIELDS if outcomes is None else _CONTEXT, 0)
    turn = None
    plays = []
    for index, (frame, selected, _) in enumerate(path):
        obs = frame["observation"]
        prompt = obs["decision"]["kind"]
        actions = frame["legal_actions"]
        if plays and "combat" not in obs:
            _finish_turn(stats, plays)
        if prompt == "combat_action":
            won = None
            if outcomes is not None:
                labels = outcomes[index]
                _require(isinstance(labels, (tuple, list)) and len(labels) == 13
                         and type(labels[0]) is int and labels[0] in (0, 1)
                         and type(labels[9]) in (int, float) and 0 <= labels[9] < 1,
                         "Missing combat result or turn duration")
                won = labels[0] == 1 and labels[9] == 0
                # Validated campaign fights occupy distinct act/floor pairs.
                current = (obs["run"]["act_index"], obs["visible"]["floor"], obs["combat"]["turn"])
                kind = next(a["kind"] for a in actions if a["action_id"] == selected)
                if plays and (turn != current or kind == "end_turn"):
                    _finish_turn(stats, plays)
                turn = current
                if kind == "play_card":
                    plays.append(False)
            _combat(stats, obs["combat"], actions, selected, won, plays)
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
    _finish_turn(stats, plays)
    validate(stats, len(path))
    return stats


def combine(rows):
    result = None
    for row in rows:
        _counts(row)
        if result is None:
            result = dict.fromkeys(row, 0)
        _require(result.keys() == row.keys(), "Mixed decision counter formats")
        for field in result:
            result[field] += row[field]
    return result if result is not None else dict.fromkeys(_FIELDS, 0)


def _counts(stats):
    _require(isinstance(stats, dict) and stats.keys() in _FORMATS
             and all(type(v) is int and v >= 0 for v in stats.values()), "Invalid decision counters")
    if "strict" in stats:
        _require(stats["strict"] + stats["surplus"] == stats["strike_lethal"]
                 and stats["strict_defend"] + stats["surplus_defend"] == stats["lethal_defend"]
                 and stats["quiet"] == stats["no_attack"] and stats["quiet_defend"] == stats["no_attack_defend"],
                 "Inconsistent turn evidence")
        for group in _GROUPS:
            defended = stats[group + "_defend"]
            _require(stats[group + "_defend_win"] <= defended
                     and stats[group + "_other_win"] <= stats[group] - defended, "Invalid turn wins")
    if "quiet_only" in stats:
        _check_context(stats)


def _check_context(stats):
    # Test both the Defend and non-Defend sides of each overlapping group.
    def count(key, chosen):
        n = stats[key + "_defend"]
        return n if chosen else stats[key] - n

    for chosen in (True, False):
        total = count("quiet", chosen)
        only = count("quiet_only", chosen)
        other = [count("quiet_" + k, chosen) for k in _ALTERNATIVES]
        _require(0 <= only <= total and 0 <= min(other) and max(other) <= total - only <= sum(other)
                 and 0 <= count("quiet_synergy", chosen) <= total
                 and 0 <= count("quiet_finish", chosen) <= count("quiet_attack", chosen),
                 "Inconsistent quiet card options")
    _require(stats["quiet_finish_defend"] <= stats["lethal_defend"]
             and count("quiet_finish", False) <= stats["strike_lethal"] - stats["lethal_defend"]
             and sum(stats[k] for k in _ORDER) == stats["quiet_defend"]
             and stats["quiet_only_after"] <= min(stats["quiet_only_defend"],
                                                  stats["quiet_middle"] + stats["quiet_last"])
             and stats["quiet_only_defend"] - stats["quiet_only_after"] <= stats["quiet_alone"] + stats["quiet_first"],
             "Inconsistent quiet Defend evidence")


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
