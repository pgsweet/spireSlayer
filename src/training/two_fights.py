"""Offline two-room diagnostic. No host, policy calls or completed Act 1 trials."""

from collections import Counter
from dataclasses import dataclass

from .act_one import _combat, _decision, _require, _same_json
from .rewards import ActOneTrial
from .room_choices import _coord, room_action_ids


@dataclass(frozen=True)
class TwoFightResult:
    card_taken: str | None
    second_won: bool | None
    enemy_points: int
    first_won: bool = True


def _name(value):
    _require(isinstance(value, str) and value.strip(), "Expected a nonempty ID")
    return value


def _number(value):
    _require(type(value) is int and value >= 0, "Expected a nonnegative integer")
    return value


def _link(frames, i, previous, *, allow_prompt=False, act_index=0):
    """Check one incoming transition against the preceding validated menu."""
    frame = frames[i]
    _name(frame["state_hash"])
    obs, edge = frame["observation"], frame["transition"]
    run = obs["run"]
    if i:
        first = frames[0]["observation"]
        _require(obs["game_build"] == first["game_build"] and run["seed"] == first["run"]["seed"],
                 "Changed run identity")
        counters = frames[i - 1]["observation"]["run"]["rng_counters"]
        action = previous[edge["action_id"]]
        _require(action["kind"] == edge["kind"] and _number(edge["history_length"]) == i,
                 "Broken action history")
    else:
        _name(run["seed"])
        _name(obs["game_build"]["assembly_sha256"])
        _name(obs["game_build"]["pck_sha256"])
        _require(edge["kind"] == "run_reset" and _number(edge["replayed_actions"]) == 0,
                 "Expected a fresh run map")
        counters, action = {}, None
    streams = run["rng_counters"]
    _require(isinstance(streams, dict) and streams
             and all(_name(k) and _number(v) >= 0 for k, v in streams.items())
             and all(streams[k] >= v for k, v in counters.items()), "Missing or rewound RNG")
    if "enemy_outcomes" in frame:
        _require(obs["decision"]["kind"] in ("combat_action", "terminal"),
                 "Enemy feed outside combat")
    return action, _decision(frame, allow_prompt=allow_prompt, act_index=act_index)


def _links(frames):
    actions, menus = [], []
    legal = None
    for i in range(len(frames)):
        action, legal = _link(frames, i, legal)
        if i:
            actions.append(action)
        menus.append(legal)
    return actions, menus


def _enemy_roster(obs):
    creatures = obs["combat"]["creatures"]
    by_id = {_number(c["combat_id"]): c for c in creatures}
    _require(len(by_id) == len(creatures), "Duplicate combat ID")
    return {key: _name(c["model_id"]) for key, c in by_id.items() if c["side"] == "Enemy"}


def _credit(trial, fight, roster, frame):
    # This extra field is required from the event probe, not stock Divine v2.
    events = frame["enemy_outcomes"]
    _require(isinstance(events, list) and len(events) == len(roster), "Incomplete enemy feed")
    remaining = dict(roster)
    visible = {c["combat_id"]: c["alive"] for c in frame["observation"]["combat"]["creatures"]
               if c["side"] == "Enemy"}
    for event in events:
        key, outcome = _number(event["combat_id"]), event["outcome"]
        _require(remaining.pop(key) == event["model_id"]
                 and outcome in ("alive", "defeated", "escaped")
                 and visible.get(key, False) is (outcome == "alive")
                 and not (outcome == "escaped" and key in visible), "Conflicting enemy outcome")
        if outcome == "defeated":
            trial.confirm_enemy_defeat(fight=fight, combat_id=key)


def _inventory(frame, node):
    # Vendor diagnostic fields are only for cross-checks, never policy input or points.
    floor = node[1] + 1 if node is not None else 0
    s, obs = frame["scoring_features"], frame["observation"]
    run = obs["run"]
    _require(_number(s["schema_version"]) == 3 and s["character"] == "IRONCLAD"
             and _number(s["ascension"]) == _number(s["act_index"]) == 0
             and _number(s["act_floor"]) == floor
             and ((s.get("map_col") is None and s.get("map_row") is None) if node is None else
                  (_number(s["map_col"]), _number(s["map_row"])) == node)
             and _number(s["current_hp"]) <= _number(s["max_hp"]) > 0
             and isinstance(s["deck"], list) and s["deck"] and isinstance(s["relics"], list),
             "Wrong room or invalid diagnostic state")
    cards = [(_name(c["model_id"]), _number(c["upgrades"]),
              None if c.get("enchantment") is None else _name(c["enchantment"])) for c in s["deck"]]
    relics = [_name(x) for x in s["relics"]]
    gold = _number(s["gold"])
    slots = None
    kind = obs["decision"]["kind"]
    if kind == "map_choice":
        _require(_number(run["act_floor"]) == floor, "Map floor mismatch")
    elif kind == "room_reward_choice":
        slots = run["potions"]
        _require(_number(obs["room_rewards"]["current_hp"]) == s["current_hp"]
                 and run["deck"] == [c[0] for c in cards] and run["relics"] == relics
                 and _number(run["gold"]) == gold, "Reward inventory mismatch")
    else:
        player, = [c for c in obs["combat"]["creatures"] if c["side"] == "Player"]
        inventory = obs["inventory"]
        _require(player["hp"] == s["current_hp"] and _number(player["max_hp"]) == s["max_hp"]
                 and _number(run["gold"]) == gold
                 and [r["model_id"] for r in inventory["relics"]] == relics, "Combat inventory mismatch")
        slots = []
        for i, item in enumerate(inventory["potions"]):
            if item is not None:
                _require(_number(item["slot"]) == i, "Mismatched potion slot")
            slots.append(None if item is None else item["model_id"])
    count, capacity = _number(s["potion_count"]), _number(s["potion_capacity"])
    _require(count <= capacity, "Invalid potion capacity")
    if kind != "map_choice":
        _require(isinstance(slots, list) and len(slots) == capacity
                 and len([_name(p) for p in slots if p is not None]) == count, "Potion mismatch")
    return dict(hp=s["current_hp"], maximum=s["max_hp"], gold=gold, deck=Counter(cards),
                relics=relics, count=count, capacity=capacity), slots


def _reward_change(before, after, action, old, new):
    index = action["reward_index"]
    offers = before["room_rewards"]["rewards"]
    updated = after["room_rewards"]["rewards"]
    expected = [dict(r, resolved=True) if i == index else r for i, r in enumerate(offers)]
    if action["reward_kind"] == "card" and not _same_json(expected, updated):
        # cc1f9462 removes the selected card from the resolved offer.
        options = list(offers[index]["options"])
        options.pop(action["option_index"])
        expected[index]["options"] = options
    _require(_same_json(expected, updated), "Expected exactly one resolved offer")
    if action["option_index"] == -1:
        _require(old == new, "Skip changed inventory")
    elif action["reward_kind"] == "gold":
        _require(new["gold"] > old["gold"] and new == dict(old, gold=new["gold"]),
                 "Expected only a gold increase")
    else:
        _require(action["reward_kind"] == "card", "Unsupported item take")
        added = new["deck"] - old["deck"]
        option = offers[index]["options"][action["option_index"]]
        _require(len(added) == 1 and list(added.values()) == [1]
                 and next(iter(added)) == (action["model_id"], _number(option["upgrades"]), None)
                 and new == dict(old, deck=old["deck"] + added), "Wrong permanent deck change")


def _fight(frames, actions, menus, cursor, trial, fight, previous=None):
    choice = actions[cursor]
    params = choice["parameters"]
    node = _coord(params)
    points = frames[cursor]["observation"]["map"]["points"]
    _require(choice["kind"] == "choose_map" and params["point_type"] == "Monster"
             and choice["action_id"] == f"choose_map:{node[0]}:{node[1]}"
             and any(_coord(p["coord"]) == node and p["point_type"] == "Monster"
                     for p in points), "Expected mapped normal fight")
    cursor += 1
    entry = frames[cursor]["observation"]
    roster = _enemy_roster(entry)
    player, = [c for c in entry["combat"]["creatures"] if c["side"] == "Player"]
    _require(roster and all(c["alive"] is True for c in entry["combat"]["creatures"]),
             "Expected living combatants")
    initial = _inventory(frames[cursor], node)
    if previous is not None:
        _require(initial == previous, "Inventory lost on map entry")
    else:
        _require(initial[0] == _inventory(frames[0], None)[0], "Changed starting inventory")
    while True:
        frame = frames[cursor]
        obs = frame["observation"]
        outcome = _combat(obs, menus[cursor])
        state, slots = _inventory(frame, node)
        _require(state == dict(initial[0], hp=state["hp"]) and slots == initial[1],
                 "Unsupported inventory change during combat")
        current = _enemy_roster(obs)
        _require(current.items() <= roster.items() and any(
            c["side"] == "Player" and c["combat_id"] == player["combat_id"]
            for c in obs["combat"]["creatures"]), "Unsupported roster change")
        if outcome is not None:
            _credit(trial, fight, roster, frame)
            return cursor, outcome, node, (state, slots)
        _require("enemy_outcomes" not in frame, "Premature enemy feed")
        cursor += 1


def _rewards(frames, actions, cursor, node, inventory):
    state, slots = inventory
    obs = frames[cursor]["observation"]
    card_resolved, taken = False, None
    while True:
        choice = actions[cursor]
        cursor += 1
        frame = frames[cursor]
        room_action_ids(frame)
        after = frame["observation"]
        new, new_slots = _inventory(frame, node)
        if choice["kind"] == "leave_room_rewards":
            path = after["map"]
            _require(card_resolved and after["decision"]["kind"] == "map_choice"
                     and path["visited"] == [path["current"]] and _coord(path["current"]) == node
                     and _same_json(frames[0]["observation"]["map"]["points"], path["points"])
                     and new == state, "Invalid map return")
            return cursor, taken, (state, slots)
        _require(after["decision"]["kind"] == "room_reward_choice"
                 and new_slots == slots, "Unexpected reward transition")
        if choice["kind"] == "generate_room_rewards":
            _require(new == state and all(not r["resolved"] for r in
                     after["room_rewards"]["rewards"]), "Invalid starting rewards")
        else:
            params = choice["parameters"]
            _reward_change(obs, after, params, state, new)
            if obs["room_rewards"]["rewards"][params["reward_index"]]["kind"] == "card":
                _require(not card_resolved, "Expected one card offer")
                card_resolved, taken = True, params["model_id"]
        state, obs = new, after


def check_two_fights(frames: list[dict]) -> TwoFightResult:
    """Check a fixed diagnostic route from run_reset through fight two, before rewards.

    Stop on first loss. Otherwise require explicit card take/skip, stable potion slots and no other item takes
    or special effects. Reject unsupported paths instead of scoring partial runs.
    """
    try:
        _require(isinstance(frames, list) and len(frames) >= 3, "Incomplete two-fight trace")
        actions, menus = _links(frames)
        start = frames[0]["observation"]
        path = start["map"]
        _require(start["decision"]["kind"] == "map_choice" and start["run"]["act_index"] == 0
                 and not start["terminal"] and path["visited"] == [] and path.get("current") is None,
                 "Expected opening map")
        trial = ActOneTrial()
        cursor, won, node, inventory = _fight(frames, actions, menus, 0, trial, 0)
        if not won:
            _require(cursor == len(frames) - 1, "Unexpected frames after defeat")
            return TwoFightResult(None, None, trial.enemy_points, first_won=False)
        cursor, taken, inventory = _rewards(frames, actions, cursor, node, inventory)
        cursor, won, _, _ = _fight(frames, actions, menus, cursor, trial, 1, inventory)
        _require(cursor == len(frames) - 1, "Stop before second rewards")
        return TwoFightResult(taken, won, trial.enemy_points)
    except (AttributeError, IndexError, KeyError, TypeError) as exc:
        raise ValueError("Malformed or incomplete two-fight trace") from exc


def verify_replay(reference: list[dict], replay: list[dict]) -> TwoFightResult:
    """Validate both runs, compare non-timing evidence and report the trial only once."""
    result = check_two_fights(reference)
    check_two_fights(replay)
    for i, (first, second) in enumerate(zip(reference, replay, strict=True)):
        for key in ("state_hash", "observation", "scoring_features", "enemy_outcomes"):
            _require(_same_json(first.get(key), second.get(key)), f"{key} diverged at step {i}")
        if i:
            _require(first["transition"]["action_id"] == second["transition"]["action_id"],
                     f"Action diverged at step {i}")
    return result
