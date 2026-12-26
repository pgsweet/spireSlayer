"""Check Divine v2 decisions and a boss segment offline. No game, policy or fitness."""

import json


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _same_json(left, right):
    # Compare decoded native structures directly. Never equate True with 1.
    if type(left) is not type(right):
        return False
    if type(left) is dict:
        if len(left) != len(right):
            return False
        for key, value in left.items():
            if type(key) is not str or key not in right or not _same_json(value, right[key]):
                return False
        return True
    if type(left) is list:
        if len(left) != len(right):
            return False
        for a, b in zip(left, right):
            if not _same_json(a, b):
                return False
        return True
    if left is None or type(left) in (str, bool, int):
        return left == right
    return json.dumps(left, sort_keys=True, allow_nan=False) == json.dumps(
        right, sort_keys=True, allow_nan=False)


def _decision(frame, *, allow_prompt=False, act_index=0):
    obs = frame["observation"]
    actions = frame["legal_actions"]
    # Native combat observations can omit the index after map entry.
    if "act_index" in obs["run"]:
        act = obs["run"]["act_index"]
        _require(type(act) is int and act == act_index and 0 <= act <= 2, "Unexpected act")
    _require(type(obs["schema_version"]) is int and obs["schema_version"] == 2
             and type(obs["run"]["ascension"]) is int and obs["run"]["ascension"] == 0
             and type(frame["terminated"]) is bool and frame["terminated"] is obs["terminal"]
             and frame["victory"] is False and obs["victory"] is False
             and (allow_prompt or (obs.get("outstanding_choice") is None
                                   and obs.get("outstanding_rewards") is None)),
             "Unexpected run state")
    _require(isinstance(actions, list) and _same_json(actions, obs["decision"]["legal_actions"])
             and all(isinstance(a["action_id"], str) and a["action_id"].strip() for a in actions),
             "Missing or conflicting legal actions")
    by_id = {a["action_id"]: a for a in actions}
    _require(len(by_id) == len(actions), "Ambiguous legal action IDs")
    return by_id


def _boss_node(obs, action, act_index):
    _require(obs["decision"]["kind"] == "map_choice" and obs["terminal"] is False
             and obs["run"]["act_index"] == act_index,
             "Expected a map choice in the current act")
    params = action["parameters"]
    points = obs["map"]["points"]
    bosses = [p["coord"] for p in points if p["point_type"] == "Boss"]
    coords = [(p["coord"]["col"], p["coord"]["row"]) for p in points]
    _require(action["kind"] == "choose_map" and params["point_type"] == "Boss"
             and len(set(coords)) == len(coords)
             and all(type(coord[k]) is int for coord in [params, *bosses] for k in ("col", "row"))
             and bosses == [dict(col=params["col"], row=params["row"])],
             "Expected the single mapped boss node")


def _check_status(creatures):
    _require(all(
        c["side"] in ("Player", "Enemy") and type(c["hp"]) is int and c["hp"] >= 0
        and c["alive"] is (c["hp"] > 0) for c in creatures), "Unclear combatant status")


def _pilot_view(obs):
    """Resolve the owner before using the single-player linked combat layout."""
    combat = obs["combat"]
    creatures = combat["creatures"]
    players = [c for c in creatures if c["side"] == "Player"]
    owners = [c for c in players if c["model_id"] == "IRONCLAD"]
    _require(len(owners) == 1, "Missing or ambiguous Ironclad")
    owner = owners[0]
    if len(players) == 1:
        return obs, owner

    _check_status(creatures)
    ids = [c.get("combat_id") for c in creatures]
    _require(all(type(i) is int and i >= 0 for i in ids) and len(set(ids)) == len(ids),
             "Ambiguous combat IDs")
    # Native VisibleInventory reads both values directly from _player.Creature.
    visible = obs.get("visible") or {}
    hp, maximum = visible.get("current_hp"), visible.get("max_hp")
    _require(type(hp) is int and type(maximum) is int and 0 <= hp <= maximum > 0
             and all(type(c.get("max_hp")) is int and c["hp"] <= c["max_hp"] > 0 for c in players),
             "Invalid player-side HP")
    matches = [c for c in players if (c["hp"], c["max_hp"]) == (hp, maximum)]
    _require(len(matches) == 1 and matches[0] is owner, "Ambiguous combat owner")
    # Keep native target lists and actions intact: unsupported targets must fail.
    rows = [c for c in creatures if c is owner or c["side"] == "Enemy"]
    return dict(obs, combat=dict(combat, creatures=rows)), owner


def _combat(obs, actions, *, act_index=0):
    creatures = obs["combat"]["creatures"]
    players = [c for c in creatures if c["side"] == "Player"]
    _require(len(players) == 1 and players[0]["model_id"] == "IRONCLAD", "Unexpected combat owner")
    player = players[0]
    _check_status(creatures)
    enemy_alive = any(c["alive"] for c in creatures if c["side"] == "Enemy")
    reviving = "reviving" in obs["combat"]
    if reviving:
        enemies = [c for c in creatures if c["side"] == "Enemy"]
        _require(obs["combat"]["reviving"] is True and act_index == 2 and player["alive"]
                 and obs["visible"]["boss"] == "TEST_SUBJECT_BOSS" and not enemy_alive
                 and len(enemies) == 1 and enemies[0]["model_id"] == "TEST_SUBJECT"
                 and any(p["model_id"] == "ADAPTABLE_POWER" for p in enemies[0]["powers"]),
                 "Invalid Test Subject revival")
    kind = obs["decision"]["kind"]
    if not player["alive"]:
        _require(obs["terminal"] and kind == "terminal" and not actions, "Unconfirmed defeat")
        return False
    _require(not obs["terminal"] and kind == "combat_action", "Not active run-mode combat")
    if enemy_alive or reviving:
        _require(actions and all(a["kind"] in ("play_card", "use_potion", "discard_potion", "end_turn")
                                 for a in actions.values()), "Unsupported boss decision")
        return None

    # Run-mode combat does not set victory on room clear. Never request the rewards.
    _require(list(actions.values()) == [dict(action_id="generate_room_rewards",
                                             kind="generate_room_rewards", parameters={})],
             "Missing exclusive room-clear signal")
    return True


def boss_result(frames: list[dict], *, validate_prompt=None, act_index=0) -> bool:
    """Classify a contiguous boss segment, not an entire act or an isolated fight.

    Start at the map immediately before entering the boss. Include each subsequent
    step result through death or room clear. The caller owns build verification,
    source authenticity and the earlier run. Missing evidence is never a loss.
    """
    try:
        _require(isinstance(frames, list) and len(frames) >= 3, "Incomplete boss segment")
        first = frames[0]["observation"]
        build, seed = first["game_build"], first["run"]["seed"]
        _require(all(isinstance(x, str) and x.strip() for x in
                     (seed, build["assembly_sha256"], build["pck_sha256"])), "Missing run identity")
        legal = _decision(frames[0], act_index=act_index)
        count = None
        for i, frame in enumerate(frames[1:], 1):
            obs, edge = frame["observation"], frame["transition"]
            action = legal[edge["action_id"]]
            _require(action["kind"] == edge["kind"] and obs["game_build"] == build
                     and obs["run"]["seed"] == seed and type(edge["history_length"]) is int
                     and edge["history_length"] > 0
                     and (count is None or edge["history_length"] == count + 1), "Broken transition")
            count = edge["history_length"]
            if i == 1:
                _boss_node(first, action, act_index)
            legal = _decision(frame, allow_prompt=validate_prompt is not None, act_index=act_index)
            if obs.get("outstanding_choice") is not None or obs.get("outstanding_rewards") is not None:
                opening_card = (obs["decision"]["kind"] == "card_choice" and obs.get("outstanding_choice")
                                and not obs.get("outstanding_rewards"))
                _require(not obs["terminal"] and "combat" in obs and (i > 1 or opening_card),
                         "Unexpected boss prompt")
                validate_prompt(frame)
                continue
            outcome = _combat(_pilot_view(obs)[0], legal, act_index=act_index)
            if outcome is not None:
                _require(i == len(frames) - 1 and i > 1, "Unexpected boss result boundary")
                return outcome
        raise ValueError("Boss combat is incomplete")
    except (KeyError, TypeError, AttributeError) as exc:
        raise ValueError("Malformed or unsupported boss segment") from exc
