"""Offline menu checks for Divine v2 post-combat rewards and map returns."""

from .act_one import _decision, _require, _same_json


def _coord(point):
    col, row = point["col"], point["row"]
    _require(type(col) is int and type(row) is int, "Invalid map coordinate")
    return col, row


def _map_actions(obs):
    path = obs["map"]
    _require(obs["run"]["act_index"] == 0 and path["current"] is not None
             and isinstance(path["visited"], list) and path["visited"]
             and isinstance(path["points"], list), "Expected a map return, not the opening map")
    visited = [_coord(p) for p in path["visited"]]
    points = {_coord(p["coord"]): p for p in path["points"]}
    current = _coord(path["current"])
    _require(len(points) == len(path["points"]) and len(set(visited)) == len(visited)
             and current == visited[-1] and set(visited) <= points.keys(),
             "Ambiguous map or visited path")
    children = points[current]["children"]
    _require(isinstance(children, list) and children, "Expected reachable map choices")
    for child in children:
        col, row = coord = _coord(child)
        kind = points[coord]["point_type"]
        _require(coord not in visited and isinstance(kind, str) and kind.strip(),
                 "Invalid next node")
        yield f"choose_map:{col}:{row}", "choose_map", dict(col=col, row=row, point_type=kind)


def _reward_actions(obs):
    rewards = obs["room_rewards"]["rewards"]
    _require(isinstance(rewards, list), "Expected a list of room rewards")
    for index, reward in enumerate(rewards):
        kind, options = reward["kind"], reward["options"]
        _require(type(reward["reward_index"]) is int and reward["reward_index"] == index
                 and type(reward["resolved"]) is bool and isinstance(options, list)
                 and kind in ("gold", "card", "relic", "potion", "specialcard"), "Unsupported reward")
        if reward["resolved"]:
            continue
        ids = [option["model_id"] for option in options]
        if kind == "card":
            _require(ids, "Missing card options")
        else:
            _require(len(ids) == (0 if kind in ("gold", "specialcard") else 1), "Unexpected reward option count")
        _require(all(isinstance(item, str) and item.strip() for item in ids), "Invalid reward ID")
        prefix = f"choose_room_reward:{index}"
        for i, model in enumerate(ids or [None]):
            suffix = f"card:{i}:{model}" if kind == "card" else "take"
            yield f"{prefix}:{suffix}", "choose_room_reward", dict(
                reward_index=index, option_index=i, reward_kind=kind, model_id=model)
        # Divine uses the raw class name on a skip, not the lower-case take kind.
        raw_kind = "SpecialCardReward" if kind == "specialcard" else kind.title() + "Reward"
        yield f"{prefix}:skip", "choose_room_reward", dict(
            reward_index=index, option_index=-1, reward_kind=raw_kind, model_id=None)
    yield "leave_room_rewards", "leave_room_rewards", {}


def room_action_ids(frame: dict, *, act_index=0) -> tuple[str, ...]:
    """Return the original menu order only after checking both copies and the offers.

    No action execution or recommendation. This checks one decision, not whether
    the run reached this room legitimately or applied a previous choice.
    """
    try:
        legal = _decision(frame, act_index=act_index)
        obs = frame["observation"]
        kind = obs["decision"]["kind"]
        _require(not obs["terminal"] and kind in ("room_reward_choice", "map_choice"),
                 "Expected a post-fight menu")
        expected = _map_actions(obs) if kind == "map_choice" else _reward_actions(obs)
        remaining = dict(legal)
        for key, action_kind, params in expected:
            item = remaining.pop(key)
            _require(item["kind"] == action_kind and _same_json(item["parameters"], params),
                     "Unexpected action parameters")
        _require(not remaining, "Extra actions in menu")
        return tuple(legal)
    except (KeyError, TypeError, AttributeError) as exc:
        raise ValueError("Malformed or incomplete room menu") from exc
