"""Canonical Act 1 policy slots for visible Divine v2 room menus."""

from urllib.parse import quote

from .act_one import _decision, _require, _same_json
from .room_choices import _reward_actions, room_action_ids
from .two_fights import _name, _number


# Policy vocabulary: changing this order or the slot order changes the input layout.
KINDS = ("choose_rest", "leave_rest", "buy_shop", "leave_shop",
         "choose_event", "leave_event", "open_treasure", "choose_treasure",
         "skip_treasure", "leave_treasure", "choose_room_reward", "leave_room_rewards")


def _flag(value):
    _require(type(value) is bool, "Expected a menu flag")
    return value


def _items(value):
    _require(isinstance(value, list), "Expected a list of menu options")
    return value


def _rest(site, prompt):
    selected = _flag(site["selected"])
    _require(prompt == ("rest_complete" if selected else "rest_choice"), "Unexpected rest phase")
    options = {}
    for option in _items(site["options"]):
        key = _name(option["option_id"])
        _require(key not in options, "Duplicate rest ID")
        options[key] = _flag(option["enabled"])
    if selected:
        yield "leave_rest", "leave_rest", {}
    else:
        for key in sorted(options):
            if options[key]:
                yield f"choose_rest:{key}", "choose_rest", dict(option_id=key)


def _shop(shop, prompt):
    _require(prompt == "shop_choice", "Unexpected shop phase")
    for i, entry in enumerate(_items(shop["entries"])):
        kind, model = entry["kind"], entry.get("model_id")
        _require(_number(entry["entry_index"]) == i
                 and kind in ("card", "relic", "potion", "card_removal"), "Unsupported shop entry")
        if kind == "card_removal":
            _require(model is None, "Unexpected removal model")
        else:
            _name(model)
        cost = _number(entry["cost"])
        stocked, affordable = _flag(entry["stocked"]), _flag(entry["enough_gold"])
        if stocked and affordable:
            yield f"buy_shop:{i}:{kind}:{model or 'none'}", "buy_shop", dict(
                entry_index=i, entry_kind=kind, model_id=model, cost=cost)
    yield "leave_shop", "leave_shop", {}


def _event(event, prompt):
    finished = _flag(event["finished"])
    _require(prompt == ("event_complete" if finished else "event_choice"), "Unexpected event phase")
    previous = -1
    for option in _items(event["options"]):
        # CaptureEvent drops null options after indexing, so gaps are possible.
        i = _number(option["option_index"])
        _require(i > previous, "Ambiguous event index")
        previous = i
        key = _name(option["text_key"])
        proceed = _flag(option["is_proceed"])
        locked, chosen = _flag(option["locked"]), _flag(option["chosen"])
        if not (finished or locked or chosen):
            yield f"choose_event:{i}:{quote(key, safe='')}", "choose_event", dict(
                option_index=i, text_key=key, is_proceed=proceed)
    if finished:
        yield "leave_event", "leave_event", {}


def _treasure(room, prompt):
    opened, resolved = _flag(room["opened"]), _flag(room["resolved"])
    options = _items(room["relic_options"])
    if not opened:
        _require(prompt == "treasure_open" and not resolved and not options, "Invalid closed treasure")
        yield "open_treasure", "open_treasure", {}
    elif resolved:
        _require(prompt == "treasure_complete" and not options, "Invalid resolved treasure")
        yield "leave_treasure", "leave_treasure", {}
    else:
        _require(prompt == "treasure_relic_choice", "Expected a treasure choice")
        for i, option in enumerate(options):
            _require(_number(option["option_index"]) == i, "Invalid treasure index")
            model = _name(option["model_id"])
            yield f"choose_treasure:{i}:{model}", "choose_treasure", dict(option_index=i, model_id=model)
        yield "skip_treasure", "skip_treasure", {}


_BUILDERS = {"rest_site": _rest, "shop": _shop, "event": _event, "treasure": _treasure}
_ROOM_FIELDS = (*_BUILDERS, "room_rewards", "map", "combat", "reward", "custom_rewards")


def _checked_actions(frame, act_index):
    obs = frame["observation"]
    prompt = obs["decision"]["kind"]
    rooms = [key for key in _ROOM_FIELDS if obs.get(key) is not None]
    _require(len(rooms) == 1, "Expected one room menu")
    room = rooms[0]
    if room == "room_rewards":
        _require(prompt == "room_reward_choice", "Expected room rewards")
        room_action_ids(frame, act_index=act_index)
        # The validator returns wire order; use its independent offer order for slots.
        yield from _reward_actions(obs)
        return

    remaining = _decision(frame, act_index=act_index)
    _require(not obs["terminal"] and remaining and room in _BUILDERS, "Unsupported or empty menu")
    for key, kind, params in _BUILDERS[room](obs[room], prompt):
        action = remaining.pop(key)
        _require(action["kind"] == kind and _same_json(action["parameters"], params),
                 "Unexpected menu action")
        yield key, kind, params
    _require(not remaining, "Extra menu actions")


def menu_options(frame: dict, *, act_index=0) -> tuple[tuple[str, str, str, int], ...]:
    """Return (RPC ID, kind, visible option identity, cost) in native builder order."""
    try:
        return tuple((key, kind, params.get("model_id") or params.get("text_key")
                     or params.get("option_id") or "", params.get("cost", 0))
                     for key, kind, params in _checked_actions(frame, act_index))
    except (KeyError, TypeError, AttributeError) as exc:
        raise ValueError("Malformed or incomplete Act 1 menu") from exc
