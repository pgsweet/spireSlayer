"""Optional verified V6 input fields. No route forecasts or hidden room contents."""
from functools import lru_cache
from hashlib import sha256

import numpy as np

from . import act_map
from .act_one import _require
from .two_fights import _name, _number

# Each visible (card, upgrade level) gets one bin in each half. This distinguishes
# two level-one copies from an unupgraded and a level-two copy with the same sum.
_BINS = 64
SHARED = 3 + 1 + len(act_map._ROOMS) + 2 * _BINS
DETAIL = 4  # amount, amount known, upgrade level, upgrade known


@lru_cache(maxsize=4096)
def _bins(name, level):
    digest = sha256(f"{level}/{_name(name)}".encode()).digest()
    return digest[0] % _BINS, _BINS + digest[1] % _BINS


@lru_cache(maxsize=128)
def _counts(deck):
    values = np.zeros(2 * _BINS, dtype=np.float32)
    for name, level in deck:
        i, j = _bins(name, level)
        values[i] += 1
        values[j] += 1
    values /= 5
    values.flags.writeable = False
    return values


def state(out, visible, index, deck):
    _require(type(index) is int and 0 <= index < 3, "Unexpected context act")
    out[index] = 1
    rooms = visible.get("upcoming")
    if rooms is not None:
        _require(isinstance(rooms, list) and len(rooms) <= act_map.ACTIONS, "Invalid upcoming rooms")
        out[3] = 1
        for name in rooms:
            _require(name in act_map._ROOMS, "Unknown upcoming room type")
            out[4 + act_map._ROOMS.index(name)] += 1
    out[SHARED - 2 * _BINS:SHARED] = _counts(deck)


def level(out, value):
    if value is not None:
        out[2:] = _number(value), 1


def offer(out, obs, action, params):
    """Attach details to the validated offer slot, including explicit gold skips."""
    if action == "buy_shop":
        if params["entry_kind"] == "card":
            level(out, obs["shop"]["entries"][params["entry_index"]].get("upgrades"))
    elif action in ("choose_cards", "choose_option"):
        if params["option_ids"]:
            selected = set(params["option_ids"])
            levels = [card.get("upgrades") for item in obs["outstanding_choice"]["options"]
                      if item["option_id"] in selected for card in item.get("cards", [item])]
            if levels and None not in levels:
                level(out, sum(_number(n) for n in levels))
    elif action in ("choose_room_reward", "choose_custom_reward"):
        index, option = params["reward_index"], params["option_index"]
        if action == "choose_room_reward":
            item = obs["room_rewards"]["rewards"][index]
            if item["kind"] == "card" and option >= 0:
                level(out, item["options"][option].get("upgrades"))
        else:
            group = obs["outstanding_rewards"]["rewards"][index]
            child = params["child_index"]
            item = group["reward"] if child == -1 else group["children"][child]
            if item["kind"] == "card" and item.get("upgrades") is not None:
                levels = item["upgrades"]
                _require(isinstance(levels, list) and len(levels) == len(item["cards"]), "Invalid draft levels")
                level(out, levels[option])
        if item["kind"] == "gold" and item.get("amount") is not None:
            out[:2] = _number(item["amount"]) / 100, 1
