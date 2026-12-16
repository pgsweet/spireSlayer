"""Follow-up choices for the Act pilot. Verify each complete native menu."""

from itertools import combinations
from math import comb
from urllib.parse import quote

from .act_one import _require, _same_json
from .two_fights import _name, _number

KINDS = ("choose_cards", "choose_option", "choose_custom_reward", "skip_custom_rewards")


def check_card_transition(previous, action, current):
    """Only the chosen card may be added while the same prompt is pending."""
    before = previous.get("outstanding_choice")
    after = current.get("outstanding_choice")
    if before and "selected_ids" in before:
        added = action["parameters"]["option_ids"]
        selected = before["selected_ids"] + added
        if added and len(selected) < before["max_select"]:
            _require(_same_json(after, dict(before, selected_ids=selected)),
                     "Card pick did not advance the current prompt")
            return
        _require(not after or after["choice_id"] != before["choice_id"], "Completed card prompt repeated")
    if after and "selected_ids" in after:
        _require(after["selected_ids"] == [], "New card prompt has prior picks")


def card_picks(obs, legal, limit):
    """Keep the original card slots even when a previous pick is no longer legal."""
    choice = obs["outstanding_choice"]
    key = _name(choice["choice_id"])
    options, selected = choice["options"], choice["selected_ids"]
    lo, hi = _number(choice["min_select"]), _number(choice["max_select"])
    _require(obs.get("outstanding_rewards") is None and obs["decision"]["kind"] == "card_choice"
             and choice["kind"] == "choose_cards" and isinstance(options, list)
             and lo <= hi <= len(options) < limit and hi > 1
             and isinstance(selected, list) and len(selected) < hi, "Invalid multi-card prompt")
    ids = [_name(item["option_id"]) for item in options]
    picked = {_name(option) for option in selected}
    _require(len(set(ids)) == len(ids) and len(picked) == len(selected) and picked.issubset(ids),
             "Invalid card selection history")
    remaining = dict(legal)

    def check(suffix, values):
        token = f"choose_cards:{key}:{suffix}"
        action = remaining.pop(token, None)
        _require(action and action["kind"] == "choose_cards"
                 and _same_json(action["parameters"], dict(choice_id=key, option_ids=values)),
                 "Missing or conflicting card pick")
        return token

    slots = [check("done", []) if len(picked) >= lo else None]
    for i, option in enumerate(ids):
        slots.append(None if option in picked else check(f"pick:{i}", [option]))
    _require(not remaining, "Unexpected card pick")
    return slots


def _selections(choice, prompt, limit):
    key, kind = _name(choice["choice_id"]), choice["kind"]
    _require((kind, prompt) in (("choose_cards", "card_choice"), ("choose_option", "option_choice")),
             "Wrong follow-up decision")
    options = choice["options"]
    lo, hi = _number(choice["min_select"]), _number(choice["max_select"])
    _require("selected_ids" not in choice and isinstance(options, list) and lo <= hi <= len(options) <= 100
             and sum(comb(len(options), i) for i in range(lo, hi + 1)) <= limit, "Unsupported choice size")
    labels = {}
    for item in options:
        option = _name(item["option_id"])
        _require(option not in labels, "Repeated choice option")
        if "cards" in item:
            labels[option] = _name("+".join(_name(card["model_id"]) for card in item["cards"]))
        else:
            labels[option] = _name(item["model_id"])
    for n in range(lo, hi + 1):
        for group in combinations(labels, n):
            suffix = "+".join(quote(x, safe="") for x in group) or "skip"
            yield (f"{kind}:{key}:{suffix}", kind, dict(choice_id=key, option_ids=list(group)),
                   "+".join(labels[x] for x in group))


def _rewards(rewards, prompt):
    _require(prompt == "custom_reward_choice" and type(rewards["can_skip"]) is bool,
             "Unexpected reward prompt")
    for i, group in enumerate(rewards["rewards"]):
        top = group["reward"]
        _require(_number(group["reward_index"]) == i and type(top["selected"]) is bool,
                 "Invalid custom reward")
        if top["selected"]:
            continue
        children = group["children"]
        _require(isinstance(children, list) and bool(children) == (top["implementation"] == "LinkedRewardSet"),
                 "Invalid linked rewards")
        for j, item in enumerate(children) if children else [(-1, top)]:
            kind = _name(item["kind"])
            models = item["cards"] if kind == "card" else [item.get("model_id")]
            _require(isinstance(models, list) and models, "Missing reward choices")
            for k, model in enumerate(models):
                if model is not None or kind == "card":
                    _name(model)
                params = dict(reward_index=i, child_index=j, option_index=k, reward_kind=kind, model_id=model)
                yield (f"choose_custom_reward:{i}:{j}:{k}:{kind}:{model or 'none'}",
                       "choose_custom_reward", params, model or kind)
    if rewards["can_skip"]:
        yield "skip_custom_rewards", "skip_custom_rewards", {}, ""


def follow_up(obs, legal, limit):
    choice, rewards = obs.get("outstanding_choice"), obs.get("outstanding_rewards")
    _require((choice is None) != (rewards is None), "Expected exactly one follow-up")
    prompt = obs["decision"]["kind"]
    expected = _selections(choice, prompt, limit) if choice is not None else _rewards(rewards, prompt)
    remaining = dict(legal)
    result = []
    for key, kind, params, label in expected:
        action = remaining.pop(key, None)
        _require(action and action["kind"] == kind and _same_json(action["parameters"], params),
                 "Missing or conflicting follow-up option")
        result.append((key, kind, label, 0))
    _require(not remaining and 0 < len(result) <= limit, "Unexpected follow-up menu")
    return result
