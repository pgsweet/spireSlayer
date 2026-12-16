"""Follow-up choices for the Act pilot only. Match each native combination exactly."""

from itertools import combinations
from math import comb
from urllib.parse import quote

from .act_one import _require, _same_json
from .two_fights import _name, _number

KINDS = ("choose_cards", "choose_option", "choose_custom_reward", "skip_custom_rewards")


def _selections(choice, prompt, limit):
    key, kind = _name(choice["choice_id"]), choice["kind"]
    _require((kind, prompt) in (("choose_cards", "card_choice"), ("choose_option", "option_choice")),
             "Wrong follow-up decision")
    options = choice["options"]
    lo, hi = _number(choice["min_select"]), _number(choice["max_select"])
    _require(isinstance(options, list) and lo <= hi <= len(options) <= 100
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
