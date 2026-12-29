"""Trial's modal is a separate policy decision. Only a native confirmation ends a run."""

from .act_one import _require, _same_json
from .two_fights import _number


CONFIRMATION = "ABANDON_RUN_CONFIRMATION"
DOUBLE_DOWN = "TRIAL.pages.REJECT.options.DOUBLE_DOWN"
_REJECT = ("TRIAL.pages.REJECT.options.ACCEPT", DOUBLE_DOWN)
BUTTONS = ("GENERIC_POPUP.confirm", "GENERIC_POPUP.cancel")
_YES = f"choose_event:0:{BUTTONS[0]}"


def check_menu(event, *, popup):
    keys = BUTTONS if popup else _REJECT
    options = [dict(option_index=i, text_key=key, locked=False, chosen=False, is_proceed=key == DOUBLE_DOWN)
               for i, key in enumerate(keys)]
    expected = dict(model_id="TRIAL", finished=False, options=options)
    if popup:
        expected["confirmation"] = CONFIRMATION
    _require(_same_json(event, expected), "Incomplete Trial options")


def check_transition(previous, action, current, *, campaign, act_index, route):
    """Verify modal entry, cancellation or native abandonment on the same Unknown node."""
    before = previous.get("event") or {}
    after = current.get("event") or {}
    key = action["parameters"].get("text_key") if action["kind"] == "choose_event" else None
    if (key != DOUBLE_DOWN and "confirmation" not in before and "confirmation" not in after
            and "abandoned" not in current and key not in BUTTONS):
        return None
    _require(campaign and act_index == 2 and route and route[-1]["point_type"] == "Unknown"
             and previous["decision"]["kind"] == "event_choice"
             and not current.get("outstanding_choice") and not current.get("outstanding_rewards"),
             "Unexpected Trial confirmation")
    check_menu(before, popup=key != DOUBLE_DOWN)
    if key == BUTTONS[0]:
        hp = _number(previous["visible"]["current_hp"])
        _require(action["action_id"] == _YES and hp > 0 and current.get("abandoned") is True
                 and current["decision"]["kind"] == "run_terminal" and current["terminal"] is True
                 and current["decision"]["legal_actions"] == [] and not after and "combat" not in current,
                 "Unconfirmed Trial abandonment")
        return dict(confirmation=before["confirmation"], action_id=action["action_id"],
                    before_hp=hp, native_abandoned=current["abandoned"])
    _require(key in (DOUBLE_DOWN, BUTTONS[1]) and "abandoned" not in current and not current["terminal"]
             and current["decision"]["kind"] == "event_choice"
             and _same_json(previous["run"], current["run"])
             and _same_json(previous["visible"], current["visible"]), "Unexpected Trial state change")
    check_menu(after, popup=key == DOUBLE_DOWN)
    return None


def validate_abandonment(case):
    evidence = case.get("abandonment")
    fields = {"confirmation", "action_id", "before_hp", "native_abandoned"}
    _require(isinstance(evidence, dict) and evidence.keys() == fields
             and evidence["confirmation"] == CONFIRMATION and evidence["action_id"] == _YES
             and evidence["native_abandoned"] is True and 0 < _number(evidence["before_hp"]) <= case["max_hp"]
             and len(case["acts"]) == 3 and case["route"][-1]["point_type"] == "Unknown"
             and case["damage_bonus"] == case["hp"] == 0, "Invalid Trial abandonment")
