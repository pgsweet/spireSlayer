"""Training-only turn outcomes from a completed, ledger-checked fight."""

from .act_one import _check_status, _pilot_view, _require
from .two_fights import _number


def _action_evidence(obs, following, selected, defeated):
    """Capture one acknowledged edge. The ledger still holds this edge's final defeats."""
    edge, after = following["transition"], following["observation"]
    _require(edge["action_id"] == selected, "Mismatched combat action")
    if (obs["decision"]["kind"] != "combat_action" or edge["kind"] == "end_turn"
            or after["decision"]["kind"] not in ("combat_action", "terminal")
            or after.get("outstanding_choice") or edge.get("enemy_summons")):
        return None
    prior, current = obs["combat"], after["combat"]
    if (prior["turn"] != current["turn"] or prior.get("reviving") or current.get("reviving")
            or obs["visible"]["max_hp"] != after["visible"]["max_hp"]):
        return None
    # Follow combat IDs, independent of display order. A missing enemy counts
    # only on its final live frame and only with a verified defeat. Escapes,
    # incomplete observations and temporary downings censor the transition.
    enemies = {c["combat_id"]: c for c in current["creatures"] if c["side"] == "Enemy"}
    losses = []
    for creature in prior["creatures"]:
        if creature["side"] != "Enemy" or not creature["alive"]:
            continue
        key = creature["combat_id"]
        other = enemies.get(key)
        if key in defeated:
            losses.append(creature["hp"])
        elif (other is None or not other["alive"] or creature["model_id"] != other["model_id"]
              or creature["max_hp"] != other["max_hp"]):
            return None
        else:
            losses.append(max(0, creature["hp"] - other["hp"]))
    if not losses:
        return None
    for slot, option in enumerate(obs["decision"]["legal_actions"]):
        if option["action_id"] == selected:
            _require(option["kind"] == edge["kind"], "Mismatched combat action kind")
            return slot, current["turn"], after["visible"]["current_hp"], losses
    raise ValueError("Missing combat action")


def action_labels(obs, selected, turn, evidence):
    """Check compact post-action evidence against the frozen choice and turn outcome."""
    if evidence is None:
        return -1, -1, -1
    _require(obs["decision"]["kind"] == "combat_action" and isinstance(evidence, list)
             and len(evidence) == 4, "Unexpected action evidence")
    slot, number, hp, losses = evidence
    actions = obs["decision"]["legal_actions"]
    combat = obs["combat"]
    maximum = obs["visible"]["max_hp"]
    _require(type(slot) is int and 0 <= slot < len(actions) and actions[slot]["action_id"] == selected
             and actions[slot]["kind"] in ("play_card", "use_potion", "discard_potion")
             and type(number) is int and number == combat["turn"] and not combat.get("reviving")
             and type(hp) is int and 0 <= hp <= maximum
             and (hp > 0 or (turn[1] == 0 and turn[2] == 0)), "Invalid action boundary")
    before = [c["hp"] for c in combat["creatures"] if c["side"] == "Enemy" and c["alive"]]
    _require(before and isinstance(losses, list) and len(losses) == len(before)
             and all(type(start) is int and start > 0 and type(v) is int and 0 <= v <= start
                     for v, start in zip(losses, before)),
             "Invalid enemy HP losses")
    kill = int(any(v == start for v, start in zip(losses, before)))
    _require(kill <= turn[0], "Action defeat contradicts turn evidence")
    return sum(losses) / sum(before), max(0, obs["visible"]["current_hp"] - hp) / maximum, kill


def turn_evidence(frames, steps, *, actions=None):
    """Scan once backwards, including forced actions and nested selectors."""
    _require(actions is None or len(actions) == len(steps), "Missing recorded combat action")
    if not steps:
        return []
    _require(frames and 0 <= steps[0] <= steps[-1] < len(frames) - 1, "Missing combat frames")
    end = frames[-1]
    defeated = {e["combat_id"] for e in end["enemy_outcomes"] if e["outcome"] == "defeated"}
    hp = _number(end["observation"]["visible"]["current_hp"])
    later_turn = None
    remaining = kill = 0
    result = []
    for i in range(len(frames) - 2, steps[0] - 1, -1):
        obs = frames[i]["observation"]
        combat = obs["combat"]
        turn = _number(combat["turn"])
        if later_turn is not None and later_turn != turn:
            _require(turn < later_turn, "Combat turn decreased")
            remaining += 1
            kill = 0
            hp = frames[i + 1]["observation"]["visible"]["current_hp"]
        later_turn = turn
        # Attribute only a confirmed defeat, at the transition after its
        # final live appearance. A temporary downing can precede a revival.
        _check_status(combat["creatures"])
        _, player = _pilot_view(obs)
        for name, key in (("current_hp", "hp"), ("max_hp", "max_hp")):
            _require(_number(obs["visible"][name]) == _number(player[key]), "Conflicting turn HP")
        selected = i == steps[-1 - len(result)]
        if selected and actions is not None:
            immediate = _action_evidence(obs, frames[i + 1], actions[-1 - len(result)], defeated)
        for creature in combat["creatures"]:
            key = creature["combat_id"]
            if creature["side"] == "Enemy" and creature["alive"] and key in defeated:
                defeated.remove(key)
                kill = 1
        # A spawn can also die before the next observation.
        for spawn in frames[i + 1]["transition"].get("enemy_summons") or ():
            if spawn["combat_id"] in defeated:
                defeated.remove(spawn["combat_id"])
                kill = 1
        if selected:
            boundary = kill, hp, remaining
            result.append(boundary if actions is None else (boundary, immediate))
    _require(len(result) == len(steps), "Out-of-order combat decisions")
    result.reverse()
    return result


class CombatTargets:
    """Check the compact turn evidence alongside V6's verified fight boundaries."""

    def __init__(self, case, fights):
        self.limit = case["steps"]
        self.fights = fights
        self.previous = None
        self.last_turn = None

    def labels(self, cursor, obs, evidence):
        if "combat" not in obs:
            _require(evidence is None, "Unexpected turn evidence")
            return -1, -1, -1
        _require(isinstance(evidence, list) and len(evidence) == 3
                 and all(type(v) is int for v in evidence), "Invalid turn evidence")
        kill, hp, remaining = evidence
        current = _number(obs["visible"]["current_hp"])
        maximum = _number(obs["visible"]["max_hp"])
        _require(kill in (0, 1) and 0 <= current <= maximum > 0 and 0 <= remaining < self.limit
                 and (hp > 0 if remaining else hp == self.fights[cursor][3]), "Invalid turn boundary")
        if self.previous and self.previous[0] == cursor:
            _, last_kill, last_hp, last_remaining = self.previous
            _require(remaining < last_remaining or
                     (remaining == last_remaining and hp == last_hp and kill <= last_kill),
                     "Inconsistent turn evidence")
        # Nested selectors deliberately omit the combat details. Compare
        # replayable turn numbers across intervening selectors and forced steps.
        if obs["decision"]["kind"] == "combat_action":
            turn = _number(obs["combat"]["turn"])
            if self.last_turn and self.last_turn[0] == cursor:
                _, previous, duration = self.last_turn
                _require((turn == previous and remaining == duration)
                         or (turn > previous and remaining < duration), "Inconsistent turn duration")
            self.last_turn = cursor, turn, remaining
        self.previous = cursor, kill, hp, remaining
        # Zero remaining turns means combat ended in this turn cycle. The
        # bounded scale keeps long fights distinct without a hard turn cap.
        return kill, max(0, current - hp) / maximum, remaining / (remaining + 4)
