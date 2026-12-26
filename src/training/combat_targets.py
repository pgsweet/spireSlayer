"""Training-only turn outcomes from a completed, ledger-checked fight."""

from .act_one import _check_status, _pilot_view, _require
from .two_fights import _number


def turn_evidence(frames, steps):
    """Scan once backwards, including forced actions and nested selectors."""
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
        if i == steps[-1 - len(result)]:
            result.append((kill, hp, remaining))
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
