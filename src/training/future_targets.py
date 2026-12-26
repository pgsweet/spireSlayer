"""Training labels from completed map routes and verified combat boundaries."""

from . import act_map
from .act_one import _require


class FutureTargets:
    """Replay in decision order. Forced fights can share a decision boundary."""

    def __init__(self, case, fights, decisions):
        acts = case["acts"]
        _require(isinstance(fights, list) and len(fights) == sum(a["fights"] for a in acts),
                 "Missing fight evidence")
        self.offsets = []
        self.lengths = []
        self.bosses = []
        self.ends = []
        position = 0
        for index, stage in enumerate(acts):
            route = stage["route"]
            self.offsets.append(position)
            self.lengths.append(len(route))
            boss = route[-1]["point_type"] == "Boss"
            if boss:
                self.bosses.append(position + len(route))
            prior = 0
            for _ in range(stage["fights"]):
                event = fights[len(self.ends)]
                _require(isinstance(event, list) and len(event) == 5 and all(type(v) is int for v in event),
                         "Invalid fight evidence")
                end, act, depth, hp, maximum = event
                _require(act == index and prior < depth <= len(route)
                         and route[depth - 1]["point_type"] in ("Monster", "Elite", "Unknown", "Boss")
                         and 0 <= end <= decisions and (not self.ends or end >= self.ends[-1][0])
                         and 0 <= hp <= maximum > 0, "Invalid fight boundary")
                if not hp or (boss and depth == len(route)):
                    _require(depth == len(route) and hp == stage["hp"]
                             and (index < len(acts) - 1 or (end == decisions and maximum == case["max_hp"])),
                             "Fight contradicts campaign ending")
                self.ends.append((end, position + depth, hp / maximum))
                prior = depth
            _require(not boss or prior == len(route), "Missing boss fight evidence")
            position += len(route)
        self.victory = case["outcome"] == "victory"
        self.completed = position - int(not self.victory)
        self.previous = self.cursor = 0

    def labels(self, row, index, obs, fight):
        # ActFloor includes the Ancient. Only visited map nodes count as
        # floors, so the first map in a later act shares its prior boss's depth.
        _require(isinstance(obs.get("visible"), dict), "Missing decision context")
        floor = obs["visible"].get("floor")
        reported = obs["run"].get("act_floor", floor)
        _require(type(floor) is int and type(reported) is int and reported == floor
                 and (floor == int(index > 0) or 2 <= floor <= self.lengths[index] + 1),
                 "Invalid decision floor")
        position = self.offsets[index] + max(0, floor - 1)
        while self.cursor < len(self.ends) and self.ends[self.cursor][0] <= row:
            self.cursor += 1
        _require(position >= self.previous and (not self.cursor or self.ends[self.cursor - 1][1] <= position),
                 "Out-of-order decision floor")
        self.previous = position
        hp = -1
        if self.cursor < len(self.ends):
            _, depth, hp = self.ends[self.cursor]
            _require(position <= depth and (fight is None or (position == depth and fight is (hp > 0))),
                     "Inconsistent next fight")
        else:
            _require(fight is None, "Missing next fight")

        # A current boss is already reached. Predict the next one, even for
        # post-boss rewards. No fourth boss exists in this campaign.
        boss = int(bool(self.bosses) and position < self.bosses[-1])
        if len(self.bosses) == 3 and position == self.bosses[-1]:
            boss = -1
        # A fatal room is never a completed floor. Winning before the entire
        # five-floor window elapses censors the label instead of recording loss.
        remaining = max(0, self.completed - position)
        survived = -1 if self.victory and remaining < 5 else int(remaining >= 5)
        # Keep V6's 48-room scale and bound the label on longer campaigns.
        return hp, boss, survived, min(1.0, remaining / (3 * act_map._ROWS))
