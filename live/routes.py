"""Plan visible map choices through the boss with a frozen campaign policy."""

from copy import deepcopy
from typing import NamedTuple

import numpy as np

from live.advisor import decode
from src.training import act_policy
from src.training.room_choices import _coord


class Step(NamedTuple):
    col: int
    row: int
    room: str


def _next_map(obs, point, points):
    """Advance map history only. Never assert an outcome for a projected room."""
    current = point["coord"]
    floor = current["row"] + 1
    actions = []
    for child in point["children"]:
        col, row = _coord(child)
        actions.append(dict(action_id=f"choose_map:{col}:{row}", kind="choose_map",
                            parameters=dict(col=col, row=row, point_type=points[col, row]["point_type"])))
    path = obs["map"]
    projected = dict(schema_version=2, terminal=False, victory=False,
                     run=dict(act_index=obs["run"]["act_index"], ascension=0, act_floor=floor),
                     visible=dict(obs["visible"], floor=floor),
                     map=dict(points=path["points"], boss=path["boss"], current=current,
                              visited=[*path["visited"], current]),
                     decision=dict(kind="map_choice", legal_actions=actions))
    return dict(terminated=False, victory=False, observation=projected, legal_actions=actions)


def _rollout(obs, decision, points, model, seed):
    steps = []
    while True:
        # Independent row draws let a new observation change the route without
        # re-rolling unchanged forks or consuming combat and reward randomness.
        row = len(obs["map"]["visited"]) + 1
        key = decision.sample(model, np.random.default_rng([seed, row]))
        action = next(a for a in obs["decision"]["legal_actions"] if a["action_id"] == key)
        point = points[_coord(action["parameters"])]
        steps.append(Step(*_coord(point["coord"]), point["point_type"]))
        if steps[-1].room == "Boss":
            return tuple(steps)
        # encode_map has already proved consecutive rows and a unique boss sink.
        frame = _next_map(obs, point, points)
        obs = frame["observation"]
        decision = act_policy.encode_act(frame, act_index=obs["run"]["act_index"],
                                         campaign=True, model=model)


class RoutePlanner:
    """One live session. The stored plan contains no native action IDs."""

    def __init__(self, champion, *, seed=None):
        self.champion = champion
        self._rng = np.random.default_rng(seed)
        self.reset()

    def reset(self):
        self._map = self._inventory = self._seed = None
        self._visited = self.steps = ()
        self._replanned = False

    def choose(self, frame):
        model = self.champion.model
        decision, labels, commands = decode(frame, model=model)
        obs = frame["observation"]
        if commands or obs["decision"]["kind"] != "map_choice":
            raise ValueError("Expected a verified native map")
        path = obs["map"]
        visible = obs["visible"]
        if visible["floor"] != obs["run"]["act_floor"]:
            raise ValueError("Map and inventory floors disagree")
        points = {_coord(p["coord"]): p for p in path["points"]}
        layout = {coord: (p["point_type"], frozenset(map(_coord, p["children"])))
                  for coord, p in points.items()}
        identity = obs["run"]["act_index"], path["boss"], layout
        inventory = {k: v for k, v in visible.items() if k != "floor"}
        visited = tuple(map(_coord, path["visited"]))
        advanced = len(visited) - len(self._visited)
        route = self._visited + tuple((s.col, s.row) for s in self.steps)
        same_map = identity == self._map
        continuing = same_map and advanced >= 0 and visited == route[:len(visited)]
        seed = self._seed if continuing else int(self._rng.integers(2**63))
        # Reuse only an identical preview (e.g. F8 resume). Even with unchanged
        # HP and inventory, score the real visited path at every new map stop.
        if continuing and advanced == 0 and inventory == self._inventory:
            steps, replanned = self.steps, self._replanned
        else:
            steps = _rollout(obs, decision, points, model, seed)
            replanned = same_map and advanced >= 0 and steps != self.steps[advanced:]

        # Only a member of the newly checked real menu can become a command.
        first = steps[0]
        key = next((a["action_id"] for a in frame["legal_actions"]
                    if _coord(a["parameters"]) == (first.col, first.row)), None)
        if key not in labels:
            raise ValueError("Planned destination unavailable")
        self._map, self._visited, self._inventory = identity, visited, deepcopy(inventory)
        self._seed, self.steps, self._replanned = seed, steps, replanned
        label = labels[key]
        if replanned:
            elites = sum(points[coord]["point_type"] == "Elite" for coord in visited)
            room = "Rest site" if first.room == "RestSite" else first.room
            label = (f"Replanned · {room} · {visible['current_hp']} HP · "
                     f"{elites} {'elite' if elites == 1 else 'elites'}")
        columns = " ".join(str(s.col + 1) for s in steps)
        return dict(action_id=key, label=f"{label}\nPath  {columns}",
                    route=[dict(col=s.col, row=s.row) for s in steps])
