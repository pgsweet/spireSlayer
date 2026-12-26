"""Visible map decisions, indexed by absolute destination column."""

from functools import lru_cache

import numpy as np

from .act_one import _decision, _require, _same_json
from .room_choices import _coord


ACTIONS = 7
_ROWS = 16
_ROOMS = ("Monster", "Unknown", "RestSite", "Elite", "Treasure", "Shop", "Boss")
_WIDTH = len(_ROOMS) + ACTIONS + 2
INPUTS = _ROWS * ACTIONS * _WIDTH + ACTIONS


def max_rows(act_index):
    """The fixed policy grid can have a single boss destination just past its final row."""
    return _ROWS + int(act_index in (1, 2))


def _layout(points):
    # Check types before looking up a layout. True and 1 compare equal in tuple keys.
    _require(isinstance(points, list) and 0 < len(points) <= _ROWS * ACTIONS + 1, "Invalid map size")
    layout = []
    for point in points:
        kind, children = point["point_type"], point["children"]
        _require(type(kind) is str and isinstance(children, list) and len(children) <= ACTIONS,
                 "Invalid map point or children")
        layout.append((_coord(point["coord"]), kind, tuple(map(_coord, children))))
    return tuple(layout)


@lru_cache(maxsize=32)
def _graph(layout, act_index=0):
    """Cache the checked topology and static features only, never a route or legal menu."""
    rooms, edges = {}, {}
    limit = max_rows(act_index)
    for node, kind, children in layout:
        col, row = node
        _require(0 <= col < ACTIONS and 1 <= row <= limit and node not in rooms
                 and kind in _ROOMS and (row <= _ROWS or kind == "Boss"),
                 "Invalid or duplicate map point")
        rooms[node] = kind
        edges[node] = frozenset(children)
        _require(len(edges[node]) == len(children), "Duplicate map edge")

    bosses = [node for node, kind in rooms.items() if kind == "Boss"]
    _require(len(bosses) == 1, "Expected a single boss")
    boss = bosses[0]
    incoming = set()
    for (col, row), children in edges.items():
        _require(bool(children) == ((col, row) != boss), "Only the boss may end a path")
        for child in children:
            _require(child in rooms and child[1] == row + 1
                     and (child == boss or abs(child[0] - col) <= 1), "Invalid map edge")
            incoming.add(child)

    # With strictly consecutive rows and a single sink, this also proves that
    # every point is reachable from a start and every path ends at the boss.
    starts = {node for node in rooms if node[1] == 1}
    _require(incoming == rooms.keys() - starts, "Unreachable map point")
    vector = np.zeros(INPUTS, dtype=np.float32)
    cells = vector[:-ACTIONS].reshape(_ROWS, ACTIONS, _WIDTH)
    for (col, row), kind in rooms.items():
        # A row-17 boss is the sole sink. Its column is encoded by the
        # outgoing edge in every row-16 cell and, on entry, the legal mask.
        if row > _ROWS:
            continue
        cell = cells[row - 1, col]
        cell[_ROOMS.index(kind)] = 1
        for destination, _ in edges[col, row]:
            cell[len(_ROOMS) + destination] = 1
    vector.flags.writeable = False
    return rooms, edges, starts, vector


def _history(path, floor, edges, starts):
    visited = path["visited"]
    _require(isinstance(visited, list) and len(visited) <= _ROWS, "Invalid visited path")
    choices = starts
    current = None
    seen = set()
    for entry in visited:
        current = _coord(entry)
        _require(current in choices, "Disconnected map history")
        seen.add(current)
        choices = edges[current]
    reported = path.get("current")
    _require(choices and current == (None if reported is None else _coord(reported))
             and type(floor) is int and floor == (0 if current is None else current[1] + 1),
             "Unexpected current point or floor")
    return seen, current, choices


def encode_map(frame: dict, *, act_index=0) -> tuple[np.ndarray, tuple[str | None, ...]]:
    """Return a flat float32 vector and seven legal IDs or None, columns 0..6.

    Row-major cells (rows 1..16) contain room one-hot, outgoing columns,
    visited and current. Empty cells are zero. Seven legal column bits follow.
    """
    try:
        legal = _decision(frame, act_index=act_index)
        obs = frame["observation"]
        _require(obs["decision"]["kind"] == "map_choice" and not obs["terminal"]
                 and obs["run"]["act_index"] == act_index, "Expected a current act map choice")
        path = obs["map"]
        rooms, edges, starts, template = _graph(_layout(path["points"]), act_index)
        floor = obs["run"]["act_floor"]
        if act_index and not path["visited"]:
            _require(type(floor) is int and floor == 1, "Expected the Ancient floor")
            floor = 0
        seen, current, choices = _history(path, floor, edges, starts)

        slots = [None] * ACTIONS
        _require(len(legal) == len(choices), "Incomplete or extra map choices")
        for col, row in choices:
            key = f"choose_map:{col}:{row}"
            item = legal[key]
            expected = dict(col=col, row=row, point_type=rooms[col, row])
            _require(item["kind"] == "choose_map" and _same_json(item["parameters"], expected),
                     "Mismatched map action")
            slots[col] = key

        vector = template.copy()
        cells = vector[:-ACTIONS].reshape(_ROWS, ACTIONS, _WIDTH)
        for col, row in seen:
            cells[row - 1, col, -2:] = True, (col, row) == current
        vector[-ACTIONS:] = [key is not None for key in slots]
        return vector, tuple(slots)
    except (KeyError, TypeError, AttributeError) as exc:
        raise ValueError("Malformed or unsupported map decision") from exc
