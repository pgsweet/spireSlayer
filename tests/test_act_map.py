"""Synthetic Act 1 map observations only."""

from copy import deepcopy
import unittest

import numpy as np

from src.training.act_map import ACTIONS, INPUTS, encode_map
from tests.test_room_choices import action, menu


def coord(col, row):
    return dict(col=col, row=row)


def point(col, row, kind, *children):
    return dict(coord=coord(col, row), point_type=kind,
                children=[coord(child, row + 1) for child in children])


def frame_for(*visited, points=None):
    if points is None:
        points = [
            point(0, 1, "Monster", 0, 1), point(2, 1, "Monster", 1, 2),
            point(0, 2, "Shop", 0), point(1, 2, "Unknown", 0, 1),
            point(2, 2, "Elite", 1), point(0, 3, "Treasure", 6),
            point(1, 3, "RestSite", 6), point(6, 4, "Boss"),
        ]
    history = [coord(col, row) for row, col in enumerate(visited, 1)]
    current = history[-1] if history else None
    choices = (next(p for p in points if p["coord"] == current)["children"] if history else
               [p["coord"] for p in points if p["coord"]["row"] == 1])
    actions = [action("choose_map:{col}:{row}".format(**p["coord"]), "choose_map",
                      **p["coord"], point_type=p["point_type"]) for p in points if p["coord"] in choices]
    frame = menu("map_choice", actions, map=dict(points=points, visited=history, current=current))
    frame["observation"]["run"].update(act_floor=len(history) + 1 if history else 0)
    return frame


class ActMapTests(unittest.TestCase):
    def test_opening_layout_and_absolute_start_columns(self):
        frame = frame_for()
        before = deepcopy(frame)
        vector, slots = encode_map(frame)
        self.assertEqual(frame, before)
        self.assertEqual((ACTIONS, INPUTS), (7, 16 * 7 * 16 + 7))
        self.assertEqual((vector.dtype, vector.shape), (np.float32, (INPUTS,)))
        self.assertEqual(slots, ("choose_map:0:1", None, "choose_map:2:1", None, None, None, None))
        np.testing.assert_array_equal(vector[-7:], [1, 0, 1, 0, 0, 0, 0])
        cells = vector[:-7].reshape(16, 7, 16)
        np.testing.assert_array_equal(cells[:, :, :7].sum(axis=(0, 1)), [2, 1, 1, 1, 1, 1, 1])
        np.testing.assert_array_equal(cells[0, 0, 7:14], [1, 1, 0, 0, 0, 0, 0])
        self.assertFalse(cells[:, :, 14:].any())
        self.assertFalse(cells[4:].any())
        self.assertFalse(cells[0, 1].any())
        del frame["observation"]["map"]["current"]  # Native null properties may be omitted.
        np.testing.assert_array_equal(encode_map(frame)[0], vector)

    def test_map_return_keeps_all_choices_and_marks_only_the_actual_route(self):
        for history, cols in (((0,), [0, 1]), ((2,), [1, 2]), ((0, 1), [0, 1]), ((0, 0, 0), [6])):
            vector, slots = encode_map(frame_for(*history))
            row = len(history) + 1
            self.assertEqual([s for s in slots if s], [f"choose_map:{c}:{row}" for c in cols])
            self.assertEqual(np.flatnonzero(vector[-7:]).tolist(), cols)
            cells = vector[:-7].reshape(16, 7, 16)
            self.assertEqual(np.argwhere(cells[:, :, 14]).tolist(), [[r, c] for r, c in enumerate(history)])
            self.assertEqual(np.argwhere(cells[:, :, 15]).tolist(), [[len(history) - 1, history[-1]]])

    def test_all_seven_starts_including_shop_must_be_offered(self):
        points = [point(col, 1, "Shop" if col == 3 else "Monster", 3) for col in range(7)]
        frame = frame_for(points=[*points, point(3, 2, "Boss")])
        vector, slots = encode_map(frame)
        self.assertEqual(slots, tuple(f"choose_map:{col}:1" for col in range(7)))
        np.testing.assert_array_equal(vector[-7:], np.ones(7))
        frame["legal_actions"].pop(3)
        with self.assertRaises(ValueError):
            encode_map(frame)

    def test_sixteenth_row_and_distant_boss(self):
        points = [point(6, r, "Monster", 6) for r in range(1, 15)]
        points += [point(6, 15, "RestSite", 0), point(0, 16, "Boss")]
        vector, slots = encode_map(frame_for(*([6] * 15), points=points))
        self.assertEqual(slots, ("choose_map:0:16",) + (None,) * 6)
        cells = vector[:-7].reshape(16, 7, 16)
        self.assertEqual(cells[14, 6, 7], 1)
        self.assertEqual(cells[15, 0, 6], 1)

    def test_later_act_seventeenth_row_is_only_a_single_forced_boss(self):
        points = [point(6, r, "Monster", 6) for r in range(1, 16)]
        points += [point(6, 16, "RestSite", 3), point(3, 17, "Boss")]
        for index in (1, 2):
            frame = frame_for(*([6] * 16), points=points)
            frame["observation"]["run"]["act_index"] = index
            vector, slots = encode_map(frame, act_index=index)
            self.assertEqual(slots, (None,) * 3 + ("choose_map:3:17",) + (None,) * 3)
            self.assertEqual(vector.shape, (16 * 7 * 16 + 7,))
            cells = vector[:-7].reshape(16, 7, 16)
            self.assertEqual(np.flatnonzero(cells[15, 6]).tolist(), [2, 10, 14, 15])
            self.assertEqual(np.flatnonzero(vector[-7:]).tolist(), [3])
            frame["legal_actions"][0]["parameters"]["point_type"] = "Monster"
            with self.assertRaises(ValueError):
                encode_map(frame, act_index=index)
        # Reusing the same cached layout cannot broaden Act 1.
        with self.assertRaises(ValueError):
            encode_map(frame_for(points=points))
        for invalid in ([*points, points[-1]], [*points, point(4, 17, "Boss")],
                        [*points[:-1], point(3, 17, "Monster", 3), point(3, 18, "Boss")],
                        [*points[:-2], point(6, 16, "Monster", 4), points[-1]]):
            frame = frame_for(points=invalid)
            frame["observation"]["run"].update(act_index=1, act_floor=1)
            with self.assertRaises(ValueError):
                encode_map(frame, act_index=1)

    def test_order_and_private_data_do_not_change_input_but_future_edges_do(self):
        frame = frame_for(0)
        vector, slots = encode_map(frame)
        obs = frame["observation"]
        obs["run"].update(seed="other", rng_counters={"map": 1}, deck=["A"], gold=100)
        obs.update(inventory={"relics": ["X"]}, hidden="private")
        frame.update(scoring_features={"hp": 12}, state_hash="other")
        frame["legal_actions"].reverse()
        points = obs["map"]["points"]
        points.reverse()
        for p in points:
            p["children"].reverse()
        other, actions = encode_map(frame)
        np.testing.assert_array_equal(other, vector)
        self.assertEqual(actions, slots)
        next(p for p in points if p["point_type"] == "Unknown")["children"].remove(coord(0, 3))
        expected = vector.copy()
        expected[:-7].reshape(16, 7, 16)[1, 1, 7] = 0
        self.assertEqual(np.count_nonzero(expected != vector), 1)
        np.testing.assert_array_equal(encode_map(frame)[0], expected)

    def test_exact_menu_at_start_and_after_return(self):
        for history in ((), (0,)):
            for issue in ("missing", "extra", "duplicate", "id", "kind", "type", "bool", "copies"):
                frame = frame_for(*history)
                actions = frame["legal_actions"]
                if issue == "missing":
                    actions.pop(0)
                elif issue == "extra":
                    actions.append(action("choose_map:6:4", "choose_map", col=6, row=4, point_type="Boss"))
                elif issue == "duplicate":
                    actions.append(actions[0])
                elif issue == "id":
                    actions[0]["action_id"] = "choose_map:0:9"
                elif issue == "kind":
                    actions[0]["kind"] = "end_turn"
                elif issue == "type":
                    actions[0]["parameters"]["point_type"] = "Elite"
                elif issue == "bool":
                    actions[0]["parameters"]["col"] = False
                else:
                    frame["legal_actions"] = actions[1:]
                with self.subTest(history=history, issue=issue), self.assertRaises(ValueError):
                    encode_map(frame)

    def test_invalid_graph_even_off_the_current_path(self):
        for change in (
            lambda p: p.clear(), lambda p: p.append(p[0]), lambda p: p.pop(),
            lambda p: p[5].update(point_type="Boss"), lambda p: p[4].update(point_type="Event"),
            lambda p: p[4].update(children=[]), lambda p: p[4].update(children=None),
            lambda p: p[4]["children"].append(coord(1, 3)),
            lambda p: p[4]["children"].append(coord(2, 3)),
            lambda p: p[4]["children"].append(coord(0, 3)),
            lambda p: p[4]["children"].append(coord(6, 4)),
            lambda p: p[-1]["children"].append(coord(0, 1)),
            lambda p: p.append(point(3, 3, "Monster", 6)),
            lambda p: p[5]["coord"].update(col=False),
            lambda p: p[0]["coord"].update(row=0), lambda p: p[-1]["coord"].update(row=17),
            lambda p: p[0]["coord"].update(col=-1), lambda p: p[-1]["coord"].update(col=7),
        ):
            frame = frame_for(0)
            change(frame["observation"]["map"]["points"])
            with self.subTest(points=frame["observation"]["map"]["points"]), self.assertRaises(ValueError):
                encode_map(frame)

    def test_invalid_history_floor_and_decision(self):
        for change in (
            lambda o: o["map"].update(current=None),
            lambda o: o["map"].update(current=coord(1, 2)),
            lambda o: o["map"].update(visited=[coord(2, 1), coord(0, 2)]),
            lambda o: o["map"].update(visited=[coord(0, 2)]),
            lambda o: o["map"].update(visited=[coord(0, 1)] * 2 + [coord(0, 2)]),
            lambda o: o["map"].update(visited=None),
            lambda o: o["run"].update(act_floor=2), lambda o: o["run"].update(act_floor=3.0),
            lambda o: o["run"].pop("act_index"), lambda o: o["decision"].update(kind="event_choice"),
            lambda o: o.update(outstanding_choice={}),
        ):
            frame = frame_for(0, 0)
            change(frame["observation"])
            with self.subTest(history=frame["observation"]["map"]["visited"]), self.assertRaises(ValueError):
                encode_map(frame)
        with self.assertRaises(ValueError):
            encode_map(frame_for(0, 0, 0, 6))
