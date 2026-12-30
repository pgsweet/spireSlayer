"""Exercise real map encoding on synthetic maps, without game or simulator input."""

from copy import deepcopy
import json
from unittest import TestCase
from unittest.mock import patch
from uuid import uuid4

import numpy as np

from live.advisor import Champion
from live.audit import decisions
from live.play import answer
from live.routes import RoutePlanner
from live.test_advisor import opening
from src.training import act_policy, linked_policy
from tests.test_act_map import frame_for, point
from tests.test_act_policy import visible
from tests.test_room_choices import rewards


def route_frame(*history, act=0, points=None):
    frame = visible(frame_for(*history, points=points))
    obs = frame["observation"]
    obs["run"]["act_index"] = act
    if act and not history:
        obs["run"]["act_floor"] = 1
    obs["visible"]["floor"] = obs["run"]["act_floor"]
    return frame


def packet(frame):
    return dict(request=str(uuid4()), frame=frame)


class RouteTests(TestCase):
    def setUp(self):
        self.champion = Champion(1, 1, 0, act_policy.policy(71, embeddings=True))
        self.planner = RoutePlanner(self.champion, seed=17)
        self.rng = np.random.default_rng(12)

    def test_whole_act_before_first_dispatch_then_follow_without_rerolling(self):
        for embeddings in (False, True):
            for act in range(3):
                with self.subTest(embeddings=embeddings, act=act):
                    model = act_policy.policy(12, embeddings=embeddings)
                    for param in model._parameters():
                        param.flags.writeable = False
                    champion = Champion(2, 3, 4, model)
                    planner = RoutePlanner(champion, seed=5)
                    history = []
                    for i in range(4):
                        frame = route_frame(*history, act=act)
                        original = deepcopy(frame)
                        response = answer(packet(frame), champion, self.rng, planner=planner)
                        self.assertEqual(set(response), {"request", "action_id", "label", "route"})
                        self.assertEqual(frame, original)
                        if i == 0:
                            planned = planner.steps
                            self.assertEqual(len(planned), 4)
                            self.assertEqual(planned[-1].room, "Boss")
                        self.assertEqual(planner.steps, planned[i:])
                        self.assertEqual(response["route"], [dict(col=s.col, row=s.row) for s in planned[i:]])
                        self.assertTrue(response["label"].endswith(
                            "\nPath  " + " ".join(str(s.col + 1) for s in planned[i:])))
                        key = response["action_id"]
                        self.assertIn(key, {a["action_id"] for a in frame["legal_actions"]})
                        self.assertEqual(key, f"choose_map:{planned[i].col}:{i+1}")
                        history.append(planned[i].col)
        self.assertEqual(self.rng.random(), np.random.default_rng(12).random())

    def test_forecast_uses_only_visible_graph_and_current_inventory(self):
        frame = route_frame()
        seen = []
        encode = act_policy.encode_act

        def observe(projected, **kwargs):
            seen.append(deepcopy(projected["observation"]))
            return encode(projected, **kwargs)

        with patch.object(act_policy, "encode_act", side_effect=observe):
            self.planner.choose(frame)
        self.assertEqual([o["run"]["act_floor"] for o in seen], [0, 2, 3, 4])
        for i, obs in enumerate(seen):
            self.assertEqual(obs["visible"], dict(seen[0]["visible"], floor=obs["run"]["act_floor"]))
            self.assertEqual(obs["map"]["visited"], [dict(row=s.row, col=s.col) for s in self.planner.steps[:i]])
            self.assertEqual(obs["map"]["points"], seen[0]["map"]["points"])

    def _use_hp_sensitive_policy(self):
        model = self.champion.model
        # One frozen synthetic neuron flips at 67.5 HP. No weight changes between offers.
        for param in model._parameters():
            param.fill(0)
        model._w1[0, linked_policy.INPUTS] = 100
        model._b1[0] = -67.5
        model._w2[act_policy.MAP, 0] = 1000

    def test_updated_inventory_can_change_a_later_fork_and_stale_actions_never_execute(self):
        self._use_hp_sensitive_policy()
        self.planner.choose(route_frame())
        self.assertEqual(self.planner.steps[1].col, 0)
        changed = route_frame(0)
        changed["observation"]["visible"]["current_hp"] -= 5
        self.assertEqual(self.planner.choose(changed)["action_id"], "choose_map:1:2")
        invalid = deepcopy(changed)
        invalid["legal_actions"].pop()
        for bad in (invalid, route_frame(0, 0, 0, 6)):
            result = answer(packet(bad), self.champion, self.rng, planner=self.planner)
            self.assertEqual(set(result), {"request", "error"})
        other = route_frame(2)
        self.assertIn(self.planner.choose(other)["action_id"], {"choose_map:1:2", "choose_map:2:2"})

    def test_real_map_return_rescores_even_if_inventory_matches_the_forecast(self):
        points = [point(0, 1, "Elite", 0, 1), point(0, 2, "Unknown", 6),
                  point(1, 2, "Shop", 6), point(6, 3, "Boss")]
        self.planner.choose(route_frame(points=points))
        projected = self.planner.steps[1:]
        frame = route_frame(0, points=points)
        with patch.object(act_policy, "encode_act", wraps=act_policy.encode_act) as encode:
            response = self.planner.choose(frame)
        self.assertEqual(encode.call_count, 2)
        self.assertIs(encode.call_args_list[0].args[0], frame)
        self.assertEqual(self.planner.steps, projected)
        self.assertNotIn("Replanned", response["label"])
        with patch.object(act_policy.Decision, "sample", side_effect=AssertionError("rerolled menu")):
            self.assertEqual(self.planner.choose(frame), response)

    def test_revised_suffix_and_elite_history_show_up_even_if_next_room_is_unchanged(self):
        points = [point(0, 1, "Elite", 0), point(0, 2, "Monster", 0, 1),
                  point(0, 3, "Elite", 6), point(1, 3, "RestSite", 6), point(6, 4, "Boss")]
        self._use_hp_sensitive_policy()
        initial = self.planner.choose(route_frame(points=points))
        self.assertEqual(initial["route"][2], dict(col=0, row=3))
        frame = route_frame(0, points=points)
        frame["observation"]["visible"]["current_hp"] = 65
        response = self.planner.choose(frame)
        self.assertEqual(response["action_id"], "choose_map:0:2")
        self.assertEqual(response["route"][1], dict(col=1, row=3))
        self.assertEqual(response["label"], "Replanned · Monster · 65 HP · 1 elite\nPath  1 2 7")
        self.assertEqual(self.planner.choose(frame), response)
        after = route_frame(0, 0, points=points)
        after["observation"]["visible"]["current_hp"] = 65
        self.assertNotIn("Replanned", self.planner.choose(after)["label"])

    def test_pause_reordering_inventory_changes_and_new_run(self):
        frame = route_frame()
        first = self.planner.choose(frame)
        frame["legal_actions"].reverse()
        frame["observation"]["map"]["points"].reverse()
        with patch.object(act_policy.Decision, "sample", side_effect=AssertionError("rerolled menu")):
            self.assertEqual(self.planner.choose(frame), first)
        # Refresh predictions at each changed inventory with the original draws.
        seed = self.planner._seed
        for key, value in (("gold", 20), ("potions", ["X"]), ("relics", ["A"]),
                           ("deck", [dict(model_id="BASH", upgrades=0)])):
            frame["observation"]["visible"][key] = value
            with patch.object(act_policy, "encode_act", wraps=act_policy.encode_act) as encode:
                self.planner.choose(frame)
                self.assertEqual(encode.call_count, 4)
            self.assertEqual(self.planner._seed, seed)
        response = answer(packet(visible(opening())), self.champion, self.rng, planner=self.planner)
        self.assertIn("action_id", response)
        self.assertEqual(self.planner.steps, ())

    def test_audit_shows_route_separately_from_a_cancelled_preview(self):
        p = packet(route_frame())
        reply = answer(p, self.champion, self.rng, planner=self.planner)
        row, = decisions([dict(p, event="offer"), dict(reply, event="preview"),
                          dict(event="pause", reason="Paused by player")])
        self.assertEqual(row["map_preview"], reply["label"])
        self.assertEqual(row["route"], reply["route"])
        self.assertEqual(row["preview"], reply["label"].splitlines()[0])
        self.assertIsNone(row["dispatched"])

    def test_audit_accepts_legacy_preview_and_rejects_invalid_forecasts(self):
        p = packet(route_frame(0))
        reply = answer(p, self.champion, self.rng, planner=self.planner)
        route = reply.pop("route")
        offer, preview = dict(p, event="offer"), dict(reply, event="preview")
        old, = decisions([offer, preview])
        self.assertNotIn("route", old)
        self.assertEqual(old["map_preview"], reply["label"])
        for bad in ([], route[:-1], route[1:], [dict(route[0], col=True), *route[1:]],
                    [dict(route[0], col=1-route[0]["col"]), *route[1:]],
                    [route[0], dict(col=6, row=3), route[-1]], route + route[-1:]):
            with self.subTest(route=bad), self.assertRaises(ValueError):
                list(decisions([offer, dict(preview, route=bad)]))
        with self.assertRaisesRegex(ValueError, "Unknown request"):
            list(decisions([offer, dict(preview, request=str(uuid4()), route=route)]))
        ordinary = answer(p, self.champion, self.rng)
        self.assertNotIn("route", ordinary)

    def test_variable_act_height_modified_map_and_distant_boss(self):
        for height in (16, 15, 17):
            points = [point(6, r, "Unknown", 6) for r in range(1, height-1)]
            points += [point(6, height-1, "RestSite", 0), point(0, height, "Boss")]
            frame = route_frame(act=1, points=points)
            response = self.planner.choose(frame)
            self.assertEqual(len(self.planner.steps), height)
            self.assertEqual(self.planner.steps[-1].col, 0)
            self.assertEqual(self.planner.steps[0].room, "Unknown")
            self.assertLess(len(json.dumps(response).encode()), 4096)
            p = packet(frame)
            reply = answer(p, self.champion, self.rng, planner=self.planner)
            row, = decisions([dict(p, event="offer"), dict(reply, event="preview")])
            self.assertEqual(row["route"][-1], dict(col=0, row=height))

    def test_nonmap_sampler_unchanged_and_champion_cannot_be_swapped(self):
        p = packet(visible(rewards()))
        self.assertEqual(answer(p, self.champion, self.rng, planner=self.planner),
                         answer(p, self.champion, np.random.default_rng(12)))
        other = Champion(2, 3, 4, act_policy.policy(12))
        result = answer(packet(route_frame()), other, self.rng, planner=self.planner)
        self.assertEqual(set(result), {"request", "error"})
