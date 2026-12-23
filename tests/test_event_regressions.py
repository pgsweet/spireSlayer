"""Offline checks for previously rejected headless events."""

from copy import deepcopy
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from src.training.act_menus import check_sphere_transition
from src.training.act_policy import MENU, encode_act, policy
from tests.check_act_pilot import BUILD, play
from tests.test_act_policy import visible
from tests.test_campaign import campaign
from tests.test_room_choices import action, menu


def sphere(tool="Select", remaining=3, fog=(1, 15, 120)):
    grid = dict(tool=tool, remaining=remaining, hidden=[i in fog for i in range(121)])
    labels = (enumerate(("Small", "Big")) if tool == "Select" else
              ((i, f"Cell.{i % 11}.{i // 11}") for i in fog))
    actions = []
    for index, name in labels:
        text = f"CRYSTAL_SPHERE.{name}"
        actions.append(action(f"choose_event:{index}:{text}", "choose_event",
                              option_index=index, is_proceed=False, text_key=text))
    event = dict(model_id="CRYSTAL_SPHERE", finished=False, sphere=grid)
    return visible(menu("event_choice", actions, event=event))


class CrystalSphereTests(TestCase):
    def test_policy_selects_tool_and_only_hidden_cells_in_stable_slots(self):
        for embeddings in (True, False):
            model = policy(19, embeddings=embeddings)
            for tool, slots in (("Select", [0, 1]), ("Small", [1, 15, 120]), ("Big", [1, 15, 120])):
                frame = sphere(tool)
                decision = encode_act(frame, model=model)
                self.assertEqual(np.flatnonzero(decision.mask).tolist(), [MENU + i for i in slots])
                keys = [a["action_id"] for a in frame["legal_actions"]]
                self.assertEqual([decision.slots[MENU + i] for i in slots], keys)
                self.assertIn(decision.sample(model, np.random.default_rng(42)), keys)
            base = encode_act(sphere("Small")).vector
            for changed in (sphere("Big"), sphere("Small", 2), sphere("Small", fog=(1, 15))):
                self.assertFalse(np.array_equal(base, encode_act(changed).vector))

    def test_reject_partial_menus_invalid_fog_and_hidden_item_data(self):
        for bad in (dict(remaining=True), dict(remaining=0), dict(remaining=7),
                    dict(tool="Unknown"), dict(hidden=[True]*120), dict(hidden=[1]*121),
                    dict(hidden=[False]*121), dict(items=["relic"])):
            frame = sphere()
            frame["observation"]["event"]["sphere"].update(bad)
            with self.assertRaises(ValueError):
                encode_act(frame)
        for tool in ("Select", "Big"):
            frame = sphere(tool)
            frame["legal_actions"].pop()
            with self.assertRaises(ValueError):
                encode_act(frame)
        frame = sphere("Small")
        frame["legal_actions"].append(sphere("Small", fog=(2,))["legal_actions"][0])
        with self.assertRaises(ValueError):
            encode_act(frame)

    def test_divinations_advance_once_per_click_and_must_finish(self):
        before = sphere()["observation"]["event"]
        selected = sphere("Big")["observation"]["event"]
        after = sphere(remaining=2, fog=(15, 120))["observation"]["event"]
        tool = sphere()["legal_actions"][1]
        cell = sphere("Big")["legal_actions"][0]
        check_sphere_transition(before, tool, selected)
        check_sphere_transition(selected, cell, after)
        for invalid in (before, selected, dict(), sphere(remaining=2)["observation"]["event"]):
            with self.assertRaises(ValueError):
                check_sphere_transition(selected, cell, invalid)
        with self.assertRaises(ValueError):
            check_sphere_transition(before, tool, after)
        end = deepcopy(selected)
        end["sphere"]["remaining"] = 1
        check_sphere_transition(end, cell, dict(model_id="CRYSTAL_SPHERE", finished=True))
        with self.assertRaises(ValueError):
            check_sphere_transition(end, cell, after)
        for option, count in (("UNCOVER_FUTURE", 3), ("PAYMENT_PLAN", 6)):
            pick = action("choice", "choose_event", text_key="CRYSTAL_SPHERE.pages.INITIAL.options." + option)
            event = sphere(remaining=count)["observation"]["event"]
            check_sphere_transition({}, pick, event)
            with self.assertRaises(ValueError):
                check_sphere_transition({}, pick, {})


class DenseVegetationTests(TestCase):
    def attempt(self, frames):
        steps = iter(frames)

        def call(method, params=None):
            if method == "hello":
                return dict(supported_subset="Ironclad A0 Act 1 pilot v2", game_build=BUILD,
                            server="sts2-native-sim-godot", protocol_version=1,
                            observation_schema_version=2, certifying=False,
                            methods=["hello", "run_reset", "run_step", "close"])
            return next(steps)

        with patch("tests.check_act_pilot.verify_decision"):
            return play(call, policy(0), "test", 42, network=0)

    def test_holdout_keeps_one_node_and_stops_at_death_or_boss(self):
        death = self.attempt(campaign(loss=0, event_fight=True))
        self.assertEqual((death["outcome"], death["fights"], death["points"]), ("death", 1, 0))
        clear = self.attempt(campaign(event_fight=True))
        self.assertEqual((clear["outcome"], clear["fights"], clear["points"]), ("boss_clear", 2, 4))
        self.assertEqual([r["point_type"] for r in clear["route"]], ["Unknown", "Boss"])

    def test_other_events_cannot_start_combat(self):
        frames = campaign(loss=0, event_fight=True)
        frames[3]["observation"]["event"]["model_id"] = "OTHER"
        with self.assertRaisesRegex(ValueError, "Unexpected combat entry"):
            self.attempt(frames)
