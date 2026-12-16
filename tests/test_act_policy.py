"""Act pilot policy and terminal boundaries. No native game or checkpoint required."""

from copy import deepcopy
from itertools import combinations
import unittest
from unittest.mock import patch

import numpy as np

from src.training import act_policy as act, linked_policy as linked
from src.training.policy import NeuralPolicy
from tests.check_act_pilot import BUILD, play
from tests.test_act_map import frame_for, point
from tests.test_act_menus import rest, shop
from tests.test_linked_policy import combat_frame
from tests.test_room_choices import action, menu


def visible(frame):
    obs = frame["observation"]
    obs["visible"] = dict(boss="A", current_hp=70, max_hp=80, gold=99, floor=0,
                          deck=[dict(model_id="BASH", upgrades=1)], relics=["BURNING_BLOOD"],
                          potions=[None] * 3)
    if "map" in obs:
        obs["map"]["boss"] = "A"
    return frame


class PolicyTests(unittest.TestCase):
    def test_warm_start_preserves_combat_without_sharing_weights(self):
        parent = NeuralPolicy(linked.INPUTS, linked.ACTIONS, seed=53)
        model = act.policy(11, parent)
        frame = visible(combat_frame())
        old = linked.encode_linked(frame)
        new = act.encode_act(frame)
        np.testing.assert_array_equal(new.vector[:linked.INPUTS], old.vector)
        probs = model.probabilities(new.vector, new.mask)
        np.testing.assert_allclose(probs[:linked.ACTIONS], parent.probabilities(old.vector, old.mask))
        self.assertFalse(probs[linked.ACTIONS:].any())
        for x, y in zip(model._parameters(), parent._parameters()):
            self.assertFalse(np.shares_memory(x, y))

    def test_network_can_pick_either_path_without_hidden_features(self):
        frame = visible(frame_for(0))
        choice = act.encode_act(frame)
        model = act.policy(3)
        for i in (0, 1):
            model._b2.fill(0)
            model._b2[act.MAP + i] = 1000
            self.assertEqual(choice.sample(model, np.random.default_rng(0)), f"choose_map:{i}:2")
        frame["scoring_features"] = {"enemy_points": 99}
        frame["observation"]["run"].update(seed="secret", rng_counters={"x": 1})
        np.testing.assert_array_equal(choice.vector, act.encode_act(frame).vector)
        frame["observation"]["visible"]["current_hp"] -= 1
        self.assertFalse(np.array_equal(choice.vector, act.encode_act(frame).vector))

    def test_menus_random_target_and_potion_identity(self):
        for make in (shop, rest):
            frame = visible(make())
            choice = act.encode_act(frame)
            self.assertEqual(choice.mask.sum(), len(frame["legal_actions"]))
            self.assertTrue(all(i >= act.MENU for i in np.flatnonzero(choice.mask)))
        frame = visible(combat_frame())
        obs = frame["observation"]
        obs["combat"]["piles"][0]["cards"][1].update(target_type="RandomEnemy", model_id="NEW")
        obs["visible"]["potions"][1] = "P"
        frame["legal_actions"].append(action("drink", "use_potion", slot=1, model_id="P", target_id=3))
        self.assertIn("drink", act.encode_act(frame).slots)
        obs["visible"]["potions"][1] = "OTHER"
        with self.assertRaises(ValueError):
            act.encode_act(frame)

    def test_multi_select_requires_all_combinations(self):
        options = [dict(option_id=str(i), model_id=f"CARD_{i}") for i in range(8)]
        actions = [action(f"choose_cards:q:{i}+{j}", "choose_cards", choice_id="q", option_ids=[i, j])
                   for i, j in combinations("01234567", 2)]
        choice = dict(choice_id="q", kind="choose_cards", min_select=2, max_select=2, options=options)
        frame = visible(menu("card_choice", actions, outstanding_choice=choice))
        self.assertEqual(act.encode_act(frame).mask.sum(), 28)
        actions.pop()
        with self.assertRaises(ValueError):
            act.encode_act(frame)

    def test_custom_skip_and_potion_take(self):
        item = dict(selected=False, implementation="PotionReward", kind="potion", model_id="P")
        offer = dict(can_skip=True, rewards=[dict(reward_index=0, reward=item, children=[])])
        actions = [action("choose_custom_reward:0:-1:0:potion:P", "choose_custom_reward",
                          reward_index=0, child_index=-1, option_index=0, reward_kind="potion", model_id="P"),
                   action("skip_custom_rewards", "skip_custom_rewards")]
        frame = visible(menu("custom_reward_choice", actions, outstanding_rewards=offer))
        self.assertEqual(act.encode_act(frame).mask.sum(), 2)
        offer["can_skip"] = False
        with self.assertRaises(ValueError):
            act.encode_act(frame)


def boss_trace(*, loss=False):
    start = visible(frame_for(points=[point(3, 1, "Boss")]))
    battle = visible(combat_frame())
    battle["legal_actions"][:] = [action("end", "end_turn")]
    battle["observation"]["combat"]["playable_targets"] = [None] * 3
    end = deepcopy(battle)
    enemies = end["observation"]["combat"]["creatures"]
    end["enemy_outcomes"] = [dict(combat_id=e["combat_id"], model_id=e["model_id"],
                                   outcome="alive" if loss else "defeated") for e in enemies[1:]]
    if loss:
        enemies[0].update(alive=False, hp=0)
        end["legal_actions"].clear()
        end["terminated"] = end["observation"]["terminal"] = True
        end["observation"]["decision"]["kind"] = "terminal"
    else:
        del enemies[1:]
        end["legal_actions"][:] = [action("generate_room_rewards", "generate_room_rewards")]
    frames = [start, battle, end]
    for i, frame in enumerate(frames):
        frame["state_hash"] = str(i)
        frame["observation"]["game_build"] = BUILD
        frame["observation"]["run"].update(seed="test", rng_counters={"x": i})
        frame["scoring_features"] = dict(character="IRONCLAD", act_index=0, map_col=3, map_row=1,
                                         act_floor=2, current_hp=0 if loss and i == 2 else 70)
        if i:
            previous = frames[i - 1]["legal_actions"][0]
            frame["transition"] = dict(kind=previous["kind"], action_id=previous["action_id"], history_length=i)
        else:
            frame["transition"] = dict(kind="run_reset", replayed_actions=0)
    return frames


def with_neow(frames):
    frames = deepcopy(frames)
    option = dict(option_index=0, text_key="NEOW.pages.INITIAL.options.TEST", is_proceed=False)
    first = visible(menu("event_choice", [action("choose_event:0:" + option["text_key"], "choose_event", **option)],
                         event=dict(model_id="NEOW", options=[dict(option, locked=False, chosen=False)], finished=False)))
    leave = visible(menu("event_complete", [action("leave_event", "leave_event")],
                         event=dict(model_id="NEOW", options=[], finished=True)))
    for i, frame in enumerate((first, leave)):
        frame["state_hash"] = f"opening-{i}"
        frame["scoring_features"] = frames[0]["scoring_features"]
        frame["observation"]["game_build"] = BUILD
        frame["observation"]["run"] = frames[0]["observation"]["run"].copy()
    first["transition"] = frames[0]["transition"]
    leave["transition"] = dict(action_id=first["legal_actions"][0]["action_id"], kind="choose_event",
                               history_length=1)
    frames[0]["transition"] = dict(action_id="leave_event", kind="leave_event", history_length=0)
    for frame in frames:
        frame["transition"]["history_length"] += 2
    return [first, leave, *frames]


class PilotTests(unittest.TestCase):
    def attempt(self, frames, limit=10):
        steps = iter(with_neow(frames))
        self.calls = []

        def call(method, params=None):
            if method == "hello":
                return dict(supported_subset="Ironclad A0 Act 1 pilot v1", game_build=BUILD,
                            server="sts2-native-sim-godot", protocol_version=1,
                            observation_schema_version=2, certifying=False,
                            methods=["hello", "run_reset", "run_step", "close"])
            self.calls.append(params.get("action_id"))
            return next(steps)

        with patch("tests.check_act_pilot.verify_decision"):
            return play(call, act.policy(0), "test", 42, limit=limit + 2)

    def test_boss_stops_before_reward_even_without_terminal_flag(self):
        for loss in (False, True):
            result = self.attempt(boss_trace(loss=loss))
            self.assertEqual(result["outcome"], "death" if loss else "boss_clear")
            self.assertEqual(result["points"], 0 if loss else 2)
            self.assertEqual(result["opening"], "TEST")
            self.assertEqual(self.calls, [None, "choose_event:0:NEOW.pages.INITIAL.options.TEST",
                                          "leave_event", "choose_map:3:1", "end"])

    def test_wrong_room_missing_evidence_and_limit_are_not_losses(self):
        with self.assertRaisesRegex(ValueError, "budget"):
            self.attempt(boss_trace(), limit=1)
        frames = boss_trace()
        frames[1]["scoring_features"]["map_col"] = 0
        with self.assertRaisesRegex(ValueError, "Wrong room"):
            self.attempt(frames)
        frames = boss_trace(loss=True)
        frames[-1]["enemy_outcomes"].pop()
        with self.assertRaisesRegex(ValueError, "Incomplete enemy"):
            self.attempt(frames)

    def test_only_verified_noncombat_death_ends_run(self):
        start, _, terminal = boss_trace(loss=True)
        path = start["observation"]["map"]
        path["points"] = [point(3, 1, "Unknown", 3), point(3, 2, "Boss")]
        start["legal_actions"][0]["parameters"]["point_type"] = "Unknown"
        terminal["transition"] = dict(kind="choose_map", action_id="choose_map:3:1", history_length=1)
        terminal.pop("enemy_outcomes")
        terminal["observation"].pop("combat")
        terminal["observation"]["decision"]["kind"] = "run_terminal"
        terminal["scoring_features"]["current_hp"] = 0
        self.assertEqual(self.attempt([start, terminal])["outcome"], "death")
        terminal["scoring_features"]["current_hp"] = 1
        with self.assertRaises(ValueError):
            self.attempt([start, terminal])
