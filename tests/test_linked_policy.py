"""Synthetic linked menus, independent of the game and the worker."""

import unittest
from copy import deepcopy
from unittest.mock import patch

import numpy as np

from src.training.linked_policy import ACTIONS, END_TURN, INPUTS, OFFER, SKIP, STRIDE, encode_linked
from src.training.policy import NeuralPolicy
from tests.linked_diagnostic import collect
from tests.test_linked_diagnostic import worker
from tests.test_room_choices import action, menu
from tests.test_two_fights import trace


def combat_frame():
    player = dict(combat_id=0, side="Player", model_id="IRONCLAD", alive=True,
                  hp=70, max_hp=80, block=0, powers=[])
    foe = dict(player, combat_id=8, side="Enemy", model_id="NIBBIT", hp=25, max_hp=43,
               next_move=dict(intents=[dict(intent_type="Attack", damage=12, repeats=1)]))
    card = dict(net_id=17, instance_id="a", model_id="STRIKE_IRONCLAD", target_type="AnyEnemy",
                energy_cost=1, costs_x=False, upgrades=0)
    hand = [card, dict(card, net_id=5, instance_id="b", model_id="DEFEND_IRONCLAD", target_type="Self"),
            dict(card, net_id=0, instance_id="c")]
    combat = dict(phase="Play", turn=2, energy=2, max_energy=3, playable_targets=[[3, 8], [], None],
                  creatures=[player, foe, dict(foe, combat_id=3, hp=7)],
                  piles=[dict(name="Hand", cards=hand), dict(name="Draw", cards=[])])
    actions = [action("right", "play_card", instance_id="a", card_id=17, target_id=3),
               action("block", "play_card", instance_id="b", card_id=5, target_id=None),
               action("left", "play_card", instance_id="a", card_id=17, target_id=8),
               action("end", "end_turn")]
    frame = menu("combat_action", actions, combat=combat)
    frame["observation"]["run"]["gold"] = 99
    return frame


def reward_frame():
    frame = trace()[4]
    obs = frame["observation"]
    obs["run"]["deck"] = ["BASH", "STRIKE_IRONCLAD"]
    options = obs["room_rewards"]["rewards"][1]["options"]
    for i, name in enumerate(("SETUP_STRIKE", "BLOOD_WALL")):
        options[i]["model_id"] = name
        item = frame["legal_actions"][i]
        item["parameters"]["model_id"] = name
        item["action_id"] = f"choose_room_reward:1:card:{i}:{name}"
    return frame


class LinkedPolicyTests(unittest.TestCase):
    def test_current_enemy_order_not_native_ids_or_menu_order(self):
        frame = combat_frame()
        result = encode_linked(frame)
        self.assertEqual(result.vector.shape, (INPUTS,))
        self.assertEqual(np.flatnonzero(result.mask).tolist(), [1, 2, STRIDE, END_TURN])
        self.assertEqual(result.action_ids[1:3], ("left", "right"))
        self.assertEqual(result.action_ids[STRIDE], "block")
        self.assertEqual(result.action_ids[END_TURN], "end")
        frame["legal_actions"].reverse()
        self.assertEqual(encode_linked(frame).action_ids, result.action_ids)
        enemies = frame["observation"]["combat"]["creatures"]
        enemies[1], enemies[2] = enemies[2], enemies[1]
        swapped = encode_linked(frame)
        self.assertEqual(swapped.action_ids[1:3], ("right", "left"))
        self.assertFalse(np.array_equal(result.vector, swapped.vector))

    def test_reject_missing_duplicate_stale_and_unsupported_play(self):
        for issue in ("missing", "duplicate", "stale", "boolean", "dead", "unknown", "unplayable",
                      "extra", "no_end", "no_targets", "wrong_kind", "missing_enemy"):
            frame = combat_frame()
            actions = frame["legal_actions"]
            combat = frame["observation"]["combat"]
            if issue == "missing":
                actions.pop(0)
            elif issue == "duplicate":
                actions.append(dict(actions[0], action_id="other"))
            elif issue == "stale":
                actions[0]["parameters"]["instance_id"] = "c"
            elif issue == "boolean":
                actions[0]["parameters"]["target_id"] = True
            elif issue == "dead":
                combat["creatures"][2].update(hp=0, alive=False)
            elif issue == "unknown":
                combat["piles"][0]["cards"][2]["model_id"] = "OTHER"
            elif issue == "unplayable":
                combat["playable_targets"][0] = None
            elif issue == "extra":
                actions.append(action("potion", "use_potion"))
            elif issue == "no_end":
                actions.pop()
            elif issue == "no_targets":
                del combat["playable_targets"]
            elif issue == "wrong_kind":
                combat["playable_targets"][1] = [3]
            else:
                combat["playable_targets"][0] = [3, 9]
            with self.subTest(issue=issue), self.assertRaises(ValueError):
                encode_linked(frame)

    def test_visible_data_not_hidden_state_or_scoring(self):
        frame = combat_frame()
        before = encode_linked(frame)
        frame.update(scoring_features={"secret": 55}, state_hash="other")
        obs = frame["observation"]
        obs["run"].update(seed="other", rng_counters={"shuffle": 999})
        obs["combat"]["piles"][1]["cards"].append({"model_id": "BASH"})
        obs["combat"]["piles"][0]["cards"][0]["instance_id"] = "new"
        for a in frame["legal_actions"]:
            if a["parameters"].get("instance_id") == "a":
                a["parameters"]["instance_id"] = "new"
        np.testing.assert_array_equal(before.vector, encode_linked(frame).vector)
        obs["combat"]["creatures"][0]["powers"] = [dict(model_id="SETUP_STRIKE_POWER", amount=3)]
        self.assertFalse(np.array_equal(before.vector, encode_linked(frame).vector))

    def test_reward_has_only_offers_and_explicit_skip(self):
        frame = reward_frame()
        result = encode_linked(frame)
        self.assertEqual(np.flatnonzero(result.mask).tolist(), [OFFER, OFFER + 1, SKIP])
        self.assertEqual(result.action_ids[SKIP], "choose_room_reward:1:skip")
        self.assertNotIn("leave_room_rewards", result.action_ids)
        frame["observation"]["room_rewards"]["rewards"][1]["options"][0]["upgrades"] = 1
        self.assertFalse(np.array_equal(result.vector, encode_linked(frame).vector))
        frame["legal_actions"].pop(2)
        with self.assertRaises(ValueError):
            encode_linked(frame)

    def test_one_frozen_network_can_select_every_target_offer_and_skip(self):
        policy = NeuralPolicy(INPUTS, ACTIONS, seed=0)
        for frame in (combat_frame(), reward_frame()):
            decision = encode_linked(frame)
            for index in np.flatnonzero(decision.mask):
                probs = np.zeros(ACTIONS)
                probs[index] = 1
                with patch.object(policy, "probabilities", return_value=probs):
                    self.assertEqual(decision.sample(policy, np.random.default_rng(2)),
                                     decision.action_ids[index])

    def test_no_override_or_uniform_fallback_on_invalid_decision(self):
        for options, limit in ((dict(network=0, card=1), 0), (dict(network=-1), 0),
                               (dict(network=0), 2)):
            calls = []
            with self.assertRaises(ValueError):
                collect(worker(trace(), calls), **options)
            self.assertEqual(len(calls), limit)

    def test_collector_uses_one_policy_across_both_fights_and_reward(self):
        for skip, phased in ((False, False), (True, False), (False, True), (True, True)):
            frames = trace(skip=skip)
            # Isolate transport wiring: the synthetic trace uses opaque card IDs.
            ids = [frames[i]["transition"]["action_id"] for i in (2, 5, 8)]
            with patch("tests.linked_diagnostic.encode_linked") as encode:
                encode.return_value.sample.side_effect = ids
                collect(worker(frames, []), network=0, phased=phased)
            choices = [call.args for call in encode.return_value.sample.call_args_list]
            self.assertEqual([args.args[0] for args in encode.call_args_list],
                             [frames[i] for i in (1, 4, 7)])
            self.assertEqual(len(choices), 3)
            self.assertTrue(all(p is choices[0][0] for p, _ in choices))
            self.assertEqual(len({id(r) for _, r in choices}), 3 if phased else 1)

    def test_identical_draws_leave_weights_unchanged(self):
        policy = NeuralPolicy(INPUTS, ACTIONS, seed=7)
        original = deepcopy(policy)
        decisions = [encode_linked(f) for f in (combat_frame(), reward_frame(), combat_frame())]
        a, b = np.random.default_rng(42), np.random.default_rng(42)
        self.assertEqual([d.sample(policy, a) for d in decisions],
                         [d.sample(original, b) for d in decisions])
        for current, saved in zip(policy._parameters(), original._parameters(), strict=True):
            np.testing.assert_array_equal(current, saved)
