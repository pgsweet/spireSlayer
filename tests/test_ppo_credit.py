"""Offline checks for delayed campaign credit and the optional pickup experiment."""

from copy import deepcopy
from threading import Event
from unittest import TestCase

import numpy as np

from src.training import act_policy, act_prompts, ppo
from tests.test_act_map import frame_for
from tests.test_act_menus import shop, treasure
from tests.test_act_policy import visible
from tests.test_linked_policy import combat_frame
from tests.test_room_choices import action, menu, rewards


def row(frame, index=0, reward=0, held=()):
    visible(frame)["observation"]["visible"]["relics"].extend(held)
    return frame, frame["legal_actions"][index]["action_id"], reward


def room():
    f = rewards()
    slot, cards = f["observation"]["room_rewards"]["rewards"]
    slot.update(kind="relic", options=[dict(model_id="X")])
    cards["resolved"] = True
    del f["legal_actions"][2:5]
    take, skip, _ = f["legal_actions"]
    take["parameters"].update(reward_kind="relic", model_id="X")
    skip["parameters"].update(reward_kind="RelicReward")
    return f


class CreditTests(TestCase):
    def test_noncombat_decisions_span_fights_without_changing_combat_targets(self):
        path = [row(combat_frame(), reward=10), row(treasure(), reward=20),
                row(combat_frame(), reward=30), row(combat_frame(), reward=40),
                row(frame_for(), reward=50), row(combat_frame(), reward=60)]
        values = [0.12, 0.2, 0.4, 0.3, 0.1, 0.8]
        base = ppo._gae([10, 20, 30, 40, 50, 60], values)
        actual = ppo._advantages(path, values, extended=True, relic_bonus=False)
        # No combat value bootstrap between these menus, even on a terminal loss.
        self.assertAlmostEqual(actual[4], 0.11 - 0.1)
        self.assertAlmostEqual(actual[1], 0.09 + 0.1 - 0.2 + ppo.LAMBDA * (0.11 - 0.1))
        np.testing.assert_array_equal(actual[[0, 2, 3, 5]], base[[0, 2, 3, 5]])
        np.testing.assert_array_equal(ppo._advantages(path, values, extended=False, relic_bonus=False), base)

    def test_length_of_combat_does_not_dilute_credit_for_earlier_map_choice(self):
        path = [row(frame_for())] + [row(combat_frame())] * 99 + [row(combat_frame(), reward=1000)]
        old = ppo._advantages(path, [0.] * 101, extended=False, relic_bonus=False)
        new = ppo._advantages(path, [0.] * 101, extended=True, relic_bonus=False)
        self.assertAlmostEqual(old[0], ppo.LAMBDA ** 100)
        self.assertEqual(new[0], 1.)
        np.testing.assert_array_equal(new[1:], old[1:])
        fight = path[1:]
        np.testing.assert_array_equal(ppo._advantages(fight, [0.] * 100, extended=True, relic_bonus=False),
                                      old[1:])

    def test_bonus_requires_the_specific_relic_before_the_next_decision(self):
        acquired = row(frame_for(), held=["X"])
        for start in (row(treasure()), row(room())):
            self.assertEqual(ppo.relic_pickups([start, acquired]), (0,))
            self.assertEqual(ppo.relic_pickups([start]), ())
            self.assertEqual(ppo.relic_pickups([start, row(frame_for(), held=["Y"]), acquired]), ())
        for start in (row(treasure(), 2), row(room(), 1), row(room(), 2), row(rewards(), 2),
                      row(treasure(), held=["X"])):
            self.assertEqual(ppo.relic_pickups([start, acquired]), ())
        bought = shop()
        bought["observation"]["shop"]["entries"][0].update(kind="relic", model_id="X", cost=40)
        bought["legal_actions"][0] = action("buy_shop:0:relic:X", "buy_shop", entry_index=0,
                                            entry_kind="relic", model_id="X", cost=40)
        self.assertEqual(ppo.relic_pickups([row(bought), acquired]), ())
        path = [row(treasure()), row(room(), held=["X"]), row(frame_for(), held=["X", "X"])]
        self.assertEqual(ppo.relic_pickups(path), (0, 1))
        before = deepcopy(path)
        for extended in (True, False):
            signal = ppo._advantages(path, [0.] * 3, extended=extended, relic_bonus=True)
            np.testing.assert_allclose(signal, [0.02 * (1 + ppo.LAMBDA), 0.02, 0])
        self.assertEqual(path, before)

    def test_custom_pickup_excludes_linked_alternatives_and_forced_choices(self):
        relic = dict(selected=False, implementation="RelicReward", kind="relic", model_id="X")
        gold = dict(selected=False, implementation="GoldReward", kind="gold")
        for linked, optional, expected in ((False, True, (0,)), (True, True, ()), (False, False, ())):
            groups = [dict(reward_index=0, reward=relic, children=[]), dict(reward_index=1, reward=gold, children=[])]
            if linked:
                top = dict(selected=False, implementation="LinkedRewardSet")
                groups = [dict(reward_index=0, reward=top, children=[relic, gold])]
            offer = dict(rewards=groups, can_skip=optional)
            options = [action(key, kind, **params)
                       for key, kind, params, _ in act_prompts._rewards(offer, "custom_reward_choice")]
            reward = row(menu("custom_reward_choice", options, outstanding_rewards=offer))
            self.assertIn(reward[1], act_policy.encode_act(reward[0]).slots)
            self.assertEqual(ppo.relic_pickups([reward, row(frame_for(), held=["X"])]), expected)

    def test_update_switches_are_independent_and_do_not_edit_input_or_checkpoint(self):
        state = ppo.initialize(act_policy.policy(17, embeddings=True, shared_menu=True))
        before = ppo.pack(state)
        path = [row(treasure()), row(combat_frame(), held=["X"], reward=300),
                row(frame_for(), held=["X"], reward=90)]
        evidence = deepcopy(path)

        def learn(**kwargs):
            learned, metrics = ppo.update(state, [path], 17, Event(), **kwargs)
            self.assertEqual(metrics["decisions"], len(path))
            return ppo.pack(learned)

        variants = {learn(), learn(extended=True), learn(relic_bonus=True), learn(extended=True, relic_bonus=True)}
        self.assertEqual(len(variants), 4)
        self.assertEqual(learn(), learn(extended=False, relic_bonus=False))
        for invalid in (dict(extended=1), dict(relic_bonus="off")):
            with self.assertRaises(ValueError):
                learn(**invalid)
        self.assertEqual(ppo.pack(state), before)
        self.assertEqual(path, evidence)
