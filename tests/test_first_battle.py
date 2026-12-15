import unittest
from unittest.mock import patch

import numpy as np

from src.knowledge.offers import OFFER_TITLES
from src.training.evolution_smoke import _evaluate, run_experiment
from src.training.first_battle import ACTIONS, INPUTS, FirstBattle
from src.training.observations import encode_observation
from src.training.policy import NeuralPolicy
from tests.test_observations import card, enemy, record


class FirstBattleTests(unittest.TestCase):
    def setUp(self):
        self.policy = NeuralPolicy(INPUTS, ACTIONS, seed=12)
        self.battle = FirstBattle(self.policy, act=1, rng=np.random.default_rng(42))
        self.opening = {"combat": None, "offers": list(OFFER_TITLES)}
        self.combat = record(
            player_hp=[80, 80], energy=[2, 3], visible_enemies=[enemy([10, 39])],
            visible_cards=[card("Strike", 1), card("Strike", 1)],
        )

    def test_network_handles_the_entire_episode_then_stops(self):
        with patch.object(self.policy, "probabilities", wraps=self.policy.probabilities) as call:
            self.assertEqual(self.battle.offer(self.opening, [False, True, False]), 1)
            self.assertEqual(self.battle.follow_up(["Strike", "Strike"], [False, True]), 1)
            self.assertEqual(self.battle.play(self.combat, [True, False, False]), 0)
            self.assertEqual(self.battle.play(self.combat, [False, False, True]), 2)
            self.assertEqual(call.call_count, 4)
            self.assertTrue(call.call_args.args[1][-1])  # End Turn, even with energy
        self.assertFalse(self.battle.finish(won=False))
        with self.assertRaises(ValueError):
            self.battle.play(self.combat, [True] * 3)
        with self.assertRaises(ValueError):
            self.battle.finish(won=True)

    def test_combat_only_preserves_combat_input_and_masks_without_an_opener(self):
        with patch.object(self.policy, "probabilities", wraps=self.policy.probabilities) as call:
            battle = FirstBattle.combat_only(self.policy, act=2, rng=np.random.default_rng(42))
            self.assertEqual(battle.play(self.combat, [False, True, False]), 1)
            self.assertEqual(battle.play(self.combat, [False, False, True]), 2)
        self.assertEqual(call.call_count, 2)
        expected = np.concatenate(([2, 0, 0, 1], np.zeros(4 * len(OFFER_TITLES)),
                                   encode_observation(self.combat)))
        for decision, action in zip(call.call_args_list, (1, ACTIONS - 1)):
            vector, mask = decision.args
            np.testing.assert_array_equal(vector, expected)
            np.testing.assert_array_equal(mask, np.arange(ACTIONS) == action)

    def test_combat_only_rejects_opening_prompts_and_requires_a_valid_play(self):
        with self.assertRaises(ValueError):
            FirstBattle.combat_only(self.policy, act=0, rng=np.random.default_rng(42))
        battle = FirstBattle.combat_only(self.policy, act=1, rng=np.random.default_rng(42))
        with self.assertRaises(ValueError):
            battle.offer(self.opening, [True] * 3)
        with self.assertRaises(ValueError):
            battle.follow_up(["Strike"], [True])
        with self.assertRaises(ValueError):
            battle.play({**self.combat, "offers": list(OFFER_TITLES)}, [True] * 3)
        with self.assertRaises(ValueError):
            battle.play(self.combat, [True, False])
        with self.assertRaises(ValueError):
            battle.finish(won=True)
        battle.play(self.combat, [True] * 3)
        with self.assertRaises(ValueError):
            battle.finish(won=0)
        self.assertIs(battle.finish(won=False), False)
        with self.assertRaises(ValueError):
            battle.finish(won=True)
        with self.assertRaises(ValueError):
            battle.play(self.combat, [True] * 3)

    def test_only_joint_success_counts_toward_fitness(self):
        trials = [(list(OFFER_TITLES), seed) for seed in range(4)]
        choices = np.eye(ACTIONS)[[0, 1, 0, 0, 1, 1, 1, 0]]
        with patch.object(self.policy, "probabilities", side_effect=choices):
            wins, rates = _evaluate([self.policy], trials, (OFFER_TITLES[0], 1))
        np.testing.assert_array_equal(wins, [[True, False, False, False]])
        self.assertEqual(rates, (0.5, 0.25))

    def test_evolution_uses_only_complete_outcomes_without_gradients(self):
        with (patch.object(NeuralPolicy, "update", side_effect=AssertionError),
              patch("src.training.evolution_smoke.next_generation",
                    side_effect=lambda policies, wins, **kwargs: policies) as breed):
            before, after = run_experiment(generations=1)
        self.assertEqual(before, after)
        breed.assert_called_once()
        wins = breed.call_args.args[1]
        self.assertEqual(wins.dtype, np.bool_)
        self.assertEqual(wins.shape, (100, 20))

    def test_end_turn_is_available_with_no_cards_or_full_hand(self):
        self.battle.offer(self.opening, [True] * 3)
        for count in (0, 10):
            self.combat["combat"]["visible_cards"] = [card("Defend", 1)] * count
            self.assertEqual(self.battle.play(self.combat, [False] * count + [True]), count)

    def test_act_order_and_selected_offer_are_visible_but_not_seed(self):
        def inputs(act=1, order=OFFER_TITLES, index=0, seed=3):
            battle = FirstBattle(self.policy, act=act, rng=np.random.default_rng(1))
            with patch.object(self.policy, "probabilities", wraps=self.policy.probabilities) as call:
                battle.offer({"offers": list(order), "combat": None, "seed": seed},
                             [i == index for i in range(3)])
                battle.play(self.combat, [True] * 3)
                return [item.args[0] for item in call.call_args_list]
        opening, combat = inputs()
        np.testing.assert_array_equal(inputs(seed=4), [opening, combat])
        self.assertFalse(np.array_equal(inputs(act=2)[0], opening))
        self.assertFalse(np.array_equal(inputs(order=OFFER_TITLES[::-1])[0], opening))
        self.assertFalse(np.array_equal(inputs(index=1)[1], combat))

    def test_invalid_decisions_and_missing_outcomes_do_not_advance(self):
        b = self.battle
        with self.assertRaises(ValueError):
            b.play(self.combat, [True] * 3)
        with self.assertRaises(ValueError):
            b.follow_up(["Strike"], [True])
        for invalid in [None, [], ["unknown"], [OFFER_TITLES[0]] * 3]:
            with self.assertRaises(ValueError):
                b.offer({"combat": None, "offers": invalid}, [True] * 3)
        for mask in ([True], [False] * 3, [0, 1, 0], [True, None, False]):
            with self.assertRaises(ValueError):
                b.offer(self.opening, mask)
        b.offer(self.opening, [True] * 3)
        with self.assertRaises(ValueError):
            b.offer(self.opening, [True] * 3)
        with self.assertRaises(ValueError):
            b.finish(won=True)
        with self.assertRaises(ValueError):
            b.follow_up(["unknown"], [True])
        with self.assertRaises(ValueError):
            b.play(record(visible_enemies=[enemy(), enemy()]), [True])
        b.play(self.combat, [True] * 3)
        with self.assertRaises(ValueError):
            b.follow_up(["Defend"], [True])
        with self.assertRaises(ValueError):
            b.finish(won=None)
        self.assertTrue(b.finish(won=True))
