import unittest

import numpy as np

from src.training.evolution import next_generation
from src.training.policy import NeuralPolicy
from src.training.rewards import ActOneTrial


def completed(defeats, *, cleared=False):
    trial = ActOneTrial()
    for i in range(defeats):
        trial.confirm_enemy_defeat(fight=0, combat_id=i, boss=cleared and i == defeats - 1)
    trial.finish(cleared=cleared)
    return trial


class RewardTests(unittest.TestCase):
    def test_only_a_confirmed_boss_defeat_can_support_a_clear(self):
        trial = ActOneTrial()
        trial.confirm_enemy_defeat(fight=0, combat_id=2)
        with self.assertRaises(ValueError):
            trial.finish(cleared=True)
        with self.assertRaises(ValueError):
            trial.confirm_enemy_defeat(fight=0, combat_id=2, boss=True)
        with self.assertRaises(ValueError):
            trial.confirm_enemy_defeat(fight=1, combat_id=2, boss=1)
        self.assertEqual(trial.confirm_enemy_defeat(fight=1, combat_id=2, boss=True), 1)
        self.assertEqual(trial.confirm_enemy_defeat(fight=1, combat_id=2, boss=True), 0)
        with self.assertRaises(ValueError):
            trial.confirm_enemy_defeat(fight=2, combat_id=2)
        trial.finish(cleared=True)
        self.assertEqual(trial.enemy_points, 2)

    def test_one_point_per_enemy_even_on_loss(self):
        trial = ActOneTrial()
        self.assertEqual(trial.confirm_enemy_defeat(fight=0, combat_id=2), 1)
        self.assertEqual(trial.confirm_enemy_defeat(fight=0, combat_id=3), 1)
        self.assertEqual(trial.confirm_enemy_defeat(fight=0, combat_id=2), 0)
        self.assertEqual(trial.confirm_enemy_defeat(fight=1, combat_id=2), 1)
        trial.finish(cleared=False)
        self.assertEqual(trial.enemy_points, 3)
        self.assertIs(trial.cleared, False)
        with self.assertRaises(ValueError):
            trial.confirm_enemy_defeat(fight=2, combat_id=2)
        with self.assertRaises(ValueError):
            trial.finish(cleared=True)
        self.assertEqual(trial.enemy_points, 3)
        self.assertIs(trial.cleared, False)

    def test_invalid_events_and_results_leave_the_trial_open(self):
        trial = ActOneTrial()
        for invalid in (None, True, -1, 0.0, "1"):
            with self.subTest(value=invalid):
                with self.assertRaises(ValueError):
                    trial.confirm_enemy_defeat(fight=invalid, combat_id=0)
                with self.assertRaises(ValueError):
                    trial.confirm_enemy_defeat(fight=0, combat_id=invalid)
        for invalid in (None, True, 0, 1, "timeout"):
            with self.assertRaises(ValueError):
                trial.finish(cleared=invalid)
        self.assertIsNone(trial.cleared)
        self.assertEqual(trial.enemy_points, 0)
        trial.finish(cleared=False)


class ActSelectionTests(unittest.TestCase):
    def setUp(self):
        self.population = [NeuralPolicy(4, 3, seed=i, hidden_size=8) for i in range(3)]
        self.trials = [
            {"a": completed(5), "b": completed(0)},
            {"b": completed(3), "a": completed(3)},
            {"a": completed(0), "b": completed(0)},
        ]

    def select(self, **changes):
        args = dict(act_trials=self.trials, rng=np.random.default_rng(13),
                    elites=3, parents=3, mutation_rate=0)
        return next_generation(self.population, **(args | changes))

    def assertRanked(self, generation, *indices):
        for policy, i in zip(generation, indices, strict=True):
            np.testing.assert_array_equal(policy._w1, self.population[i]._w1)

    def test_points_across_trials_select_parents_before_any_clear(self):
        self.assertRanked(self.select(), 1, 0, 2)
        self.assertRanked(self.select(elites=1, parents=1), 1, 1, 1)

    def test_clear_beats_farming_then_defeats_break_ties(self):
        self.trials[0]["a"] = completed(100)
        self.trials[1]["a"] = completed(2, cleared=True)
        self.trials[2]["a"] = completed(4, cleared=True)
        self.assertRanked(self.select(), 1, 2, 0)
        self.trials[2]["b"] = completed(1, cleared=True)
        self.assertRanked(self.select(), 2, 1, 0)

    def test_exact_ties_use_the_seeded_synthetic_tie_break(self):
        trials = [{"a": completed(2)} for _ in self.population]
        generation = self.select(act_trials=trials)
        self.assertRanked(generation, *np.random.default_rng(13).permutation(3))

    def test_missing_or_mixed_evidence_rejected_before_randomness(self):
        rng = np.random.default_rng(1)
        before = rng.bit_generator.state
        incomplete = ActOneTrial()
        incomplete.confirm_enemy_defeat(fight=0, combat_id=1)
        for bad in ({}, {"a": completed(0)}, {"a": completed(0), "x": completed(0)},
                    {"a": incomplete, "b": completed(0)}, {"a": None, "b": completed(0)}):
            with self.subTest(row=bad), self.assertRaises(ValueError):
                self.select(act_trials=[bad, *self.trials[1:]], rng=rng)
        for trials in (self.trials[:-1], [self.trials[0]] * 3, [{}, {}, {}],
                       [{"": completed(0)} for _ in range(3)]):
            with self.assertRaises(ValueError):
                self.select(act_trials=trials, rng=rng)
        with self.assertRaises(ValueError):
            self.select(wins=np.ones((3, 2), bool), rng=rng)
        self.assertEqual(rng.bit_generator.state, before)
