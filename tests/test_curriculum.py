"""Offline paired schedule tests with synthetic terminal campaign matrices."""

from unittest import TestCase

from src import act_training as training, act_worker
from src.training.curriculum import paired_block
from tests.test_adaptive_campaign import matrix


class CurriculumTests(TestCase):
    def setUp(self):
        self.history = [matrix(training.seed_pair(7, n), 20000 + n) for n in range(1, 11)]

    def test_equal_exposure_and_easy_first_from_all_networks(self):
        pool = act_worker.TRAINING_POOL
        for cases in self.history:
            for case in cases:
                index = pool.index(case["seed"])
                bonus = 19 - index if case["network"] == 0 else index
                case["damage_bonus"] = case["acts"][0]["damage_bonus"] = bonus
                case["fitness"] += bonus
        for start in (11, 21, 991):
            baseline, curriculum = paired_block(7, start, self.history)
            self.assertEqual(baseline, tuple(training.seed_pair(7, n) for n in range(start, start + 10)))
            self.assertCountEqual(sum(baseline, ()), pool)
            self.assertEqual(tuple(map(len, curriculum)), (2,) * 10)
            self.assertEqual(sum(curriculum, ()), pool[::-1])

    def test_ties_preserve_shuffle_and_retry_does_not_reroll(self):
        expected = paired_block(7, 11, self.history)
        self.assertEqual(expected[0], expected[1])
        for cases in self.history:
            cases.reverse()
            for case in cases:
                case["draw"] += training.LIMIT
        self.assertEqual(expected, paired_block(7, 11, self.history))

    def test_rejects_unmatched_or_invalid_calibration(self):
        for start in (1, 12, 1001):
            with self.assertRaises(ValueError):
                paired_block(7, start, self.history)
        for history in (self.history[:-1], self.history[::-1]):
            with self.assertRaises(ValueError):
                paired_block(7, 11, history)
        cases = self.history[-1]
        first = cases[0]
        for replacement in (cases[1], dict(first, seed=act_worker.HOLDOUTS[0]),
                            dict(first, fitness=999), dict(first, draw=20011)):
            cases[0] = replacement
            with self.assertRaises(ValueError):
                paired_block(7, 11, self.history)
        cases.pop(0)
        with self.assertRaises(ValueError):
            paired_block(7, 11, self.history)
