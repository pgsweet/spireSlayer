import unittest

import numpy as np

from src.training.smoke import run_trial


class LearningTests(unittest.TestCase):
    def test_negative_episode_count_is_rejected(self):
        with self.assertRaises(ValueError):
            run_trial(reverse=False, episodes=-1)

    def test_same_initial_policy_learns_opposite_outcomes(self):
        initial = run_trial(reverse=False, episodes=0)
        flipped = run_trial(reverse=True, episodes=0)
        self.assertEqual(initial.shape, (2,))
        np.testing.assert_allclose(initial + flipped, 1)

        for reverse in (False, True):
            with self.subTest(reverse=reverse):
                trained = run_trial(reverse=reverse)
                self.assertTrue((trained > 0.95).all(), trained)
                np.testing.assert_array_equal(trained, run_trial(reverse=reverse))
