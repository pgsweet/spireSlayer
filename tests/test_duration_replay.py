"""Outcome comparisons for the disposable duration experiment."""

from types import SimpleNamespace
from unittest import TestCase

import numpy as np

from tests.check_v10_ablation import duration_credit, duration_contrasts


def outcome(hp, duration, *, won=1, victory=0):
    return (won, 0, victory, hp, 0, 0, 0, 0, 0, duration, -1, -1, -1)


class DurationTests(TestCase):
    def test_credit_is_symmetric_and_requires_two_wins_without_hp_or_victory_tradeoff(self):
        now = outcome(.8, 0)
        for later in (outcome(.8, .2), outcome(.7, .2)):
            self.assertEqual(duration_credit(now, later), 1)
            self.assertEqual(duration_credit(later, now), -1)
        for other in (now, outcome(.7, 0), outcome(0, .2, won=0),
                      outcome(.9, .2), outcome(.8, .2, victory=1)):
            self.assertEqual(duration_credit(now, other), 0)
            self.assertEqual(duration_credit(other, now), 0)
        for invalid in (None, now[:-1], outcome(-1, .1), outcome(.7, 1), outcome(0, 0)):
            with self.assertRaises(ValueError):
                duration_credit(now, invalid)

    def test_refinement_only_changes_verified_combat_pair_and_preserves_input(self):
        sample = SimpleNamespace(action=1)
        pair = SimpleNamespace(index=1, other=2, kind="combat_action", other_outcomes=outcome(.6, .2))
        combat = SimpleNamespace(samples=[sample, sample], contrast=pair, outcomes=[None, outcome(.6, 0)])
        menu = SimpleNamespace(samples=[sample], contrast=SimpleNamespace(kind="rest_choice"))
        paths = [menu, combat]
        original = np.array([[0., 2., -2.], [0., 0., 0.], [0., -3., 3.]])
        before = original.copy()
        changed = duration_contrasts(paths, original)
        np.testing.assert_array_equal(changed[:2], original[:2])
        np.testing.assert_array_equal(changed[2], [0., 1., -1.])
        np.testing.assert_array_equal(original, before)
        pair.other_outcomes = outcome(.9, .2)
        np.testing.assert_array_equal(duration_contrasts(paths, original), original)
