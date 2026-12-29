"""Weighted replay regularization and paired feedback use only legal distributions and outcomes."""

from threading import Event
from types import SimpleNamespace
from unittest import TestCase

import numpy as np

from src.training import act_policy, counterfactual as cf, ppo


class WeightedTests(TestCase):
    def gradient(self, old, current, *, weighted):
        batch = SimpleNamespace(mask=np.array([[True, False, True]]), actions=([0], [0]),
                                old=np.array([[old, 0., 1-old]]), probs=np.array([[current, 0., 1-current]]),
                                values=np.zeros(1))
        return ppo._loss(batch, np.zeros(1), np.zeros(1), weighted=weighted)[1][0]

    def test_drift_does_not_push_confident_choices_or_masked_slots(self):
        def extra(old, current):
            return self.gradient(old, current, weighted=True) - self.gradient(old, current, weighted=False)
        np.testing.assert_array_equal(extra(.94999, .94999), 0)
        np.testing.assert_array_equal(extra(.95, .95), 0)
        np.testing.assert_array_equal(extra(1., 1.), 0)
        np.testing.assert_allclose(extra(.90, .96), [.03, 0., -.03])
        np.testing.assert_allclose(extra(.96, .90), [-.03, 0., .03])

    def test_invalid_objective_does_not_mutate_learner(self):
        for model, options in ((act_policy.ActionPolicy(1), {}), (act_policy.V10Policy(1), dict(v9=True)),
                               (act_policy.V10Policy(1), dict(weighted=1))):
            state = ppo.initialize(model)
            before = ppo.pack(state)
            with self.assertRaisesRegex(ValueError, "Weighted replay|V10 requires"):
                ppo.update(state, [], [2, 1], Event(), **(dict(extended=True, weighted=True) | options))
            self.assertEqual(ppo.pack(state), before)

    @staticmethod
    def path(delta):
        sample = SimpleNamespace(mask=np.array([False, True, False, True, True]), action=3,
                                 old=np.array([.2, .792, .008]))
        pair = cf.Contrast(0, 4, delta, "rest_choice", "a"*64, dict(hp=72, maximum=72))
        return ppo.Prepared("", np.zeros(1), [sample], [1], [0], (), contrast=pair)

    def test_credit_uses_compact_legal_indices_and_conditional_probability(self):
        paths = [self.path(d) for d in (1000, -1000, 0)]
        fixed = cf.coefficients(paths, 1000., balance=True)
        base = 4 * np.tanh(1.) / 3
        np.testing.assert_allclose(fixed[:, 3], [base, -base, 0.])
        updated = cf.coefficients(paths, 1000., balance=True, weighted=True)
        np.testing.assert_allclose(updated[:, 3], [base*.01, -base*.99, 0.])
        np.testing.assert_array_equal(updated[:, 4], -updated[:, 3])
        np.testing.assert_array_equal(updated[:, :3], 0.)
        paths[0].samples[0].old[:] = [0., 1., 0.]
        self.assertEqual(cf.coefficients([paths[0]], 1000., weighted=True)[0, 3], 0.)
        paths[1].samples[0].old[:] = [1., 0., 0.]
        with self.assertRaises(ValueError):
            cf.coefficients([paths[1]], 1000., weighted=True)

    def test_outcome_breakdown_counts_only_verified_alternatives(self):
        paths = [self.path(d) for d in (-4, -3, 2, 0, 5)]
        paths[-1].contrast = None
        paths[-1].failed_alternative = True
        report = cf.counts(paths, weighted=True)
        self.assertEqual([report[k] for k in ("reached", "verified", "better", "worse", "tied")], [5, 4, 2, 1, 1])
        self.assertNotIn("better", cf.counts(paths))
        for invalid in (dict(tied=2), dict(better=-1, worse=4), dict(worse=True)):
            with self.assertRaises(ValueError):
                cf.validate_counts(report | invalid, weighted=True)
        with self.assertRaises(ValueError):
            cf.validate_counts(report)
