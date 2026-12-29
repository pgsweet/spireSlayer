"""A focused V10 step learns only from verified, non-tied campaign contrasts."""

from hashlib import sha256
from threading import Event
from unittest import TestCase

import numpy as np

from src.training import act_policy as act, attention, counterfactual as cf, ppo
from tests.test_v10_policy import _rest, _samples


class FocusedLearningTests(TestCase):
    def setUp(self):
        self.state = ppo.initialize(act.V10Policy(42))
        self.samples = _samples(self.state, [_rest(20), _rest(80)])
        site = self.samples[1]
        self.other, = (int(i) for i in np.flatnonzero(site.mask) if i != site.action)

    def path(self, delta):
        pair = None if delta is None else cf.Contrast(
            1, self.other, delta, "rest_choice", "b"*64, dict(hp=80, maximum=80))
        room = [-1, 1, 1, 0.8, 1, 1, 0.4, -1, -1, -1, -1, -1, -1]
        return ppo.Prepared(sha256(act.pack(self.state.actor)).hexdigest(), self.state.critic.copy(),
                            self.samples, [10, 25], [0, 1], (), [room, room], contrast=pair)

    def test_only_gauge_changes_once_and_with_bounded_signed_credit(self):
        original = ppo.pack(self.state)
        sample = self.samples[1]
        for delta in (100000, -100000):
            with self.subTest(delta=delta):
                args = self.state, [self.path(delta)], 42, Event()
                baseline, metrics = ppo.update(*args, extended=True)
                result, actual = ppo.update(*args, extended=True, focused=True)
                self.assertEqual(actual, metrics)
                change = result.actor.gauge_query - baseline.actor.gauge_query
                self.assertAlmostEqual(np.linalg.norm(change), ppo.FOCUS_STEP, places=12)
                old = attention.Batch(baseline, self.samples).probs[1, sample.action]
                new = attention.Batch(result, self.samples).probs[1, sample.action]
                self.assertGreater((new - old) * delta, 0.)
                payload = ppo.pack(result)
                self.assertEqual(ppo.pack(ppo.unpack(payload)), payload)
                result.actor.gauge_query[:] = baseline.actor.gauge_query
                self.assertEqual(ppo.pack(result), ppo.pack(baseline))
                self.assertEqual(ppo.pack(self.state), original)

    def test_missing_failed_and_tied_are_exact_noops_for_focus(self):
        for delta, failed in ((None, False), (None, True), (0, False)):
            path = self.path(delta)
            path.failed_alternative = failed
            args = self.state, [path], 42, Event()
            ordinary, stats = ppo.update(*args, extended=True)
            focused, actual = ppo.update(*args, extended=True, focused=True)
            self.assertEqual(stats, actual)
            self.assertEqual(ppo.pack(ordinary), ppo.pack(focused))

    def test_small_step_matches_derivative_of_signed_pair_log_odds(self):
        # At small return differences the bound should leave the gradient intact.
        # Differentiate the actual log probabilities, independently of backward().
        sample = self.samples[1]
        gain = 4 * np.tanh(1 / ppo.REWARD_SCALE)
        residual = self.state.actor.gauge_query
        start = residual.copy()
        credit = cf.coefficients([self.path(1)], ppo.REWARD_SCALE, balance=True)
        ppo._focus(self.state, self.samples, credit, Event())
        direction = (residual - start) / ppo.FOCUS_STEP
        norm = np.linalg.norm(direction)
        self.assertGreater(norm, 0.)
        self.assertLess(norm, 1.)

        def objective(offset):
            residual[:] = start + offset * direction / norm
            p = attention.Batch(self.state, self.samples).probs[1]
            return gain * np.log(p[sample.action] / p[self.other])

        h = 1.e-5
        derivative = (objective(h) - objective(-h)) / (2 * h)
        self.assertAlmostEqual(norm, derivative, places=10)

    def test_rejects_unverified_and_malformed_evidence_before_mutation(self):
        before = ppo.pack(self.state)
        failed = self.path(100)
        failed.failed_alternative = True
        malformed = self.path(100)
        malformed.outcomes[1] = [*malformed.outcomes[1][:-1], 2]
        for path, reason in ((failed, "Unverified focused"), (malformed, "Invalid action outcomes")):
            with self.assertRaisesRegex(ValueError, reason):
                ppo.update(self.state, [path], 7, Event(), extended=True, focused=True)
            self.assertEqual(ppo.pack(self.state), before)

    def test_incompatible_settings_fail_before_mutation(self):
        for state, options in ((ppo.initialize(act.ActionPolicy(1)), dict(focused=True)),
                               (self.state, dict(focused=1)), (self.state, dict(focused=True, weighted=True))):
            before = ppo.pack(state)
            with self.assertRaisesRegex(ValueError, "Focused"):
                ppo.update(state, [], 7, Event(), extended=True, **options)
            self.assertEqual(ppo.pack(state), before)
