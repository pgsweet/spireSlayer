"""Evidence-only paired prediction and numeric replay on synthetic V10 trajectories."""

from dataclasses import replace
from hashlib import sha256
from threading import Event
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from src.training import act_policy, attention, counterfactual as cf, ppo
from tests.check_v10_ablation import _learn, measurements
from tests.test_ppo_math import frames
from tests.test_v10_policy import _samples


class CoverageLearningTests(TestCase):
    def setUp(self):
        self.state = ppo.initialize(act_policy.V10Policy(73))
        sample, = _samples(self.state, frames()[:1])
        other = next(int(i) for i in np.flatnonzero(sample.mask) if i != sample.action)
        first = (1, 1, 0, .5, 1, 1, .3, 1, 0, 0, .1, 0, 1)
        second = (1, 1, 0, .5, 1, 1, .3, 1, .2, .3, .1, 0, 1)
        pair = cf.Contrast(0, other, 5000, "combat_action", "a"*64, {}, second)
        self.path = ppo.Prepared(sha256(act_policy.pack(self.state.actor)).hexdigest(), self.state.critic.copy(),
                                 [sample], [20], [], (), [first], contrast=pair)

    def test_prediction_gap_derivative_reverses_with_the_pair_and_ignores_other_heads(self):
        labels = np.array([self.path.outcomes[0], self.path.contrast.other_outcomes])
        ppo._turn_wins(labels)
        logits = np.random.default_rng(12).normal(size=labels.shape)
        loss, grad = ppo._gap_loss(logits, labels)
        reverse, backwards = ppo._gap_loss(logits[::-1], labels[::-1])
        self.assertEqual(loss, reverse)
        np.testing.assert_array_equal(backwards, grad[::-1])
        self.assertEqual(set(np.nonzero(grad[0])[0]), {0, 7, 8, 9})
        for index in np.ndindex(logits.shape):
            delta = np.zeros_like(logits)
            delta[index] = 1.e-5
            numeric = (ppo._gap_loss(logits + delta, labels)[0] - ppo._gap_loss(logits - delta, labels)[0]) / 2.e-5
            self.assertAlmostEqual(grad[index], numeric, places=9)
        labels[1, 8] = -1
        with self.assertRaisesRegex(ValueError, "combat evidence"):
            ppo._gap_loss(logits, labels)

    def test_one_progress_step_reduces_difference_error_without_changing_adam_or_value_head(self):
        path = self.path
        samples = [path.samples[0], replace(path.samples[0], action=path.contrast.other)]
        labels = np.array([path.outcomes[0], path.contrast.other_outcomes])
        ppo._turn_wins(labels)

        def error():
            return ppo._gap_loss(attention.Batch(self.state, samples, v9=True).outcomes, labels)[0]

        before = error()
        saved = ppo.unpack(ppo.pack(self.state))
        ppo._predict_pairs(self.state, [path], Event(), gaps=True)
        self.assertLess(error(), before)
        np.testing.assert_array_equal(self.state.critic[:, 0], saved.critic[:, 0])
        self.assertEqual(self.state.step, saved.step)
        for a, b in zip(self.state.first + self.state.second, saved.first + saved.second, strict=True):
            np.testing.assert_array_equal(a, b)
        norm = np.sqrt(sum(((x-y)**2).sum() for x, y in zip(self.state.parameters(), saved.parameters(), strict=True)))
        self.assertLessEqual(norm, ppo.PAIR_PREDICTION_STEP + 1.e-12)

    def test_enemy_hp_and_block_receive_a_separate_bounded_gradient(self):
        before = ppo.pack(self.state)
        values = cf.coefficients([self.path], ppo.REWARD_SCALE, balance=True)
        conventional = ppo.unpack(before)
        ppo._focus(conventional, self.path.samples, values, Event())
        ppo._focus(self.state, self.path.samples, values, Event(), separate_health=True)
        residual = self.state.actor.gauge_query - ppo.unpack(before).actor.gauge_query
        health = attention.FOE_HEALTH_GAUGES
        ordinary = conventional.actor.gauge_query - ppo.unpack(before).actor.gauge_query
        self.assertGreater(np.linalg.norm(residual[health]), np.linalg.norm(ordinary[health]))
        self.assertLessEqual(np.linalg.norm(residual[health]), ppo.FOCUS_STEP + 1.e-12)
        residual[health] = 0
        self.assertLessEqual(np.linalg.norm(residual), ppo.FOCUS_STEP + 1.e-12)

    def test_measurements_separate_verified_late_cards_from_mixed_reward_menus(self):
        fight = dict(kind="combat_action", details=dict(turn_flip=True, hp_swing=True, fight=1, other_fight=1))
        cards = [dict(kind="room_reward_choice", details=dict(act=act)) for act in (1, 3)]
        rows = [dict(rollout_s=8., learn_s=2., pairs=[fight, *cards], replacements=1, reached=4),
                dict(rollout_s=4., learn_s=1., pairs=[], replacements=0, reached=0)]
        self.assertEqual(measurements("coverage", rows), dict(attempted=24, verified=3, combat=1,
                         replacements=1, rejected=1, first_s=10., warm_s=5., turn_flips=1, late_cards=1,
                         late_cards_per_minute=4., hp_swings=1, fight_flips=0))
        self.assertNotIn("late_cards", measurements("focused", rows))

    def test_tactical_comparisons_isolate_the_two_flags(self):
        # No extra pair step leaves one target transform for on-policy data.
        for mode, turns, paired in (("conditioned", 0, 0), ("turn", 1, 0), ("paired", 0, 1), ("tactical", 2, 1)):
            with self.subTest(mode=mode), patch.object(ppo, "_turn_wins", wraps=ppo._turn_wins) as wins, \
                    patch.object(ppo, "_predict_pairs", wraps=ppo._predict_pairs) as predictions:
                _learn(mode, self.state, [self.path], 7, Event(), extended=True)
                self.assertEqual((wins.call_count, predictions.call_count), (turns, paired))

    def test_sampling_control_and_incompatible_modes(self):
        args = self.state, [self.path], 33, Event()
        before = ppo.pack(self.state)
        control, _ = _learn("coverage-sampling", *args, extended=True)
        plain = replace(self.path, contrast=replace(self.path.contrast, other_outcomes=None))
        expected, _ = ppo.update(self.state, [plain], 33, Event(), extended=True, focused=True)
        self.assertEqual(ppo.pack(control), ppo.pack(expected))
        trained, stats = ppo.update(*args, extended=True, coverage=True)
        self.assertEqual(stats["decisions"], 1)
        self.assertEqual(trained.step, expected.step)
        self.assertNotEqual(ppo.pack(trained), ppo.pack(control))
        for extra in (dict(tactical=True), dict(weighted=True), dict(focused=True), dict(v9=True)):
            with self.assertRaises(ValueError):
                ppo.update(*args, extended=True, coverage=True, **extra)
        with self.assertRaisesRegex(ValueError, "alternative outcomes"):
            ppo.update(self.state, [plain], 33, Event(), extended=True, coverage=True)
        self.assertEqual(ppo.pack(self.state), before)
