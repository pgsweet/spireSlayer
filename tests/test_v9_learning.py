"""Offline checks of outcome-only V9 training on the existing actor layout."""

from types import SimpleNamespace
from unittest import TestCase

import numpy as np

from src.training import act_policy, attention, ppo, ppo_net
from tests.test_ppo_math import frames


class LearningTests(TestCase):
    def test_regularization_preserves_mask_and_revives_a_saturated_legal_choice(self):
        batch = SimpleNamespace(mask=np.array([[True, False, True]]), actions=([0], [0]),
                                old=np.array([[1., 0., 0.]]), probs=np.array([[1., 0., 0.]]),
                                values=np.zeros(1))
        _, original, _ = ppo._loss(batch, np.zeros(1), np.zeros(1))
        _, revised, _ = ppo._loss(batch, np.zeros(1), np.zeros(1), v9=True)
        np.testing.assert_array_equal(original, 0)
        self.assertGreater(revised[0, 0], 0)
        self.assertEqual(revised[0, 1], 0)
        self.assertEqual(revised[0, 0], -revised[0, 2])

    def test_drift_and_exploration_derivatives_match_legal_distribution_objective(self):
        def objective(x):
            p = np.exp(x) / np.exp(x).sum()
            old = np.array([0.15, 0.75, 0.10])
            batch = SimpleNamespace(mask=np.ones((1, 3), dtype=bool), actions=([0], [0]),
                                    old=old[None], probs=p[None], values=np.zeros(1))
            _, gradient, _ = ppo._loss(batch, np.zeros(1), np.zeros(1), v9=True)
            loss = (ppo.ENTROPY_BONUS * (p @ np.log(p)) - ppo.EXPLORATION * np.log(p).mean()
                    + ppo.DRIFT * (old @ np.log(old / p)))
            return loss, gradient[0]

        x = np.array([2., 1., -3.])
        numeric = [(objective(x + d)[0] - objective(x - d)[0]) / 2e-6 for d in np.eye(3) * 1e-6]
        np.testing.assert_allclose(numeric, objective(x)[1], atol=1e-9)

    def test_menu_outcomes_depend_on_chosen_action_without_leaking_it_to_value_or_policy(self):
        state = ppo.upgrade_turn(ppo.initialize(act_policy.ActionPolicy(19)))
        state.critic[:] = np.random.default_rng(9).normal(size=state.critic.shape)
        menu = frames()[-1]
        samples = [ppo_net.encode(state, menu, action["action_id"]) for action in menu["legal_actions"][:2]]
        control = attention.Batch(state, samples)
        batch = attention.Batch(state, samples, v9=True)
        np.testing.assert_array_equal(batch.probs, control.probs)
        np.testing.assert_array_equal(batch.values, control.values)
        np.testing.assert_array_equal(control.outcomes[0, :7], control.outcomes[1, :7])
        self.assertFalse(np.allclose(batch.outcomes[0, :7], batch.outcomes[1, :7]))

    def test_menu_trace_credits_later_results_without_changing_combat_or_raw_scores(self):
        path = ppo.Prepared("", np.zeros(1), [None] * 4, [0, 0, 0, 1000], [0, 2, 3], ())
        a = ppo._advantages(path, [0.] * 4, extended=True, relic_bonus=False)
        b = ppo._advantages(path, [0.] * 4, extended=True, relic_bonus=False, v9=True)
        self.assertGreater(b[0], a[0])
        self.assertEqual(a[1], b[1])
        self.assertEqual(a[-1], b[-1])
        self.assertEqual(path.rewards, [0, 0, 0, 1000])
