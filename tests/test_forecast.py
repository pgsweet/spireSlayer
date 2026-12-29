"""Forecast replay uses frozen turn expectations, with no action identities."""

from dataclasses import replace
from hashlib import sha256
from threading import Event
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from src.training import act_policy, attention, ppo
from tests.test_ppo_math import frames
from tests.test_v10_policy import _samples


class ForecastTests(TestCase):
    def test_expected_chance_marginalizes_every_legal_choice_and_ignores_sample(self):
        state = ppo.initialize(act_policy.V10Policy(15))
        rng = np.random.default_rng(24)
        state.critic[:] = rng.normal(0, .1, state.critic.shape)
        state.turn[:] = rng.normal(0, .2, state.turn.shape)
        sample, = _samples(state, frames()[:1])
        choices = [replace(sample, action=int(i)) for i in np.flatnonzero(sample.mask)]
        self.assertGreater(len(choices), 1)
        batch = attention.Batch(state, choices, v9=True)
        chance = sample.old @ (1 / (1 + np.exp(-batch.outcomes[:, 7])))
        labels = np.array([1, 0, -1])
        residual = ppo._forecast(attention.Batch(state, [choices[0], choices[-1], sample], v9=True), labels)
        np.testing.assert_allclose(residual, [1 - chance, -chance, 0], atol=1e-12)
        self.assertGreater(residual[0], 0)
        self.assertLess(residual[1], 0)

    def test_same_fight_result_but_different_turns_only_adjust_actor_credit(self):
        state = ppo.initialize(act_policy.V10Policy(11))
        before = ppo.pack(state)
        sample, = _samples(state, frames()[:1])
        digest = sha256(act_policy.pack(state.actor)).hexdigest()
        for remaining, expected in ((0., .5), (.2, -.5)):
            # The same defeat and the same completed campaign reward.
            outcome = (1, 0, 0, .8, 0, 0, .2, 1, 0, remaining, 0, 0, 0)
            path = ppo.Prepared(digest, state.critic.copy(), [sample], [50], [], (), [outcome])
            with patch.object(ppo, "_loss", wraps=ppo._loss) as loss:
                ppo.update(state, [path], 1, Event(), extended=True, coverage=True)
                _, base_adv, target = loss.call_args_list[0].args
            with patch.object(ppo, "_loss", wraps=ppo._loss) as loss:
                ppo.update(state, [path], 1, Event(), extended=True, forecast=True)
                for call in loss.call_args_list:
                    _, adjusted, actual = call.args
                    np.testing.assert_allclose(adjusted, base_adv + ppo.FORECAST_WEIGHT * expected)
                    np.testing.assert_array_equal(actual, target)
            self.assertEqual(path.rewards, [50])
            self.assertEqual(path.outcomes, [outcome])
        self.assertTrue(ppo.pack(state) == before)

    def test_no_update_on_incompatible_objectives(self):
        state = ppo.initialize(act_policy.V10Policy(15))
        before = ppo.pack(state)
        for extra in (dict(coverage=True), dict(tactical=True), dict(focused=True), dict(weighted=True)):
            with self.assertRaisesRegex(ValueError, "Forecast"):
                ppo.update(state, [[]], 3, Event(), extended=True, forecast=True, **extra)
        self.assertTrue(ppo.pack(state) == before)
