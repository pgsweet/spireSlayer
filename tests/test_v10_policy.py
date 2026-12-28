"""V10 attention checks on synthetic legal actions, with no game or simulator."""

from unittest import TestCase

import numpy as np

from src.training import act_policy as act, attention, ppo, ppo_net
from tests.test_act_menus import rest
from tests.test_act_policy import visible
from tests.test_ppo_math import frames


def _rest(hp, maximum=80):
    frame = visible(rest())
    frame["observation"]["visible"].update(current_hp=hp, max_hp=maximum)
    return frame


def _samples(state, observations):
    return [ppo_net.encode(state, frame, frame["legal_actions"][0]["action_id"]) for frame in observations]


class V10PolicyTests(TestCase):
    def test_transfer_keeps_both_optimizer_histories_independent(self):
        old = ppo.upgrade_turn(ppo.initialize(act.ActionPolicy(13)))
        old.step = 7
        for i, (first, second) in enumerate(zip(old.first, old.second, strict=True)):
            first.flat[0] = i + 1
            second.flat[-1] = i + 3
        new = ppo.upgrade_v10(old)
        self.assertEqual(new.step, old.step)
        for src, dest in ((old.first, new.first), (old.second, new.second), (old.parameters(), new.parameters())):
            self.assertFalse(dest[-3].any())
            self.assertEqual(dest[-3].shape, new.actor.gauge_query.shape)
            for a, b in zip(src, dest[:-3] + dest[-2:], strict=True):
                np.testing.assert_array_equal(a, b)
                self.assertFalse(np.shares_memory(a, b))
        packed = ppo.pack(new)
        self.assertEqual(ppo.pack(ppo.unpack(packed)), packed)
        with self.assertRaises(ValueError):
            ppo.unpack(ppo._TURN_TAG + packed[8:])

    def test_tagged_weights_round_trip_and_reject_corrupt_layouts(self):
        actor = act.V10Policy(22)
        payload = act.pack(actor)
        self.assertEqual(len(payload), attention.V10_BYTES)
        restored = act.unpack(payload)
        self.assertIs(type(restored), act.V10Policy)
        self.assertEqual(act.version(restored), 10)
        self.assertEqual(act.pack(restored), payload)
        for invalid in (payload[:-1], payload + b"?", act._ACTION_HEADER + payload[8:],
                        payload[:-8] + np.array([np.nan], dtype="<f8").tobytes()):
            with self.assertRaises(ValueError):
                act.unpack(invalid)

    def test_zero_residual_preserves_every_probability_and_prediction(self):
        source = ppo.upgrade_turn(ppo.initialize(act.ActionPolicy(23)))
        rng = np.random.default_rng(24)
        for weight in (source.critic, source.turn):
            weight[:] = rng.normal(size=weight.shape)
        upgraded = ppo.upgrade_v10(source)
        observations = [*frames(), _rest(1), _rest(80)]
        old = _samples(source, observations)
        new = _samples(upgraded, observations)
        for before, after in zip(old, new, strict=True):
            np.testing.assert_array_equal(before.mask, after.mask)
            np.testing.assert_array_equal(before.old, after.old)
        original = attention.Batch(source, old)
        transfer = attention.Batch(upgraded, new)
        for key in ("probs", "values", "outcomes"):
            np.testing.assert_array_equal(getattr(original, key), getattr(transfer, key))

    def test_numeric_projection_preserves_raw_units_and_fraction_across_menus_and_combat(self):
        state = ppo.initialize(act.V10Policy(25))
        combat = frames()[0]
        creatures = combat["observation"]["combat"]["creatures"]
        creatures[0]["block"], creatures[1]["block"] = 11, 5
        observations = [combat, _rest(1), _rest(79), _rest(80), _rest(149, 150), _rest(259, 260)]
        batch = attention.Batch(state, _samples(state, observations))
        split = len(attention._HP_EDGES) - 1
        raw = batch.gauges[:, :-split].reshape(len(observations), -1, len(attention._GAUGE_EDGES) - 1)
        counts = raw @ attention._GAUGE_EDGES[1:]
        np.testing.assert_allclose(counts[0], [70, 80, 11, 2, 3, 32, 5, 24, 2])
        np.testing.assert_allclose(counts[1:, :2], [[1, 80], [79, 80], [80, 80], [149, 150], [259, 260]])
        self.assertFalse(raw[1:, 2:].any())
        fractions = batch.gauges[:, -split:] @ attention._HP_EDGES[1:]
        np.testing.assert_allclose(fractions, counts[:, 0] / counts[:, 1], rtol=0, atol=1e-15)
        for row, expected in zip(batch.inputs, batch.gauges, strict=True):
            np.testing.assert_array_equal(attention._gauges(row[None])[0], expected)
        np.testing.assert_allclose(batch.probs, batch.old, rtol=0, atol=1e-14)
        self.assertFalse(batch.probs[~batch.mask].any())

    def test_learned_query_can_shift_relative_menu_scores_in_either_direction(self):
        state = ppo.initialize(act.V10Policy(26))
        actor = state.actor
        actor.score.fill(0)
        actor.query.fill(0)
        actor.gauge_query.fill(0)
        samples = _samples(state, [_rest(79), _rest(80)])
        neutral = attention.Batch(state, samples)
        np.testing.assert_array_equal(neutral.probs[neutral.legal], 0.5)
        actor.gauge_query[-1] = neutral.keys[-1] - neutral.keys[-2]
        positive = attention.Batch(state, samples).probs[neutral.actions]
        actor.gauge_query *= -1
        negative = attention.Batch(state, samples).probs[neutral.actions]
        self.assertEqual(positive[0], 0.5)
        self.assertGreater(abs(positive[1] - 0.5), 1e-4)
        np.testing.assert_allclose(positive + negative, 1, rtol=0, atol=1e-14)

    def test_backward_matches_finite_differences_for_attention_and_action_scores(self):
        rng = np.random.default_rng(27)
        state = ppo.initialize(act.V10Policy(28))
        for weight in (state.critic, state.turn):
            weight[:] = rng.normal(0, 0.1, size=weight.shape)
        for observations in ([_rest(80), _rest(71)], frames()):
            samples = _samples(state, observations)
            batch = attention.Batch(state, samples)
            factors = rng.normal(size=len(samples))
            values = rng.normal(size=batch.values.shape)
            outcomes = rng.normal(size=batch.outcomes.shape)
            logits = -factors[:, None] * batch.probs
            logits[batch.actions] += factors
            names = [*state.actor.shapes(), "critic", "turn"]
            gradients = dict(zip(names, batch.backward(logits, values, outcomes), strict=True))

            def objective():
                updated = attention.Batch(state, samples)
                return (factors @ np.log(updated.probs[updated.actions]) + values @ updated.values
                        + np.sum(outcomes * updated.outcomes))

            for name in ("gauge_query", "query", "token"):
                with self.subTest(rows=len(samples), parameter=name):
                    param = getattr(state.actor, name)
                    original = param.copy()
                    direction = rng.normal(size=param.shape)
                    param[:] = original + 1e-6 * direction
                    upper = objective()
                    param[:] = original - 1e-6 * direction
                    lower = objective()
                    param[:] = original
                    expected = np.sum(direction * gradients[name])
                    self.assertGreater(abs(expected), 1e-5)
                    self.assertAlmostEqual(expected, (upper - lower) / 2e-6, delta=1e-7)
