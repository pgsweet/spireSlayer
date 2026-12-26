"""Offline checks for learning from pairs of completed campaign trajectories."""

from unittest import TestCase

import numpy as np

from src.training import act_policy as act, reinforce
from tests.test_act_map import frame_for
from tests.test_act_policy import card_prompt, visible
from tests.test_linked_policy import combat_frame
from tests.test_menu_policy import picker


class ReadoutTests(TestCase):
    def setUp(self):
        self.model = act.policy(92, embeddings=True, shared_menu=True)

    def test_sampled_log_probability_matches_numerical_gradient(self):
        # Differentiate the probability of the *same* sampled action. Include
        # masked slots, the shared option scorer and the ordinary output rows.
        rng = np.random.default_rng(37)
        for frame in (visible(combat_frame()), visible(frame_for()), picker(("A", "B")),
                      card_prompt(4, lo=1, hi=3, selected=("1",))):
            with self.subTest(kind=frame["observation"]["decision"]["kind"]):
                d = act.encode_act(frame, model=self.model)
                g = reinforce.Gradient()
                key = d.sample(self.model, rng, gradient=g)
                slot = d.slots.index(key)
                self.assertEqual(g.decisions, 1)
                if d.vector[act.INPUTS]:
                    self.assertTrue(np.any(g.values[act.MENU, :-1]))
                    np.testing.assert_array_equal(g.values[act.MENU+1:], 0)
                    np.testing.assert_array_equal(g.values[:, -1], 0)
                else:
                    np.testing.assert_array_equal(g.values[~d.mask], 0)
                    self.assertGreater(g.values[slot, -1], 0)
                original = np.column_stack((self.model._w2, self.model._b2))
                direction = rng.normal(size=g.values.shape)

                def log_probability(amount):
                    changed = original + direction * amount
                    self.model._w2[:] = changed[:, :-1]
                    self.model._b2[:] = changed[:, -1]
                    return np.log(self.model.probabilities(d.vector, d.mask)[slot])

                eps = 1e-6
                numerical = (log_probability(eps) - log_probability(-eps)) / (2 * eps)
                self.model._w2[:] = original[:, :-1]
                self.model._b2[:] = original[:, -1]
                self.assertAlmostEqual((g.values * direction).sum(), numerical, places=8)

    def test_recording_keeps_predictions_rng_and_frozen_parameters_unchanged(self):
        self.model.freeze_embeddings()
        for weights in self.model._parameters():
            weights.flags.writeable = False
        old = act.pack(self.model)
        gradients = reinforce.Gradient()
        direct, recorded = np.random.default_rng(18), np.random.default_rng(18)
        for frame in (visible(combat_frame()), picker(("A", "B")), visible(frame_for()),
                      picker(("A",), optional=False)):
            d = act.encode_act(frame, model=self.model)
            self.assertEqual(d.sample(self.model, direct), d.sample(self.model, recorded, gradient=gradients))
        self.assertEqual(gradients.decisions, 3)
        self.assertEqual(direct.random(), recorded.random())
        gradients.validate()
        self.assertEqual(act.pack(self.model), old)
        adapted = reinforce.adapt(self.model, gradients, reinforce.Gradient(), 750, 200)
        self.assertNotEqual(act.pack(adapted), old)
        self.assertEqual(act.pack(self.model), old)
        for a, b in zip(self.model._parameters(), adapted._parameters(), strict=True):
            self.assertFalse(np.shares_memory(a, b))
            self.assertTrue(b.flags.writeable)
        for name in ("_w1", "_b1", "_embeddings"):
            np.testing.assert_array_equal(getattr(self.model, name), getattr(adapted, name))

    def test_shared_scorer_learns_even_when_done_slot_is_masked(self):
        frame = card_prompt(3, lo=2, hi=3, selected=("1",))
        frame["observation"]["outstanding_choice"]["options"][2]["model_id"] = "DEFEND"
        d = act.encode_act(frame, model=self.model)
        self.assertFalse(d.mask[act.MENU])
        self.assertFalse(d.mask[act.MENU + 2])
        g = reinforce.Gradient()
        picked = d.slots.index(d.sample(self.model, np.random.default_rng(4), gradient=g))
        self.assertTrue(d.mask[picked])
        self.assertTrue(np.any(g.values[act.MENU, :-1]))
        after = reinforce.adapt(self.model, g, reinforce.Gradient(), 500, 0)
        p = after.probabilities(d.vector, d.mask)
        self.assertGreater(p[picked], self.model.probabilities(d.vector, d.mask)[picked])
        np.testing.assert_array_equal(p[~d.mask], 0)

    def test_better_outcome_raises_relative_probability_and_ties_do_nothing(self):
        d = act.encode_act(picker(("A", "B"), optional=False), model=self.model)
        rng = np.random.default_rng(0)
        samples = {}
        for _ in range(25):
            g = reinforce.Gradient()
            samples[d.sample(self.model, rng, gradient=g)] = g
        self.assertEqual(len(samples), 2)
        (winner, first), (_, second) = samples.items()
        slot = d.slots.index(winner)
        before = self.model.probabilities(d.vector, d.mask)[slot]
        adapted = reinforce.adapt(self.model, first, second, 1250, 0)
        self.assertGreater(adapted.probabilities(d.vector, d.mask)[slot], before)
        self.assertEqual(act.pack(reinforce.adapt(self.model, second, first, 0, 1250)), act.pack(adapted))
        tied = reinforce.adapt(self.model, first, second, 500, 500)
        self.assertEqual(act.pack(tied), act.pack(self.model))
        self.assertIsNot(tied, self.model)

    def test_gradient_sums_all_nonforced_actions_and_bounds_the_update(self):
        d = act.encode_act(visible(combat_frame()), model=self.model)
        single, many = reinforce.Gradient(), reinforce.Gradient()
        for grad, times in ((single, 1), (many, 40)):
            for _ in range(times):
                d.sample(self.model, np.random.default_rng(12), gradient=grad)
        self.assertEqual(many.decisions, 40)
        np.testing.assert_allclose(many.values, 40 * single.values, atol=1e-13, rtol=0)
        values = many.values.copy()
        trained = reinforce.adapt(self.model, many, single, 2000, 0)
        change = np.column_stack((trained._w2 - self.model._w2, trained._b2 - self.model._b2))
        self.assertAlmostEqual(np.linalg.norm(change), 0.05 * np.tanh(2))
        np.testing.assert_array_equal(many.values, values)

    def test_rejects_invalid_evidence_and_legacy_policies(self):
        empty = reinforce.Gradient()
        old = act.pack(self.model)
        for invalid in (True, 1.0, -1, None):
            with self.assertRaises(ValueError):
                reinforce.adapt(self.model, empty, empty, invalid, 1)
        for g in (reinforce.Gradient(decisions=True), reinforce.Gradient(decisions=-1),
                  reinforce.Gradient(values=np.zeros((1, 1))),
                  reinforce.Gradient(values=empty.values.astype(np.float32))):
            with self.assertRaises(ValueError):
                reinforce.adapt(self.model, g, empty, 1, 1)
        for value in (np.nan, np.inf, 3):
            g = reinforce.Gradient(decisions=1)
            g.values[0, 0] = value
            with self.assertRaises(ValueError):
                reinforce.adapt(self.model, empty, g, 1, 0)
        self.assertEqual(act.pack(self.model), old)
        for embeddings in (False, True):
            model = act.policy(1, embeddings=embeddings)
            decision = act.encode_act(visible(combat_frame()), model=model)
            with self.assertRaises(ValueError):
                decision.sample(model, np.random.default_rng(1), gradient=empty)
            with self.assertRaises(ValueError):
                reinforce.adapt(model, empty, empty, 1, 0)
            self.assertEqual(empty.decisions, 0)
