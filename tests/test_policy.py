import unittest

import numpy as np

from src.training.policy import NeuralPolicy


class NeuralPolicyTests(unittest.TestCase):
    def setUp(self):
        self.policy = NeuralPolicy(2, 3, seed=42, hidden_size=4)
        self.x = np.array([0.25, -0.75])
        self.mask = np.array([True, False, True])

    def parameters(self):
        p = self.policy
        return p._w1, p._b1, p._w2, p._b2

    def test_seed_reproduces_initialization_and_updates(self):
        first, second, other = [NeuralPolicy(2, 3, seed=s) for s in (7, 7, 8)]
        initial = first.probabilities(self.x, self.mask)
        self.assertFalse(np.array_equal(initial, other.probabilities(self.x, self.mask)))
        for policy in (first, second):
            np.testing.assert_array_equal(policy.probabilities(self.x, self.mask), initial)
            policy.update(self.x, self.mask, 2, 1.5)
        np.testing.assert_array_equal(first.probabilities(self.x, self.mask),
                                      second.probabilities(self.x, self.mask))

    def test_softmax_uses_only_legal_logits_and_handles_large_values(self):
        self.policy._b2[:] = [1000, 5000, 1001]
        probs = self.policy.probabilities(np.zeros(2), self.mask)
        np.testing.assert_allclose(probs, np.array([1, 0, np.e]) / (1 + np.e))
        self.assertEqual(probs[1], 0.0)
        self.assertAlmostEqual(probs.sum(), 1.0)

    def test_advantage_direction(self):
        for advantage in (1.0, -1.0):
            with self.subTest(advantage=advantage):
                policy = NeuralPolicy(2, 3, seed=0)
                before = policy.probabilities(self.x, self.mask)
                policy.update(self.x, self.mask, np.int64(2), advantage)
                after = policy.probabilities(self.x, self.mask)
                self.assertGreater(advantage * (after[2] - before[2]), 0)
                self.assertEqual(after[1], 0.0)

    def test_zero_advantage_and_forced_choice_do_not_change_parameters(self):
        before = [p.copy() for p in self.parameters()]
        self.policy.update(self.x, self.mask, 0, 0.0)
        forced = np.array([False, True, False])
        np.testing.assert_array_equal(self.policy.probabilities(self.x, forced), [0, 1, 0])
        self.policy.update(self.x, forced, 1, -3.0)
        for old, new in zip(before, self.parameters()):
            np.testing.assert_array_equal(old, new)

    def test_step_matches_numerical_log_probability_gradient_in_both_layers(self):
        advantage, rate, eps = -1.25, 0.07, 1e-6

        def objective():
            return advantage * np.log(self.policy.probabilities(self.x, self.mask)[2])

        expected = []
        for param in self.parameters():
            grad = np.empty_like(param)
            for index in np.ndindex(param.shape):
                value = param[index]
                param[index] = value + eps
                plus = objective()
                param[index] = value - eps
                minus = objective()
                param[index] = value
                grad[index] = (plus - minus) / (2 * eps)
            expected.append(param + rate * grad)
        self.policy.update(self.x, self.mask, 2, advantage, learning_rate=rate)
        for actual, target in zip(self.parameters(), expected):
            np.testing.assert_allclose(actual, target, rtol=0, atol=1e-9)

    def test_invalid_configuration(self):
        for args in [(0, 3, 4, 1), (2, -1, 4, 1), (2, 3, 0, 1),
                     (2.5, 3, 4, 1), (2, 3, True, 1), (2, 3, 4, None)]:
            inputs, actions, hidden, seed = args
            with self.subTest(args=args), self.assertRaises(ValueError):
                NeuralPolicy(inputs, actions, hidden_size=hidden, seed=seed)

    def test_invalid_inputs_leave_parameters_unchanged(self):
        before = [p.copy() for p in self.parameters()]
        cases = [
            dict(observation=x) for x in (
                self.x[:1], self.x[None, :], np.array([np.nan, 1]),
                np.array([0, np.inf]), self.x.astype(complex),
            )
        ]
        cases.extend(dict(legal_mask=m) for m in (
            self.mask[:2], self.mask[:, None], self.mask.astype(int), np.zeros(3, bool),
        ))
        cases.extend(dict(action=a) for a in (-1, 1, 3, False, 0.0))
        cases.extend(dict(advantage=a) for a in (np.inf, np.nan, np.array([1.0])))
        cases.extend(dict(learning_rate=r) for r in (-0.1, np.inf, np.nan))
        cases.append(dict(advantage=1e308, learning_rate=1e308))
        valid = dict(observation=self.x, legal_mask=self.mask, action=0, advantage=1.0)
        for invalid in cases:
            args = valid | invalid
            with self.subTest(invalid=invalid):
                if "observation" in invalid or "legal_mask" in invalid:
                    with self.assertRaises(ValueError):
                        self.policy.probabilities(args["observation"], args["legal_mask"])
                with self.assertRaises(ValueError):
                    self.policy.update(**args)
                for old, new in zip(before, self.parameters()):
                    np.testing.assert_array_equal(old, new)
