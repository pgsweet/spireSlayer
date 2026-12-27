"""Offline update, restart, cancellation, and integrity checks for PPO."""

from hashlib import sha256
from math import sqrt
from threading import Event
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np

from src.training import act_policy as act, ppo
from tests.test_menu_policy import picker
from tests.test_ppo_math import frames


class PPOTests(TestCase):
    def setUp(self):
        self.actor = act.policy(72, embeddings=True, shared_menu=True)
        self.state = ppo.initialize(self.actor)
        self.path = [(f, f["legal_actions"][0]["action_id"], n * 25) for n, f in enumerate(frames())]

    def test_shared_adam_scratch_matches_reference_for_clipped_and_small_gradients(self):
        state = ppo.initialize(act.ActionPolicy(71))
        ref = ppo.unpack(ppo.pack(state))
        scratch = np.full(max(p.size for p in state.parameters()), np.nan)
        rng = np.random.default_rng(2)
        for sigma in (1., 1e-5, 0.):
            grads = [rng.normal(0, sigma, size=p.shape) for p in state.parameters()]
            norm = sqrt(sum((g * g).sum() for g in grads))
            ref.step += 1
            correction = sqrt(1 - .999 ** ref.step)
            rate = ppo.LEARNING_RATE * correction / (1 - .9 ** ref.step)
            for p, g, m, v in zip(ref.parameters(), grads, ref.first, ref.second, strict=True):
                clipped = g * (ppo.MAX_NORM / max(norm, ppo.MAX_NORM))
                m[:] = .9 * m + .1 * clipped
                v[:] = .999 * v + .001 * clipped ** 2
                p -= rate * m / (np.sqrt(v) + 1e-5 * correction)
            ppo._adam(state, grads, scratch)
            self.assertEqual(ppo.pack(state), ppo.pack(ref))

    def test_learner_updates_all_layers_and_restart_is_exact(self):
        before = ppo.pack(self.state)
        self.assertEqual(len(before), ppo.STATE_BYTES)
        self.assertEqual(ppo.pack(ppo.unpack(before)), before)
        data = [self.path, self.path[::-1]]
        updated, metrics = ppo.update(self.state, data, [17, 1], Event())
        self.assertEqual(ppo.pack(self.state), before)
        self.assertEqual(ppo.pack(ppo.initialize(self.actor)), before)
        self.assertEqual(metrics["decisions"], 2 * len(self.path))
        self.assertEqual(set(metrics), {"policy_loss", "value_loss", "entropy", "kl", "decisions"})
        self.assertGreater(metrics["value_loss"], 0)
        self.assertGreater(metrics["entropy"], 0)
        self.assertGreaterEqual(metrics["kl"], 0)
        self.assertGreater(updated.step, 0)
        for p, u in zip(self.state.parameters(), updated.parameters(), strict=True):
            self.assertFalse(np.shares_memory(p, u))
            self.assertFalse(np.array_equal(p, u))
        for table, new in zip(self.actor._embeddings, updated.actor._embeddings, strict=True):
            self.assertFalse(np.array_equal(table, new))

        resumed = ppo.unpack(ppo.pack(updated))
        direct, a = ppo.update(updated, data, [17, 2], Event())
        again, b = ppo.update(resumed, data, [17, 2], Event())
        self.assertEqual(a, b)
        self.assertEqual(ppo.pack(direct), ppo.pack(again))

    def test_preference_follows_outcome_on_the_same_offer(self):
        f = picker(("A", "B"), optional=False)
        a, b = (x["action_id"] for x in f["legal_actions"])
        d = act.encode_act(f, model=self.actor)
        slot = d.slots.index(a)

        def probability(state):
            decision = act.encode_act(f, model=state.actor)
            return state.actor.probabilities(decision.vector, decision.mask)[slot]

        up, _ = ppo.update(self.state, [[(f, a, 500)], [(f, b, 0)]], 1, Event())
        down, _ = ppo.update(self.state, [[(f, a, 0)], [(f, b, 500)]], 1, Event())
        self.assertGreater(probability(up), probability(self.state))
        self.assertLess(probability(down), probability(self.state))

    def test_kl_guard_finishes_the_first_epoch_before_stopping(self):
        # A very small budget should still let the learner use all seven decisions.
        with patch.object(ppo, "MINIBATCH", 4), patch.object(ppo, "MAX_KL", 1e-10):
            updated, metrics = ppo.update(self.state, [self.path], 17, Event())
        self.assertEqual(updated.step, 2)
        self.assertGreater(metrics["kl"], 1e-10)

    def test_invalid_trajectories_and_cancellation_cannot_change_parameters(self):
        before = ppo.pack(self.state)
        frame, action, reward = self.path[0]
        forced = picker(("A",), optional=False)
        for row in ((frame, "missing", reward), (frame, None, reward), (frame, action, True),
                    (frame, action, -1), (frame, action, np.nan), (None, action, reward),
                    (forced, forced["legal_actions"][0]["action_id"], 10)):
            with self.assertRaises(ValueError):
                ppo.update(self.state, [self.path, [row]], 42, Event())
        for data in ([], [[]], [self.path, []]):
            with self.assertRaises(ValueError):
                ppo.update(self.state, data, 42, Event())
        # Cancel after a minibatch on the private working copy.
        stop = Mock()
        stop.is_set.side_effect = [False] * (len(self.path) + 3) + [True]
        with self.assertRaises(InterruptedError):
            ppo.update(self.state, [self.path], 42, stop)
        self.assertEqual(ppo.pack(self.state), before)

    def test_checkpoint_integrity_bounds_and_invalid_optimizer(self):
        data = ppo.pack(self.state)
        for bad in (data[:-1], data + b"!", b"x" + data[1:], data[:-32] + bytes(32), bytearray(data)):
            with self.assertRaises(ValueError):
                ppo.unpack(bad)
        for value in (-1.0, np.nan, np.inf):
            raw = data[:-40] + np.array([value], dtype="<f8").tobytes()
            with self.assertRaises(ValueError):
                ppo.unpack(raw + sha256(raw).digest())
        self.state.critic[0] = np.nan
        with self.assertRaises(ValueError):
            ppo.pack(self.state)
        for model in (act.policy(1), act.policy(1, embeddings=True)):
            with self.assertRaises(ValueError):
                ppo.initialize(model)
