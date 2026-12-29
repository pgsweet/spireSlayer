"""Check that the average is an independent, evaluation-only V10 policy."""

from contextlib import nullcontext
from unittest import TestCase
from unittest.mock import Mock

import numpy as np

from src.training import act_policy, ppo
from tests.check_focused_continuation import average, frozen


class AveragingTests(TestCase):
    def test_every_actor_parameter_is_averaged_without_mutating_inputs(self):
        actors = [act_policy.V10Policy(i) for i in range(4)]
        for i, actor in enumerate(actors):
            actor.gauge_query.fill(i)
            for param in actor._parameters():
                param.flags.writeable = False
        before = list(map(act_policy.pack, actors))
        result = average(actors)
        for value, *inputs in zip(result._parameters(), *(a._parameters() for a in actors), strict=True):
            np.testing.assert_allclose(value, np.mean(inputs, axis=0), rtol=1.e-14, atol=1.e-14)
            self.assertFalse(any(np.shares_memory(value, p) for p in inputs))
        self.assertEqual(list(map(act_policy.pack, actors)), before)
        for bad in (actors[:3], [*actors[:3], act_policy.ActionPolicy(10)]):
            with self.assertRaises(ValueError):
                average(bad)

    def test_require_exact_complete_same_run_and_verified_state(self):
        state = ppo.initialize(act_policy.V10Policy(7))
        payload = ppo.pack(state)
        db = Mock()
        snapshot = Mock()
        snapshot._snapshot.side_effect = lambda: nullcontext((db, (83, state, [dict(focused=True)] * 200,
                                                                     [dict(update=200)])))
        checkpoints = [(n, act_policy.pack(state.actor)) for n in (125, 150, 175, 200)]
        db.execute.return_value = checkpoints
        current, mean = frozen(snapshot, 83, 100, payload)
        self.assertEqual(act_policy.pack(current), act_policy.pack(mean))
        for run, start, expected in ((82, 100, payload), (83, 75, payload), (83, 100, b"wrong")):
            with self.assertRaises(ValueError):
                frozen(snapshot, run, start, expected)
        db.execute.return_value = checkpoints[1:]
        with self.assertRaisesRegex(ValueError, "retained"):
            frozen(snapshot, 83, 100, payload)
