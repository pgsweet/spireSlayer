"""The singleton attention fast path must agree exactly with general minibatch routing."""

from unittest import TestCase
from unittest.mock import patch

import numpy as np

from src.training import act_policy as act, attention, ppo, ppo_net
from tests.test_act_policy import card_prompt
from tests.test_event_regressions import sphere
from tests.test_ppo_math import frames
from tests.test_v10_policy import _rest


class AttentionGatherTests(TestCase):
    def test_v10_singleton_strided_inference_and_gradients(self):
        rng = np.random.default_rng(971)
        state = ppo.initialize(act.V10Policy(101))
        for weight in (state.critic, state.turn):
            weight[:] = rng.normal(0, 0.1, weight.shape)
        for frame in (*frames(), sphere("Small"), card_prompt(127), _rest(79), _rest(80)):
            with self.subTest(kind=frame["observation"]["decision"]["kind"]):
                decision = act.encode_act(frame, model=state.actor, campaign=True)
                x = np.full((1, state.actor.inputs * 2), np.nan, dtype=np.float32)[:, ::2]
                x[0] = decision.vector
                mask = decision.mask[None]
                sample = ppo_net.encode(state, frame, frame["legal_actions"][0]["action_id"])
                with patch.object(attention, "_routes", attention._batch_routes):
                    reference = attention.Forward(state.actor, x, mask)
                    general = attention.Batch(state, [sample])
                direct = attention.Forward(state.actor, x, mask)
                single = attention.Batch(state, [sample])
                for attr in ("inputs", "tokens", "gauges", "interaction", "hidden", "probs"):
                    np.testing.assert_array_equal(getattr(direct, attr), getattr(reference, attr))
                np.testing.assert_array_equal(x[0], decision.vector)
                gradients = [rng.normal(size=v.shape) for v in (general.probs, general.values, general.outcomes)]
                for actual, expected in zip(single.backward(*gradients), general.backward(*gradients), strict=True):
                    np.testing.assert_array_equal(actual, expected)
