"""V6 preserves existing actors on upgrade and learns from visible context."""
from copy import deepcopy
from unittest import TestCase

import numpy as np

from src.training import act_policy as act, attention, decision_context, ppo, ppo_net
from tests.test_act_menus import rest
from tests.test_act_policy import visible
from tests.test_ppo_math import frames
from tests.test_room_choices import rewards


def offer():
    f = visible(rewards())
    gold, cards = f["observation"]["room_rewards"]["rewards"]
    gold["amount"] = 20
    cards["options"][0]["upgrades"] = 1
    f["observation"]["visible"]["upcoming"] = ["Elite", "Shop"]
    return f


class ContextPolicyTests(TestCase):
    def setUp(self):
        self.actor = act.ContextPolicy(17)

    def scores(self, f, model=None):
        model = self.actor if model is None else model
        n = f["observation"]["run"].get("act_index", 0)
        d = act.encode_act(f, act_index=n, model=model, campaign=True)
        return model.probabilities(d.vector, d.mask)

    def test_visible_context_changes_scores_but_never_legality(self):
        original = offer()
        reference = self.scores(original)
        v5 = act.AttentionPolicy(17)
        for field, value in (("act", 1), ("gold", 0), ("levels", 0), ("next", ["Monster"])):
            f = deepcopy(original)
            o = f["observation"]
            if field == "act":
                o["run"]["act_index"] = value
            elif field == "gold":
                o["room_rewards"]["rewards"][0]["amount"] = value
            elif field == "levels":
                o["room_rewards"]["rewards"][1]["options"][0]["upgrades"] = value
            else:
                o["visible"]["upcoming"] = value
            scores = self.scores(f)
            np.testing.assert_array_equal(scores > 0, reference > 0)
            self.assertGreater(np.linalg.norm(scores - reference), 1e-7, field)
            np.testing.assert_array_equal(self.scores(f, v5), self.scores(original, v5))

    def test_unknown_is_distinct_from_zero_and_invalid_values_are_rejected(self):
        f = offer()
        gold = f["observation"]["room_rewards"]["rewards"][0]
        del gold["amount"]
        unknown = self.scores(f)
        gold["amount"] = 0
        self.assertFalse(np.array_equal(unknown, self.scores(f)))
        for invalid in (-1, True, 0.5, "0"):
            gold["amount"] = invalid
            with self.assertRaises(ValueError):
                self.scores(f)
        for invalid in (["Wrong"], ["Elite"] * 8, "Shop", [3]):
            f = visible(rest())
            f["observation"]["visible"]["upcoming"] = invalid
            with self.assertRaises(ValueError):
                self.scores(f)

    def test_upgrade_details_follow_the_selected_offer(self):
        def detail(action, obs, **params):
            result = np.zeros(decision_context.DETAIL)
            decision_context.offer(result, obs, action, params)
            return result.tolist()

        shop = dict(shop=dict(entries=[{}, dict(upgrades=2)]))
        self.assertEqual(detail("buy_shop", shop, entry_kind="card", entry_index=1), [0, 0, 2, 1])
        choice = dict(outstanding_choice=dict(options=[dict(option_id="a", upgrades=4),
                      dict(option_id="b", cards=[dict(upgrades=1), dict(upgrades=2)])]))
        self.assertEqual(detail("choose_option", choice, option_ids=["b"]), [0, 0, 3, 1])
        card = dict(kind="card", cards=["A", "B"], upgrades=[2, 0])
        linked = dict(outstanding_rewards=dict(rewards=[dict(children=[card, dict(kind="gold", amount=35)])]))
        def select(i):
            return detail("choose_custom_reward", linked, reward_index=0, child_index=i, option_index=1-i)
        self.assertEqual(select(0), [0, 0, 0, 1])
        self.assertEqual(select(1), [0.35, 1, 0, 0])
        card["upgrades"].pop()
        with self.assertRaises(ValueError):
            select(0)

    def test_individual_upgrades_survive_pooling_without_deck_order(self):
        f = visible(rest())
        deck = f["observation"]["visible"]["deck"]
        deck[:] = [dict(model_id="X", upgrades=i) for i in (0, 2)]
        ref = self.scores(f)
        deck.reverse()
        np.testing.assert_array_equal(ref, self.scores(f))
        for card in deck:
            card["upgrades"] = 1
        self.assertFalse(np.array_equal(ref, self.scores(f)))

    def test_upgrade_preserves_probabilities_moments_and_independent_reload(self):
        state = ppo.initialize(act.AttentionPolicy(138))
        rng = np.random.default_rng(78)
        state.step = 100
        for x in (*state.first, *state.second, state.critic):
            x[:] = rng.random(x.shape)
        prior = ppo.pack(state)
        new = ppo.upgrade(state)
        self.assertEqual(new.step, 100)
        for before, after in zip((state.first, state.second), (new.first, new.second)):
            for a, b in zip(before[:-1], after[:len(before)-1], strict=True):
                np.testing.assert_array_equal(a, b)
            np.testing.assert_array_equal(before[-1], after[-1][:, :4])
            self.assertFalse(after[-1][:, 4:].any())
        for f in frames() + [offer()]:
            np.testing.assert_array_equal(self.scores(f, state.actor), self.scores(f, new.actor))
        self.assertEqual(act.version(new.actor), 6)
        self.assertEqual(ppo.pack(ppo.unpack(ppo.pack(new))), ppo.pack(new))
        new.actor.context[0] *= 0
        self.assertEqual(ppo.pack(state), prior)
        with self.assertRaises(ValueError):
            ppo.upgrade(new)
        with self.assertRaises(ValueError):
            act.unpack(act.pack(self.actor)[:-1])

    def test_minibatches_clear_prior_inputs_and_gradients_on_workspace_reuse(self):
        for model in (self.actor, act.AttentionPolicy(4)):
            state = ppo.initialize(model)
            fs = frames() + [offer()]
            samples = [ppo_net.encode(state, f, f["legal_actions"][0]["action_id"]) for f in fs]
            workspace = np.full((len(fs), model.inputs), np.nan)
            for rows in (samples, samples[-2:], samples[::-1]):
                fresh = attention.Batch(state, rows)
                reused = attention.Batch(state, rows, workspace=workspace)
                self.assertTrue(np.shares_memory(reused.scratch, workspace))
                np.testing.assert_array_equal(fresh.probs, reused.probs)
                np.testing.assert_array_equal(fresh.hidden, reused.hidden)
                args = [np.ones_like(a) for a in (fresh.probs, fresh.values, fresh.outcomes)]
                for a, b in zip(fresh.backward(*args), reused.backward(*args), strict=True):
                    np.testing.assert_array_equal(a, b)

    def test_joint_forward_and_auxiliary_gradient(self):
        state = ppo.initialize(self.actor)
        rng = np.random.default_rng(1234)
        state.critic[:] = rng.normal(0, 0.1, state.critic.shape)
        fs = frames() + [offer(), visible(rest())]
        samples = [ppo_net.encode(state, f, f["legal_actions"][0]["action_id"]) for f in fs]
        labels = rng.integers(2, size=(len(fs), 7)).astype(float)
        labels[:, [3, 6]] = rng.random((len(fs), 2))
        labels[1:, 0] = -1
        labels[0, 3:6] = -1
        advantage, target = rng.normal(size=(2,len(fs)))
        batch = attention.Batch(state, samples)
        np.testing.assert_allclose(batch.old, batch.probs, atol=1e-13, rtol=0)
        def compute(grad=False):
            b = attention.Batch(state, samples)
            metrics, dl, dv = ppo._loss(b, advantage, target)
            loss, aux = ppo._outcome_loss(b.outcomes, labels)
            self.assertFalse(aux[labels == -1].any())
            if grad:
                return b.backward(dl, dv, aux)
            return metrics[0] + ppo.VALUE_WEIGHT*metrics[1] - ppo.ENTROPY_BONUS*metrics[2] + ppo.OUTCOME_WEIGHT*loss
        for param, grad in zip(state.parameters(), compute(True), strict=True):
            self.assertEqual(param.shape, grad.shape)
            self.assertTrue(grad.any())
            eps = 0.002 if param is state.actor._embeddings else 1e-6
            for ix in np.argsort(abs(grad).ravel())[-2:]:
                original = param.flat[ix]
                param.flat[ix] = original + eps
                hi = compute()
                param.flat[ix] = original - eps
                lo = compute()
                param.flat[ix] = original
                self.assertAlmostEqual((hi-lo)/(2*eps), grad.flat[ix], delta=2e-5 if eps>1e-6 else 1e-7)
