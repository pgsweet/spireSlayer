"""Synthetic V7 combat checks. No game actions, labels or learned strategy required."""
from unittest import TestCase

import numpy as np

from src.training import act_embeddings, act_policy as act, attention, ppo, ppo_net
from tests.test_act_policy import visible
from tests.test_linked_policy import combat_frame
from tests.test_ppo_math import frames
from tests.test_room_choices import action

_ADDED = tuple(name for name in attention.COMBAT_SHAPES if name not in attention.CONTEXT_SHAPES)


def untargeted(repeats=(3, 1)):
    frame = visible(combat_frame())
    battle = frame["observation"]["combat"]
    battle["playable_targets"][0] = None
    frame["legal_actions"][:] = [a for a in frame["legal_actions"] if a["action_id"] in ("block", "end")]
    for enemy, damage, hits in zip(battle["creatures"][1:], (6, 18), repeats, strict=True):
        enemy["hp"] = 25
        enemy["next_move"] = dict(intents=[dict(intent_type="Attack", damage=damage, repeats=hits)])
    return frame


class CombatAttentionTests(TestCase):
    def setUp(self):
        self.actor = act.CombatPolicy(17)

    def scores(self, frame, model=None):
        model = model or self.actor
        decision = act.encode_act(frame, campaign=True, model=model)
        p = model.probabilities(decision.vector, decision.mask)
        self.assertFalse(p[~decision.mask].any())
        return {key: p[i] for i, key in enumerate(decision.slots) if key is not None}

    def test_attack_and_repeat_pairings_survive_without_targeted_actions(self):
        before, after = untargeted(), untargeted((1, 3))
        legacy = act.ContextPolicy(17)
        self.assertEqual(self.scores(before, legacy), self.scores(after, legacy))
        self.assertGreater(abs(self.scores(before)["block"] - self.scores(after)["block"]), 1e-9)

    def test_upgrade_stays_with_its_card_even_for_unplayable_cards(self):
        before, after = untargeted(), untargeted()
        for frame, upgraded in ((before, 0), (after, 2)):
            cards = frame["observation"]["combat"]["piles"][0]["cards"]
            cards[2]["model_id"] = "OTHER"
            cards[upgraded]["upgrades"] = 1
        legacy = act.ContextPolicy(17)
        self.assertEqual(self.scores(before, legacy), self.scores(after, legacy))
        self.assertGreater(abs(self.scores(before)["block"] - self.scores(after)["block"]), 1e-9)

    def test_targeted_interaction_follows_card_and_enemy_including_overflow(self):
        frame = visible(combat_frame())
        obs = frame["observation"]
        battle = obs["combat"]
        foes = battle["creatures"]
        foes.extend(dict(foes[1], combat_id=i, block=i) for i in range(13, 17))
        battle["playable_targets"][0].append(16)
        obs["visible"]["potions"] = [None] * 9 + ["P"]
        frame["legal_actions"].extend([
            action("sixth", "play_card", instance_id="a", card_id=17, target_id=16),
            action("drink", "use_potion", slot=9, model_id="P", target_id=16)])
        # Remove the older target projection. The V7 action path alone
        # can distinguish the same card applied to foes with different HP or block.
        self.actor.token.fill(0)
        original = self.scores(frame)
        self.assertNotAlmostEqual(original["left"], original["right"])
        self.assertNotAlmostEqual(original["left"], original["sixth"])
        battle["piles"][0]["cards"].reverse()
        battle["playable_targets"].reverse()
        foes[1:] = reversed(foes[1:])
        frame["legal_actions"].reverse()
        swapped = self.scores(frame)
        self.assertEqual(original.keys(), swapped.keys())
        for key in original:
            self.assertAlmostEqual(original[key], swapped[key], places=12)
        self.actor.combat_key.fill(0)
        identical = self.scores(frame)
        self.assertAlmostEqual(identical["left"], identical["right"], places=14)

    def test_upgrade_preserves_trained_state_and_zeroes_only_new_moments_and_critic_columns(self):
        old = ppo.initialize(act.ContextPolicy(77))
        old.step = 91
        rng = np.random.default_rng(3)
        for array in (*old.first, *old.second, old.critic):
            array[:] = rng.random(array.shape)
        original = ppo.pack(old)
        new = ppo.upgrade_combat(old)
        self.assertEqual(new.step, old.step)
        self.assertEqual(ppo.pack(ppo.unpack(ppo.pack(new))), ppo.pack(new))
        for before, after in ((old.first, new.first), (old.second, new.second), (old.parameters(), new.parameters())):
            for a, b in zip(before[:-1], after[:len(before)-1], strict=True):
                np.testing.assert_array_equal(a, b)
                self.assertFalse(np.shares_memory(a, b))
            np.testing.assert_array_equal(before[-1], after[-1][:, :8])
            self.assertFalse(after[-1][:, 8:].any())
            self.assertFalse(np.shares_memory(before[-1], after[-1]))
        for moments in (new.first, new.second):
            self.assertFalse(any(m.any() for m in moments[len(old.first)-1:-1]))
        self.assertEqual(ppo.pack(old), original)
        for wrong in (new, ppo.initialize(act.AttentionPolicy(77))):
            with self.assertRaisesRegex(ValueError, "Only V6"):
                ppo.upgrade_combat(wrong)

    def test_upgraded_actor_learns_from_combat_and_preserves_noncombat_batch(self):
        legacy = ppo.initialize(act.ContextPolicy(17))
        state = ppo.upgrade_combat(legacy)
        for frame in frames():
            self.assertEqual(self.scores(frame, state.actor), self.scores(frame, legacy.actor))
            sample = ppo_net.encode(state, frame, frame["legal_actions"][0]["action_id"])
            batch = attention.Batch(state, [sample])
            dl = -batch.probs
            dl[batch.actions] += 1
            derivatives = batch.backward(dl, np.zeros(1), np.zeros_like(batch.outcomes))
            gradients = dict(zip([*attention.COMBAT_SHAPES, "critic"], derivatives, strict=True))
            for name in _ADDED:
                expected = bool(batch.combat.size) and name in attention.COMBAT_OUTPUTS
                self.assertEqual(gradients[name].any(), expected, name)

    def test_mixed_batch_gradients_include_unplayable_cards_and_all_critic_columns(self):
        rng = np.random.default_rng(43)
        state = ppo.initialize(self.actor)
        state.critic[:] = rng.normal(0, 0.1, state.critic.shape)
        fs = frames() + [untargeted()]
        fs[-1]["observation"]["combat"]["piles"][0]["cards"][2]["model_id"] = "OTHER"
        samples = [ppo_net.encode(state, f, f["legal_actions"][0]["action_id"]) for f in fs]
        weights = rng.normal(size=(len(fs), 11))

        def objective():
            batch = attention.Batch(state, samples)
            predictions = np.column_stack((batch.values, batch.outcomes))
            return np.log(batch.probs[batch.actions]).sum() + (predictions * weights).sum()

        batch = attention.Batch(state, samples)
        np.testing.assert_allclose(batch.probs, batch.old, atol=1e-13, rtol=0)
        dl = -batch.probs
        dl[batch.actions] += 1
        derivatives = batch.backward(dl, weights[:, 0], weights[:, 1:])
        gradients = dict(zip([*attention.COMBAT_SHAPES, "critic"], derivatives, strict=True))

        def check(name, matrix, gradient, eps=1e-6):
            self.assertTrue(gradient.any(), name)
            for i in np.argsort(abs(gradient).ravel())[-2:]:
                original = matrix.flat[i]
                matrix.flat[i] = original + eps
                high = objective()
                matrix.flat[i] = original - eps
                low = objective()
                matrix.flat[i] = original
                self.assertAlmostEqual((high - low) / (2 * eps), gradient.flat[i], msg=name,
                                       delta=2e-5 if eps > 1e-6 else 1e-7)

        for name in _ADDED:
            check(name, getattr(state.actor, name), gradients[name])
        # A card used for several targets and one referenced only by the hand pool.
        for card in ("STRIKE_IRONCLAD", "OTHER"):
            row = act_embeddings._indices(card)[0]
            check(card, state.actor._embeddings[act.CARD, row], gradients["_embeddings"][act.CARD, row], 0.002)
