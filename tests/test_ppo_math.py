"""Numerical checks across ordinary actions, shared menus and reused embedding rows."""

from pickle import dumps, loads
from unittest import TestCase

import numpy as np

from src.training import act_policy as act, ppo, ppo_net
from tests.test_act_map import frame_for
from tests.test_act_menus import shop, treasure
from tests.test_act_policy import card_prompt, visible
from tests.test_event_regressions import sphere
from tests.test_linked_policy import combat_frame
from tests.test_menu_policy import picker
from tests.test_room_choices import action, rewards


def frames():
    selected = card_prompt(4, lo=2, hi=3, selected=("1",))
    selected["observation"]["outstanding_choice"]["options"][1]["model_id"] = "MASKED"
    combat = visible(combat_frame())
    inventory = combat["observation"]["visible"]
    inventory["deck"] *= 4
    inventory["relics"].extend(("ANCHOR", "X"))
    return [combat, visible(frame_for()), picker(("A", "B", "C")), selected,
            visible(shop()), visible(treasure()), visible(rewards())]


class MathTests(TestCase):
    def setUp(self):
        self.state = ppo.initialize(act.policy(2, embeddings=True, shared_menu=True))
        self.rng = np.random.default_rng(113)
        self.state.critic[:] = self.rng.normal(0, 0.3, len(self.state.critic))
        self.frames = frames()
        self.samples = [ppo_net.encode(self.state, f, f["legal_actions"][0]["action_id"]) for f in self.frames]
        self.batch = ppo_net.Batch(self.state, self.samples)

    def test_v10_frozen_replay_matches_single_decisions_in_order_and_across_chunks(self):
        state = ppo.initialize(act.V10Policy(17))
        state.critic[:] = self.rng.normal(0, .1, state.critic.shape)
        combat = self.frames[0]
        enemies = combat["observation"]["combat"]["creatures"]
        enemies.extend(dict(enemies[1], combat_id=i) for i in range(13, 17))
        combat["observation"]["combat"]["playable_targets"][0].append(16)
        combat["legal_actions"].append(action("sixth", "play_card", instance_id="a", card_id=17, target_id=16))
        frames = [*self.frames, sphere("Small"), card_prompt(127)]
        path = [(f, f["legal_actions"][-1]["action_id"], 11) for f in frames]
        reference = [ppo_net.encode(state, frame, action_id) for frame, action_id, _ in path]
        sequence = (path * 8)[:65]
        got = ppo_net.encode_v10(state, sequence)
        self.assertEqual(len(got), len(sequence))
        for i, sample in enumerate(got):
            expected = reference[i % len(path)]
            self.assertEqual(sample.refs, expected.refs)
            self.assertEqual(sample.action, expected.action)
            for key in ("mask", "cols", "values"):
                np.testing.assert_array_equal(getattr(sample, key), getattr(expected, key))
            np.testing.assert_allclose(sample.old, expected.old, atol=1e-14, rtol=0)
            self.assertAlmostEqual(sample.value, expected.value, places=13)
        with self.assertRaisesRegex(ValueError, "nonforced legal"):
            ppo_net.encode_v10(state, [*sequence, (combat, "missing", 0)])

    def test_batched_readout_matches_exact_inference_after_reembedding(self):
        np.testing.assert_allclose(self.batch.probs, self.batch.old, atol=1e-14, rtol=0)
        self.state.actor._embeddings += self.rng.normal(size=self.state.actor._embeddings.shape)
        updated = ppo_net.Batch(self.state, self.samples)
        self.assertGreater(np.linalg.norm(updated.probs - updated.old), 0.01)
        self.assertTrue((updated.probs[~updated.mask] == 0).all())
        for i, f in enumerate(self.frames):
            actor = self.state.actor
            decision = act.encode_act(f, campaign=True, model=actor)
            p = actor.probabilities(decision.vector, decision.mask)
            np.testing.assert_allclose(updated.probs[i], p, atol=1e-14, rtol=0)

    def test_sparse_samples_retain_zero_probability_legal_actions_after_transfer(self):
        frame = self.frames[0]
        actor = self.state.actor
        decision = act.encode_act(frame, campaign=True, model=actor)
        chosen, other = np.flatnonzero(decision.mask)[:2]
        actor._b2[other] = -1000
        original = actor.probabilities(decision.vector, decision.mask)
        self.assertEqual(original[other], 0)
        sample = ppo_net.encode(self.state, frame, decision.slots[chosen])
        self.assertEqual(sample.old.size, decision.mask.sum())
        self.assertLess(sample.cols.itemsize, np.dtype(np.intp).itemsize)
        transferred = loads(dumps([self.samples[-1], sample]))
        batch = ppo_net.Batch(self.state, transferred)
        np.testing.assert_array_equal(batch.mask[1], decision.mask)
        np.testing.assert_array_equal(batch.old[1], original)
        np.testing.assert_array_equal(batch.old[0], self.batch.old[-1])

    def test_embedding_bins_match_ordered_scatter_after_shuffle_and_weight_change(self):
        # Include a repeated inventory and the same sample twice in one minibatch.
        samples = [self.samples[0], *reversed(self.samples)]
        weights = self.rng.normal(size=self.state.actor._embeddings.shape)
        actual = np.zeros((len(samples), act.MENU_INPUTS), dtype=np.float32)
        expected = np.zeros_like(actual, dtype=np.float64)
        dx = self.rng.normal(size=actual.shape)
        grad = np.zeros_like(weights)
        for i, sample in enumerate(samples):
            for col, kind, name, coefficient in sample.refs:
                idx = ppo_net.emb._indices(name)
                span = slice(col, col + act.BITS)
                expected[i, span] += weights[kind, idx].ravel() * coefficient
                grad[kind, idx] += (dx[i, span] * coefficient).reshape(len(idx), -1)
        table = ppo_net._Table(samples)
        table.insert(actual, weights)
        np.testing.assert_array_equal(actual, expected.astype(np.float32))
        np.testing.assert_array_equal(table.gradient(dx, weights), grad)

    def test_trailing_masked_option_still_changes_the_pooled_offer(self):
        frame = card_prompt(7, lo=2, hi=3, selected=("6",))
        sample = ppo_net.encode(self.state, frame, "choose_cards:q:pick:0")
        batch = ppo_net.Batch(self.state, [sample])
        self.assertFalse(batch.mask[0, act.MENU + 7])
        self.assertEqual(batch.visible.tolist(), [8])
        np.testing.assert_allclose(batch.probs, batch.old, atol=1e-14, rtol=0)

    def test_sparse_columns_and_gradients_survive_scratch_reuse(self):
        # Exercise both pooled menus and ordinary rows with zero-valued trainable lookups.
        self.state.actor._embeddings.fill(0)
        batch = ppo_net.Batch(self.state, self.samples)
        dense = batch.scratch.copy()
        expected = dense.any(axis=0)
        expected[batch.table.locations[1].ravel()] = True
        np.testing.assert_array_equal(batch.columns, np.flatnonzero(expected))
        np.testing.assert_array_equal(batch.features, dense[:, expected])
        _, logits, values = ppo._loss(batch, self.rng.normal(size=len(self.samples)),
                                      self.rng.normal(size=len(self.samples)))
        gradients = batch.backward(logits, values)
        self.assertTrue(gradients[-2].any())
        # Prior derivatives in the buffer must not leak into subsequent gradients.
        batch.scratch.fill(np.nan)
        for a, b in zip(gradients, batch.backward(logits, values), strict=True):
            np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(batch.features, dense[:, expected])

    def test_spatial_and_sixth_enemy_outputs_stay_distinct_from_shared_menus(self):
        combat = visible(combat_frame())
        enemies = combat["observation"]["combat"]["creatures"]
        enemies.extend(dict(enemies[1], combat_id=i) for i in range(13, 17))
        combat["observation"]["combat"]["playable_targets"][0].append(16)
        combat["legal_actions"].append(action("strike6", "play_card", instance_id="a", card_id=17, target_id=16))
        board = sphere("Small")
        mixed = [
            ppo_net.encode(self.state, combat, "strike6"),
            ppo_net.encode(self.state, board, board["legal_actions"][-1]["action_id"]),
            ppo_net.encode(self.state, card_prompt(127), "choose_cards:q:pick:126"),
        ]
        batch = ppo_net.Batch(self.state, mixed)
        self.assertEqual(batch.shared.tolist(), [2])
        self.assertEqual(batch.actions[1].tolist(), [act.MENU, act.MENU + 120, act.MENU + 127])
        np.testing.assert_allclose(batch.probs, batch.old, atol=1e-14, rtol=0)

    def test_gradient_of_joint_ppo_objective_matches_central_differences(self):
        advantages = self.rng.normal(size=len(self.samples))
        target = self.rng.normal(size=len(self.samples))
        _, dlogits, dv = ppo._loss(self.batch, advantages, target)
        gradients = self.batch.backward(dlogits, dv)

        def objective():
            stats, _, _ = ppo._loss(ppo_net.Batch(self.state, self.samples), advantages, target)
            loss, value, entropy, _ = stats
            return loss + ppo.VALUE_WEIGHT * value - ppo.ENTROPY_BONUS * entropy

        for weight, grad in zip(self.state.parameters(), gradients, strict=True):
            with self.subTest(shape=weight.shape):
                # Embedding outputs round to float32 even during inference. Use a
                # larger perturbation than that quantization for their derivative.
                table = weight is self.state.actor._embeddings
                eps = 0.002 if table else 1e-6
                delta = self.rng.normal(size=weight.shape)
                original = weight.copy()
                weight[:] = original + eps * delta
                plus = objective()
                weight[:] = original - eps * delta
                minus = objective()
                weight[:] = original
                self.assertGreater(np.linalg.norm(grad), 0)
                self.assertAlmostEqual((plus - minus) / (2 * eps), (grad * delta).sum(),
                                       delta=1e-6 if table else 1e-7)

    def test_clipped_surrogate_blocks_only_the_favorable_side(self):
        # Eliminate entropy and value effects by comparing the policy term
        # against the same batch with zero advantages.
        rows = len(self.samples)
        p = self.batch.probs[self.batch.actions]
        ratios = np.array([1.25, 0.75, 0.75, 1.25, 1., 1., 1.])
        self.batch.old[self.batch.actions] = p / ratios
        _, entropy, _ = ppo._loss(self.batch, np.zeros(rows), self.batch.values)
        _, g, _ = ppo._loss(self.batch, np.array([1., -1., 1., -1., 0., 0., 0.]), self.batch.values)
        g -= entropy
        np.testing.assert_array_equal(g[[0, 1]], 0)
        self.assertLess(g[self.batch.actions][2], 0)
        self.assertGreater(g[self.batch.actions][3], 0)
        np.testing.assert_array_equal(g[~self.batch.mask], 0)

    def test_gae_uses_next_state_and_terminal_zero(self):
        # Last transition returns .5 with V=.4. First has reward .3 and V=.6.
        np.testing.assert_allclose(ppo._gae([300, 500], [0.6, 0.4]), [0.1 + ppo.LAMBDA * 0.1, 0.1])
        np.testing.assert_allclose(ppo._gae([100], [0.2]), [-0.1])
