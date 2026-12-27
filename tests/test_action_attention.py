"""V8 action-conditioned outcome and numeric attention checks, on synthetic observations."""
from hashlib import sha256
from threading import Event
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from src.training import act_policy as act, attention, ppo, ppo_net
from tests.test_event_regressions import sphere
from tests.test_ppo_math import frames


class ActionAttentionTests(TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(82)
        self.state = ppo.initialize(act.ActionPolicy(17))
        self.state.critic[:] = self.rng.normal(0, 0.1, self.state.critic.shape)
        self.frames = frames()

    def samples(self, state):
        return [ppo_net.encode(state, frame, frame["legal_actions"][0]["action_id"])
                for frame in self.frames]

    def test_single_observation_matches_general_attention_exactly(self):
        for actor in (act.AttentionPolicy(3), act.ContextPolicy(5), act.CombatPolicy(7), self.state.actor):
            for frame in [*self.frames, sphere("Small")]:
                decision = act.encode_act(frame, model=actor, campaign=True)
                x, mask = decision.vector[None, :], decision.mask[None, :]
                with patch.object(attention, "_routes", attention._batch_routes):
                    reference = attention.Forward(actor, x, mask)
                single = attention.Forward(actor, x, mask)
                for field in ("kinds", "cols", "alpha", "hidden", "choices", "probs"):
                    np.testing.assert_array_equal(getattr(single, field), getattr(reference, field))
                self.assertFalse(single.starts.flags.writeable)

    def test_one_sample_minibatch_preserves_gradients(self):
        for sample in self.samples(self.state):
            with patch.object(attention, "_routes", attention._batch_routes):
                reference = attention.Batch(self.state, [sample])
            single = attention.Batch(self.state, [sample])
            grads = [self.rng.normal(size=a.shape) for a in (single.probs, single.values, single.outcomes)]
            for actual, expected in zip(single.backward(*grads), reference.backward(*grads), strict=True):
                np.testing.assert_array_equal(actual, expected)

    def test_block_gathers_match_slot_layout_including_sixth_enemy(self):
        for dtype in (np.float32, np.float64):
            x = self.rng.normal(size=(19, self.state.actor.inputs)).astype(dtype)
            combat = np.array([0, 3, 4, 7, 10, 13, 18])
            hand, foes = attention._entities(x, combat)
            np.testing.assert_array_equal(hand, x[combat[:, None, None], attention._HAND_COLS])
            np.testing.assert_array_equal(foes, x[combat[:, None, None], attention._ENEMY_COLS])
            self.assertEqual(hand.dtype, dtype)
            self.assertEqual(foes.dtype, dtype)

    def test_scatter_duplicate_actions_match_strided_workspace_after_reuse(self):
        # Left and right target the same hand embedding. Repeated offers also
        # contribute to the same action-kind row across many distinct states.
        samples = self.samples(self.state) * 12
        size = len(samples), self.state.actor.inputs
        dense = np.full(size, np.nan)
        strided = np.full((size[0], 2 * size[1]), np.nan)[:, ::2]
        for group in (samples, samples[::7], samples[::-1]):
            fast = attention.Batch(self.state, group, workspace=dense)
            reference = attention.Batch(self.state, group, workspace=strided)
            np.testing.assert_array_equal(fast.probs, reference.probs)
            args = [self.rng.normal(size=a.shape) for a in (fast.probs, fast.values, fast.outcomes)]
            for a, b in zip(fast.backward(*args), reference.backward(*args), strict=True):
                np.testing.assert_array_equal(a, b)

    def test_upgrade_copies_actor_moments_and_predictions_without_first_move_shift(self):
        old = ppo.initialize(act.CombatPolicy(17))
        old.step = 43
        for array in (old.critic, *old.first, *old.second):
            array[:] = self.rng.random(array.shape)
        original = ppo.pack(old)
        new = ppo.upgrade_action(old)
        self.assertEqual(8, act.version(new.actor))
        self.assertEqual(ppo.pack(ppo.unpack(ppo.pack(new))), ppo.pack(new))
        self.assertEqual(new.step, old.step)
        for before, after in ((old.parameters(), new.parameters()), (old.first, new.first), (old.second, new.second)):
            for left, right in zip(before[:-1], after[:len(before)-1], strict=True):
                np.testing.assert_array_equal(left, right)
                self.assertFalse(np.shares_memory(left, right))
            np.testing.assert_array_equal(before[-1], after[-1][:, :11])
            self.assertFalse(np.shares_memory(before[-1], after[-1]))
            self.assertFalse(after[-1][:, 11:].any())
            self.assertFalse(any(p.any() for p in after[len(before)-1:-1]))
        previous, current = [attention.Batch(s, self.samples(s)) for s in (old, new)]
        for field in ("old", "values", "probs"):
            np.testing.assert_array_equal(getattr(previous, field), getattr(current, field))
        np.testing.assert_array_equal(previous.outcomes, current.outcomes[:, :10])
        self.assertFalse(current.outcomes[:, 10:].any())
        self.assertEqual(ppo.pack(old), original)
        for wrong in (new, ppo.initialize(act.ContextPolicy(4))):
            with self.assertRaisesRegex(ValueError, "Only V7"):
                ppo.upgrade_action(wrong)
        with self.assertRaises(ValueError):
            act.unpack(act._COMBAT_HEADER + act.pack(new.actor)[8:])

    def test_selected_action_affects_only_immediate_outcomes(self):
        frame = self.frames[0]
        samples = [ppo_net.encode(self.state, frame, a) for a in ("block", "end", "left", "right")]
        batch = attention.Batch(self.state, samples)
        np.testing.assert_allclose(batch.old, batch.probs, atol=1e-13, rtol=0)
        for i in range(1, len(samples)):
            self.assertAlmostEqual(batch.values[0], batch.values[i], places=13)
            np.testing.assert_allclose(batch.probs[0], batch.probs[i], atol=1e-13, rtol=0)
            np.testing.assert_allclose(batch.outcomes[0, :10], batch.outcomes[i, :10], atol=1e-13, rtol=0)
            self.assertGreater(np.linalg.norm(batch.outcomes[i-1, 10:] - batch.outcomes[i, 10:]), 1e-4)

        # Isolate the auxiliary signal. It should train the selected choice
        # representation without assigning a target policy or value.
        derivative = np.zeros_like(batch.outcomes)
        derivative[:, -3:] = 1
        gradients = batch.backward(np.zeros_like(batch.probs), np.zeros_like(batch.values), derivative)
        by_name = dict(zip([*attention.ACTION_SHAPES, "critic"], gradients, strict=True))
        self.assertTrue(by_name["move_numbers"].any())
        self.assertTrue(by_name["token"].any())
        self.assertFalse(by_name["score"].any())
        self.assertFalse(by_name["critic"][:, :-3].any())

    def test_turn_upgrade_is_neutral_and_gradient_reaches_selected_choice(self):
        old = self.state
        old.step = 74
        for moment in (*old.first, *old.second):
            moment[:] = self.rng.random(moment.shape)
        before = ppo.pack(old)
        state = ppo.upgrade_turn(old)
        self.assertEqual(ppo.pack(ppo.unpack(ppo.pack(state))), ppo.pack(state))
        self.assertEqual(state.step, 74)
        for new, existing in ((state.first, old.first), (state.second, old.second)):
            self.assertFalse(new[-1].any())
            for a, b in zip(new[:-1], existing, strict=True):
                np.testing.assert_array_equal(a, b)
        samples = [ppo_net.encode(state, self.frames[0], a) for a in ("block", "end", "left", "right")]
        reference, initial = attention.Batch(old, samples), attention.Batch(state, samples)
        np.testing.assert_array_equal(initial.outcomes, reference.outcomes)
        state.turn[:] = self.rng.normal(size=state.turn.shape)
        batch = attention.Batch(state, samples)
        for name in ("values", "probs", "old"):
            np.testing.assert_array_equal(getattr(batch, name), getattr(reference, name))
        np.testing.assert_array_equal(batch.outcomes[:, :7], reference.outcomes[:, :7])
        np.testing.assert_array_equal(batch.outcomes[:, 10:], reference.outcomes[:, 10:])
        self.assertTrue((np.ptp(batch.outcomes[:, 7:10], axis=0) > 1e-4).all())
        derivative = np.zeros_like(batch.outcomes)
        derivative[:, 7:10] = self.rng.normal(size=(len(samples), 3))
        gradients = batch.backward(np.zeros_like(batch.probs), np.zeros_like(batch.values), derivative)
        by_name = dict(zip([*attention.ACTION_SHAPES, "critic", "turn"], gradients, strict=True))
        self.assertFalse(by_name["score"].any())
        for name, param in (("turn", state.turn), ("move_numbers", state.actor.move_numbers),
                            ("combat_key", state.actor.combat_key), ("state", state.actor.state)):
            grad = by_name[name]
            self.assertTrue(grad.any())
            i = np.argmax(abs(grad))
            original = param.flat[i]
            param.flat[i] = original + 1e-6
            high = (attention.Batch(state, samples).outcomes * derivative).sum()
            param.flat[i] = original - 1e-6
            low = (attention.Batch(state, samples).outcomes * derivative).sum()
            param.flat[i] = original
            self.assertAlmostEqual((high - low) / 2e-6, grad.flat[i], msg=name, delta=1e-7)
        self.assertEqual(ppo.pack(old), before)
        for wrong in (state, ppo.initialize(act.CombatPolicy(2))):
            with self.assertRaises(ValueError):
                ppo.upgrade_turn(wrong)

    def test_unit_resolution_follows_the_target_and_card_in_any_display_order(self):
        frame = self.frames[0]
        combat = frame["observation"]["combat"]
        player, left, right = combat["creatures"]
        player["block"] = 4
        left.update(hp=6, block=1)
        right["next_move"] = dict(intents=[dict(intent_type="Attack", damage=8, repeats=3)])
        combat["piles"][0]["cards"][0]["upgrades"] = 1
        actor = self.state.actor

        def results():
            decision = act.encode_act(frame, campaign=True, model=actor)
            f = attention.Forward(actor, decision.vector[None], decision.mask[None])
            np.testing.assert_array_equal(f.player_numbers[0].reshape(3, -1), attention._BINS[[70, 4, 2]])
            numbers = dict(zip((decision.slots[j] for j in f.legal[1]), f.move_numbers, strict=True))
            for choice, units in (("left", [1, 1, 6, 1, 12, 1]), ("right", [1, 1, 7, 0, 8, 3]),
                                  ("block", [0, 1, 0, 0, 0, 0]), ("end", [0] * 6)):
                np.testing.assert_array_equal(numbers[choice].reshape(6, -1), attention._BINS[units])
            return {decision.slots[j]: f.probs[0, j] for j in f.legal[1]}

        self.assertEqual(np.count_nonzero(attention._BINS[6] != attention._BINS[7]), 1)
        before = results()
        combat["creatures"][1:] = [right, left]
        combat["piles"][0]["cards"].reverse()
        combat["playable_targets"].reverse()
        frame["legal_actions"].reverse()
        after = results()
        for key in before:
            self.assertAlmostEqual(before[key], after[key], places=13)

    def test_menu_only_gradient_preserves_combat_parameters(self):
        batch = attention.Batch(self.state, self.samples(self.state)[1:])
        derivative = np.ones_like(batch.outcomes)
        derivative[:, -3:] = 0
        gradients = batch.backward(np.ones_like(batch.probs), np.ones_like(batch.values), derivative)
        for name, gradient, param in zip([*attention.ACTION_SHAPES, "critic"], gradients,
                                         self.state.parameters(), strict=True):
            self.assertEqual(gradient.shape, param.shape)
            if name == "critic":
                self.assertFalse(gradient[:, -3:].any())
            elif name not in attention.CONTEXT_SHAPES:
                self.assertFalse(gradient.any(), name)

    def test_mixed_batch_numeric_and_chosen_action_gradients(self):
        samples = self.samples(self.state)
        weights = self.rng.normal(size=(len(samples), 14))
        weights[1:, -3:] = 0

        def objective():
            batch = attention.Batch(self.state, samples)
            logits = np.column_stack((batch.values, batch.outcomes))
            return np.log(batch.probs[batch.actions]).sum() + (logits * weights).sum()

        batch = attention.Batch(self.state, samples)
        dl = -batch.probs
        dl[batch.actions] += 1
        grads = batch.backward(dl, weights[:, 0], weights[:, 1:])
        matrices = dict(zip([*attention.ACTION_SHAPES, "critic"], self.state.parameters(), strict=True))
        for (name, param), grad in zip(matrices.items(), grads, strict=True):
            if name in attention.COMBAT_SHAPES and name not in ("token", "mix", "state", "combat_key"):
                continue
            if name == "critic":
                param, grad = param[:, -3:], grad[:, -3:]
            self.assertTrue(grad.any(), name)
            for i in np.argsort(abs(grad).ravel())[-3:]:
                value = param.flat[i]
                param.flat[i] = value + 1e-6
                high = objective()
                param.flat[i] = value - 1e-6
                low = objective()
                param.flat[i] = value
                self.assertAlmostEqual((high - low) / 2e-6, grad.flat[i], msg=name, delta=1e-7)

    def test_masked_action_targets_and_rejected_values(self):
        state = ppo.upgrade_action(ppo.initialize(act.CombatPolicy(17)))
        samples = self.samples(state)[:2]
        labels = [[1, 1, 1, 0.7, 1, 1, 0.6, 1, 0, 0.3, 0.4, 0.0, 1],
                  [-1, 1, 1, 0.8, 1, 1, 0.4, -1, -1, -1, -1, -1, -1]]
        trajectory = ppo.Prepared(sha256(act.pack(state.actor)).hexdigest(), state.critic.copy(),
                                  samples, [12, 0], [1], (), labels)
        original = ppo.pack(state)
        trained, metrics = ppo.update(state, [trajectory], 78, Event())
        self.assertEqual(metrics["decisions"], 2)
        self.assertTrue(trained.critic[:, -3:].any(axis=0).all())
        self.assertTrue(any(getattr(trained.actor, name).any() for name in attention.ACTION_OUTPUTS))
        for index, value in ((-1, 0.4), (-2, 1.1), (-3, float("nan")), (-3, -2), (-2, -1), (7, 0)):
            old = labels[0][index]
            labels[0][index] = value
            with self.assertRaisesRegex(ValueError, "action outcomes"):
                ppo.update(state, [trajectory], 78, Event())
            labels[0][index] = old
        self.assertEqual(ppo.pack(state), original)
