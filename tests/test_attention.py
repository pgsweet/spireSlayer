"""Check slot symmetry and gradients without a native simulator."""
from copy import deepcopy
from hashlib import sha256
from threading import Event
from unittest import TestCase

import numpy as np

from src.training import act_policy as act, attention, ppo, ppo_net, rollout
from tests.test_act_policy import card_prompt, visible
from tests.test_linked_policy import combat_frame
from tests.test_ppo_math import frames
from tests.test_event_regressions import sphere
from tests.test_room_choices import action


class AttentionTests(TestCase):
    def setUp(self):
        self.model = act.AttentionPolicy(12)

    def scores(self, frame):
        d = act.encode_act(frame, model=self.model, campaign=True)
        p = self.model.probabilities(d.vector, d.mask)
        self.assertFalse(p[~d.mask].any())
        return {k: p[i] for i, k in enumerate(d.slots) if k is not None}

    def test_probability_follows_card_and_enemy_over_permutations(self):
        f = visible(combat_frame())
        original = self.scores(f)
        b = f["observation"]["combat"]
        b["piles"][0]["cards"].reverse()
        b["playable_targets"].reverse()
        b["creatures"][1:] = reversed(b["creatures"][1:])
        f["legal_actions"].reverse()
        swapped = self.scores(f)
        for key, value in original.items():
            self.assertAlmostEqual(value, swapped[key], places=12)
        b["creatures"][1]["next_move"]["intents"][0].update(intent_type="Buff", damage=None)
        self.assertNotEqual(swapped, self.scores(f))

    def test_mixed_batch_matches_inference_and_uses_fresh_embeddings(self):
        fs = frames() + [sphere("Small")]
        f = deepcopy(fs[0])
        combat = f["observation"]["combat"]
        combat["creatures"].extend(dict(combat["creatures"][1], combat_id=i) for i in range(13, 17))
        combat["playable_targets"][0].append(16)
        f["observation"]["visible"]["potions"][0] = "P"
        f["legal_actions"].extend([action("strike6", "play_card", instance_id="a", card_id=17, target_id=16),
                                   action("drink6", "use_potion", slot=0, model_id="P", target_id=16)])
        fs.append(f)
        state = ppo.initialize(self.model)
        samples = [ppo_net.encode(state, f, f["legal_actions"][0]["action_id"]) for f in fs]
        batch = attention.Batch(state, samples)
        np.testing.assert_allclose(batch.probs, batch.old, atol=1e-13, rtol=0)
        state.actor._embeddings *= -1
        updated = attention.Batch(state, samples)
        self.assertGreater(np.linalg.norm(updated.probs - updated.old), 0.001)
        for i, frame in enumerate(fs):
            d = act.encode_act(frame, model=state.actor, campaign=True)
            np.testing.assert_allclose(updated.probs[i], state.actor.probabilities(d.vector, d.mask),
                                       atol=1e-13, rtol=0)

    def test_attention_can_condition_scores_directly_on_intent_and_hp(self):
        from live.ppo_probe import PPOActor, probe

        self.model.score.fill(0)
        scenarios = probe(PPOActor(7, 1, self.model))["scenarios"]

        def probabilities(name):
            return {row["action_id"]: row["probability"] for row in scenarios[name]}

        for a, b in (("attack12", "buff"), ("rest_hp_25", "rest_hp_80")):
            before, after = probabilities(a), probabilities(b)
            self.assertEqual(before.keys(), after.keys())
            self.assertGreater(max(abs(before[k] - after[k]) for k in before), 1e-6)
        self.model.query.fill(0)
        uniform = self.scores(visible(combat_frame()))
        self.assertEqual(set(uniform.values()), {1 / len(uniform)})

    def test_policy_binary_roundtrip_and_type_guards(self):
        raw = act.pack(self.model)
        self.assertEqual(act.version(self.model), 5)
        self.assertEqual(raw, act.pack(act.unpack(raw)))
        for bad in (raw[:-1], raw + b"!", b"!" + raw[1:], raw[:-8] + np.float64(np.nan).tobytes()):
            with self.assertRaises(ValueError):
                act.unpack(bad)

    def test_menu_pool_includes_last_masked_pick_across_batch_widths(self):
        state = ppo.initialize(self.model)
        samples = []
        for count in (7, 8, 16, 32, 64, 127):
            f = card_prompt(count, selected=(str(count - 1),))
            f["observation"]["outstanding_choice"]["options"][-1]["model_id"] = "BASH"
            sample = ppo_net.encode(state, f, f["legal_actions"][0]["action_id"])
            samples.append(sample)
            batch = attention.Batch(state, [sample])
            self.assertEqual(batch.counts[0], count + 1)  # Includes Done.
            self.assertEqual(batch.selected.sum(), 1)
        combined = attention.Batch(state, samples)
        np.testing.assert_allclose(combined.probs, combined.old, atol=1e-13, rtol=0)

    def test_large_belt_keeps_distinct_actions_including_sixth_enemy(self):
        f = visible(combat_frame())
        obs = f["observation"]
        obs["visible"]["potions"] = [None] * 9 + ["P"]
        enemies = obs["combat"]["creatures"]
        enemies.extend(dict(enemies[1], combat_id=i) for i in range(13, 17))
        f["legal_actions"].extend([action("drink6", "use_potion", slot=9, model_id="P", target_id=16),
                                   action("discard", "discard_potion", slot=9, model_id="P")])
        self.assertEqual(set(self.scores(f)), {"left", "right", "block", "end", "drink6", "discard"})
        with self.assertRaisesRegex(ValueError, "inventory"):
            act.encode_act(f, campaign=True)
        obs["visible"]["potions"].append(None)
        with self.assertRaisesRegex(ValueError, "inventory"):
            self.scores(f)

    def test_gradient_of_attention_pool_scoring_outcomes_and_embeddings(self):
        state = ppo.initialize(self.model)
        rng = np.random.default_rng(21)
        state.critic[:] = rng.normal(0, 0.1, state.critic.shape)
        fs = frames() + [sphere("Small")]
        samples = [ppo_net.encode(state, f, f["legal_actions"][0]["action_id"]) for f in fs]
        labels = rng.integers(2, size=(len(fs), 3))
        labels[1:, 0] = -1
        advantages, targets = rng.normal(size=(2, len(fs)))

        def objective(gradient=False):
            batch = attention.Batch(state, samples)
            metrics, dl, dv = ppo._loss(batch, advantages, targets)
            loss, auxiliary = ppo._outcome_loss(batch.outcomes, labels)
            self.assertFalse(auxiliary[1:, 0].any())
            if gradient:
                return batch.backward(dl, dv, auxiliary)
            return (metrics[0] + ppo.VALUE_WEIGHT * metrics[1] - ppo.ENTROPY_BONUS * metrics[2]
                    + ppo.OUTCOME_WEIGHT * loss)

        for param, gradient in zip(state.parameters(), objective(True), strict=True):
            self.assertEqual(param.shape, gradient.shape)
            self.assertTrue(gradient.any())
            eps = 0.002 if param is state.actor._embeddings else 1e-6
            for i in np.argsort(abs(gradient).ravel())[-2:]:
                original = param.flat[i]
                param.flat[i] = original + eps
                high = objective()
                param.flat[i] = original - eps
                low = objective()
                param.flat[i] = original
                self.assertAlmostEqual((high - low) / (2 * eps), gradient.flat[i],
                                       delta=2e-5 if eps > 1e-6 else 1e-7)

    def test_only_confirmed_results_train_three_heads_and_restore_adam(self):
        state = ppo.initialize(self.model)
        record = rollout.Recorder(outcomes=True)
        digest = sha256(act.pack(self.model)).hexdigest()
        case = dict(steps=4, fitness=1010, acts=[dict(cleared=True), dict(cleared=False)], outcome="death")
        for i, f in enumerate([frames()[0], frames()[1], frames()[0]]):
            f["observation"]["run"]["act_index"] = int(i == 2)
            record.record(f, f["legal_actions"][0]["action_id"], int(i == 2))
            if i != 1:
                with self.assertRaisesRegex(ValueError, "fight result"):
                    record.pack(case, digest)
                record.fight_result(i == 0)
        packet = record.pack(case, digest)
        ready = ppo.prepare(case, digest, packet, self.model, state.critic)
        self.assertEqual(ready.outcomes, [(1, 1, 0), (-1, 1, 0), (0, 0, 0)])
        wrong = dict(case, acts=[dict(cleared=True)] * 2)
        with self.assertRaisesRegex(ValueError, "contradicts"):
            ppo.prepare(wrong, digest, record.pack(wrong, digest), self.model, state.critic)
        before = ppo.pack(state)
        result, stats = ppo.update(state, [ready], 2, Event(), extended=True)
        self.assertGreater(stats["outcome_loss"], 0)
        self.assertTrue(result.critic.any(axis=0).all())
        self.assertEqual(ppo.pack(ppo.unpack(ppo.pack(result))), ppo.pack(result))
        self.assertEqual(ppo.pack(state), before)
        ready.outcomes = None
        with self.assertRaisesRegex(ValueError, "Missing PPO outcomes"):
            ppo.update(state, [ready], 2, Event())
