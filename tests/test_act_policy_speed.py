"""Offline parity checks for the worker's immutable item tables and short menu products."""

from unittest import TestCase

import numpy as np

from src.training import act_policy as act
from tests.test_act_policy import card_prompt, visible
from tests.test_linked_policy import combat_frame


class FrozenEncodingTests(TestCase):
    def test_frozen_vectors_and_rng_match_mutable_models_and_dense_inference(self):
        for seed in (1, 5):
            original = act.policy(seed, embeddings=True)
            data = act.pack(original)
            frozen = act.unpack(data)
            frozen.freeze_embeddings()
            actual, expected = np.random.default_rng(seed), np.random.default_rng(seed)
            battle = visible(combat_frame())
            inventory = battle["observation"]["visible"]
            for i in range(8):
                inventory["floor"] = i
                inventory["current_hp"] -= 1
                inventory["potions"][1] = "P" if i % 2 else None
                inventory["deck"][0]["upgrades"] = i // 3
                if i == 3:
                    inventory["relics"].append("NEW")
                if i == 6:
                    inventory["deck"].append(dict(model_id="OTHER", upgrades=0))
                for frame in (battle, card_prompt(), card_prompt(108, 0, 60)):
                    old = act.encode_act(frame, model=original)
                    new = act.encode_act(frame, model=frozen)
                    self.assertEqual(new.vector.tobytes(), old.vector.tobytes())
                    self.assertEqual(new.slots, old.slots)
                    dense = original.probabilities(old.vector, old.mask)
                    self.assertEqual(new.sample(frozen, actual), old.slots[expected.choice(act.ACTIONS, p=dense)])
            self.assertEqual(actual.bit_generator.state, expected.bit_generator.state)
            self.assertEqual(act.pack(frozen), data)
            inventory["deck"][0]["upgrades"] = True
            with self.assertRaises(ValueError):
                act.encode_act(battle, model=frozen)

    def test_frozen_values_are_immutable_and_never_leak_to_clones_or_other_networks(self):
        model = act.policy(19, embeddings=True)
        model.freeze_embeddings()
        inventory = ((("X", 1),), ("Y",))
        code = model.embedding(act.CARD, "X")
        stock = model.inventory(*inventory)
        self.assertIs(code, model.embedding(act.CARD, "X"))
        self.assertIs(stock, model.inventory(*inventory))
        for array in (model._embeddings, code, *stock):
            with self.assertRaises(ValueError):
                array.flags.writeable = True
        child = model.clone(rng=np.random.default_rng(7))
        child._embeddings += 1
        other = act.policy(17, embeddings=True)
        other.freeze_embeddings()
        for changed in (child, other):
            self.assertFalse(np.array_equal(code, changed.embedding(act.CARD, "X")))
            for old, new in zip(stock, changed.inventory(*inventory), strict=True):
                self.assertFalse(np.array_equal(old, new))
        np.testing.assert_array_equal(code, model.embedding(act.CARD, "X"))
        for a, b in zip(stock, model.inventory(*inventory), strict=True):
            np.testing.assert_array_equal(a, b)
