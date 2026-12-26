"""Offline Act sampling parity. Run as a module for the timing comparison."""

from statistics import median
from timeit import repeat
import unittest
from unittest.mock import patch

import numpy as np

from src.training import act_policy as act
from tests.test_act_policy import card_prompt, visible
from tests.test_act_map import frame_for
from tests.test_linked_policy import combat_frame


def decisions():
    return (act.encode_act(visible(combat_frame())),
            act.encode_act(visible(frame_for(0))),
            act.encode_act(card_prompt(selected=("1", "4"))),
            act.Decision(np.zeros(act.INPUTS, np.float32), (None,) * (act.ACTIONS - 1) + ("forced",)))


def dense(decision, model, rng):
    if decision.slots.count(None) == act.ACTIONS - 1:
        rng.random()
        return next(slot for slot in decision.slots if slot is not None)
    p = model.probabilities(decision.vector, decision.mask)
    return decision.slots[rng.choice(act.ACTIONS, p=p)]


class InferenceTests(unittest.TestCase):
    def test_sparse_masks_are_independent_and_forced_matches_the_actual_slots(self):
        for decision in decisions():
            expected = np.array([key is not None for key in decision.slots])
            mask = decision.mask
            np.testing.assert_array_equal(mask, expected)
            self.assertEqual(decision.forced, expected.sum() == 1)
            mask[:] = False
            np.testing.assert_array_equal(decision.mask, expected)

    def test_sparse_mutation_matches_boolean_mask_and_rng(self):
        model = act.policy(5)
        for rate in (0.05, 0.15, 1.0):
            actual = np.random.default_rng(17)
            expected = np.random.default_rng(17)
            child = model.clone(rng=actual, mutation_rate=rate, mutation_strength=0.06)
            for parent, result in zip(model._parameters(), child._parameters(), strict=True):
                reference = parent.copy()
                mask = expected.random(reference.shape) < rate
                reference[mask] += expected.normal(0, 0.06, mask.sum())
                np.testing.assert_array_equal(result, reference)
            self.assertEqual(actual.bit_generator.state, expected.bit_generator.state)

    def test_cached_inventory_tracks_mutations_and_rejects_invalid_upgrades(self):
        state = visible(combat_frame())["observation"]["visible"]
        act._inventory.cache_clear()
        original = act._context(state)
        np.testing.assert_array_equal(original, act._context(state))
        self.assertEqual(act._inventory.cache_info().hits, 1)
        state["deck"][0]["upgrades"] += 1
        upgraded = act._context(state)
        self.assertFalse(np.array_equal(original, upgraded))
        state["relics"] = [*state["relics"], "NEW_RELIC"]
        self.assertFalse(np.array_equal(upgraded, act._context(state)))
        state["deck"][0]["upgrades"] = True
        with self.assertRaises(ValueError):
            act._context(state)

    def test_act_sampling_requests_compact_products_for_combat_map_and_menu(self):
        model = act.policy(9)
        rng = np.random.default_rng(1)
        combat = act.linked.INPUTS + act._CONTEXT + act._COMBAT
        with patch.object(model, "probabilities", wraps=model.probabilities) as predict:
            for decision in decisions():
                decision.sample(model, rng)
        self.assertEqual([call.kwargs["prefix"] for call in predict.call_args_list],
                         [combat, combat + act.act_map.INPUTS, act.INPUTS - (act.MAX_MENU - 16) * act._OPTION])

    def test_mixed_trace_and_rng(self):
        sequence = decisions()
        for seed in range(4):
            model = act.policy(seed)
            expected = np.random.default_rng(seed)
            actual = np.random.default_rng(seed)
            for decision in sequence * 64:
                choice = decision.sample(model, actual)
                self.assertIsNotNone(choice)
                self.assertEqual(choice, dense(decision, model, expected))
            self.assertEqual(actual.bit_generator.state, expected.bit_generator.state)

    def test_exact_hidden_and_probabilities_including_padding_boundaries(self):
        rng = np.random.default_rng(10)
        model = act.policy(12)
        combat = act.linked.INPUTS + act._CONTEXT + act._COMBAT
        short_menu = act.INPUTS - (act.MAX_MENU - 16) * act._OPTION
        for decision, prefix in zip(decisions()[:3], (combat, combat + act.act_map.INPUTS, short_menu)):
            vector, mask = decision.vector, decision.mask
            for end in (0, prefix, (prefix + 63) // 64 * 64, act.INPUTS):
                vector[:end] = rng.standard_normal(end)
                hidden, probs = model._forward(vector, mask, prefix=prefix)
                reference, expected = model._forward(vector, mask)
                np.testing.assert_array_equal(hidden, reference)
                np.testing.assert_array_equal(probs, expected)
            vector[-1] = np.nan
            with self.assertRaisesRegex(ValueError, "finite real vector"):
                decision.sample(model, rng)


if __name__ == "__main__":
    model = act.policy(42)
    for name, decision in zip(("combat", "map", "menu", "forced"), decisions()):
        timings = []
        for sample in (dense, act.Decision.sample):
            rng = np.random.default_rng(42)
            sample(decision, model, rng)
            timings.append(median(repeat(lambda: sample(decision, model, rng),
                                         repeat=7, number=1000)) * 1000)
        before, after = timings
        print(f"{name}: {before:.2f} -> {after:.2f} us ({before / after:.2f}x)")
