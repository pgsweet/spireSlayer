"""Synthetic frozen menu checks with no game or checkpoint dependency."""

from copy import deepcopy
from itertools import permutations
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from live import reward_probe
from live.advisor import Champion, advise
from src.training import act_policy


class RewardProbeTests(TestCase):
    def setUp(self):
        self.champion = Champion(1, 2, 3, act_policy.policy(5, embeddings=True))
        for weights in self.champion.model._parameters():
            weights.flags.writeable = False

    def test_probabilities_are_deterministic_without_sampling_or_mutation(self):
        frames = list(reward_probe.scenarios())
        original = deepcopy(frames)
        before = [w.copy() for w in self.champion.model._parameters()]
        with (patch.object(reward_probe, "scenarios", return_value=frames),
              patch.object(act_policy.Decision, "sample", side_effect=AssertionError),
              patch.object(np.random, "default_rng", side_effect=AssertionError)):
            report = reward_probe.probe(self.champion)
            self.assertEqual(report, reward_probe.probe(self.champion))
        self.assertEqual(frames, original)
        for actual, expected in zip(self.champion.model._parameters(), before, strict=True):
            np.testing.assert_array_equal(actual, expected)
        for rows in report["scenarios"].values():
            self.assertAlmostEqual(sum(r["probability"] for r in rows), 1, places=6)
        self.assertEqual(report["scenarios"]["gold_only"], report["scenarios"]["cards_resolved"])

    def test_command_labels_and_resolved_rewards(self):
        bindings = {name: {r["action_id"]: r["label"] for r in rows}
                    for name, rows in reward_probe.probe(self.champion)["scenarios"].items()}
        self.assertEqual(bindings["gold_only"], {"reward:101": "Take Gold", "reward:101:skip": "Skip gold",
                                                 "proceed": "Leave room rewards"})
        self.assertEqual(bindings["gold_and_cards"]["reward:102:0"], "Take Pommel Strike")
        self.assertEqual(bindings["gold_and_cards_reversed"]["reward:102:0"], "Take Anger")
        self.assertEqual(set(bindings["gold_resolved"]), {"reward:102:0", "reward:102:1", "reward:102:2",
                                                         "reward:102:skip", "proceed"})
        self.assertEqual(bindings["treasure"]["take:0"], "Take Anchor · option 1")
        self.assertEqual(bindings["potion_reward"]["reward:103"], "Take Block Potion")
        tablet = "hefty_tablet_optional_rare_before_injury"
        self.assertEqual(bindings[tablet], {"cards:done": "Skip selection", "cards:0": "Select Demon Form · 1",
                                            "cards:1": "Select Impervious · 2", "cards:2": "Select Bludgeon · 3"})
        visible = dict(reward_probe.scenarios())[tablet]["observation"]["visible"]
        self.assertIn("HEFTY_TABLET", visible["relics"])
        self.assertEqual(visible["deck"], reward_probe.inventory()["deck"])
        for energy in (1, 3):
            combat = bindings[f"combat_energy_{energy}"]
            self.assertEqual(combat["end_turn"], "End turn")
            self.assertTrue(combat["use_potion:0:1"].startswith("Use Fire Potion"))
            self.assertEqual(combat["discard_potion:0"], "Discard Fire Potion · 1")

    def test_incomplete_command_list_and_invalid_probabilities_fail_closed(self):
        frame = dict(reward_probe.scenarios())["gold_only"]
        frame["command_ids"].pop()
        with self.assertRaisesRegex(ValueError, "Incomplete live menu commands"):
            advise(self.champion, frame)
        with patch.object(self.champion.model, "probabilities", return_value=np.zeros(act_policy.ACTIONS)):
            with self.assertRaisesRegex(ValueError, "Invalid probabilities"):
                reward_probe.probe(self.champion)

    def test_card_order_balances_each_identity_across_every_position(self):
        cards = ("POMMEL_STRIKE", "SHRUG_IT_OFF", "ANGER")
        report = reward_probe.probe(self.champion)["card_order"]
        for resolved, name in enumerate(("gold_available", "gold_taken_off_menu")):
            result = report[name]
            self.assertEqual([tuple(row["cards"]) for row in result["orders"]], list(permutations(cards)))
            slots = np.empty((6, 3))
            for i, order in enumerate(permutations(cards)):
                menu = reward_probe._rewards(order, gold_done=bool(resolved))
                probs = {row["action_id"]: row["probability"] for row in advise(self.champion, menu)}
                slots[i] = [probs[f"reward:102:{slot}"] for slot in range(3)]
                np.testing.assert_array_equal(result["orders"][i]["probabilities"], slots[i])
            np.testing.assert_allclose(result["mean_by_position"], slots.mean(axis=0))
            for card in cards:
                expected = np.mean([slots[i, order.index(card)] for i, order in enumerate(permutations(cards))])
                self.assertAlmostEqual(result["mean_by_card"][card], expected)

    def test_evolved_shared_menu_preserves_live_card_probabilities_and_commands(self):
        model = act_policy.policy(19, embeddings=True, shared_menu=True)
        child = model.clone(rng=np.random.default_rng(29), mutation_rate=0.15, mutation_strength=0.06)
        champion = Champion(1, 2, 3, act_policy.unpack(act_policy.pack(child)))
        for done in (False, True):
            expected = None
            for order in permutations(reward_probe.CARDS):
                rows = advise(champion, reward_probe._rewards(order, gold_done=done))
                by_command = {row["action_id"]: row for row in rows}
                for i, card in enumerate(order):
                    self.assertEqual(by_command[f"reward:102:{i}"]["label"], "Take " + card.replace("_", " ").title())
                by_label = {row["label"]: row["probability"] for row in rows}
                self.assertEqual(len(by_label), 5 if done else 7)
                if expected is None:
                    expected = by_label
                self.assertEqual(by_label.keys(), expected.keys())
                for label, probability in by_label.items():
                    self.assertAlmostEqual(probability, expected[label], places=14)
