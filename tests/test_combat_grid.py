"""Frozen combat probes keep synthetic state and learner weights separate."""

from collections import Counter
from copy import deepcopy
from itertools import product
import json
import unittest
from unittest.mock import patch

from live import ppo_probe
from live.advisor import PPOActor
from src import behavior_probe
from src.training import act_policy, ppo
from tests import analyze_combat_grid as grid


class CombatGridTests(unittest.TestCase):
    def test_auxiliary_predictions_share_the_policy_probe_without_altering_it(self):
        state = ppo.initialize(act_policy.V10Policy(25))
        state.critic[-1, 8] = 1.
        original = ppo.pack(state)
        policy = grid.summary(state.actor)
        for conditional in (False, True):
            result = grid.predictions(state, conditioned=conditional)
            for name in ("exact", "short"):
                self.assertAlmostEqual(result[name]["strike"]["chosen"], policy["one_" + name])
                for choice in result[name].values():
                    self.assertAlmostEqual(choice["turn_win" if conditional else "turn_defeat"], .73105857863)
                    self.assertAlmostEqual(choice["immediate_defeat"], .5)
                    self.assertNotIn("turn_defeat" if conditional else "turn_win", choice)
        self.assertEqual(ppo.pack(state), original)

    def test_dashboard_overlap_and_unchanged_inputs(self):
        actor = act_policy.V10Policy(7)
        before = act_policy.pack(actor)
        flags = [p.flags.writeable for p in actor._parameters()]
        frames = list(ppo_probe.scenarios())
        saved = deepcopy(frames)
        with patch.object(ppo_probe, "scenarios", return_value=frames):
            result = grid.summary(actor)
        self.assertEqual(frames, saved)
        self.assertEqual(act_policy.pack(actor), before)
        self.assertEqual([p.flags.writeable for p in actor._parameters()], flags)
        for key, value in behavior_probe.measure(actor).items():
            name = key.replace("strike_", "one_").replace("defend_", "defend_high_")
            self.assertAlmostEqual(result[name], value)
        self.assertTrue(all(0 <= p <= 1 for p in result.values()))

    def test_matched_grid_checks_order_energy_intent_and_both_strikes(self):
        seen = Counter()

        def inspect(frozen, frame):
            obs = frame["observation"]
            combat = obs["combat"]
            player, foe = combat["creatures"]
            intent, = foe["next_move"]["intents"]
            hand = combat["piles"][0]["cards"]
            strikes = len(hand) - 1
            swapped = hand[0]["net_id"] == 1
            ids = [1, 0] if swapped else [0, 1]
            if strikes == 2:
                ids.append(2)
            self.assertEqual([c["net_id"] for c in hand], ids)
            self.assertEqual(combat["playable_targets"], [[] if i == 1 else [1] for i in ids])
            self.assertEqual(obs["visible"]["current_hp"], player["hp"])
            self.assertEqual(obs["visible"]["potions"], [None] * 3)
            self.assertEqual(frame["legal_actions"], obs["decision"]["legal_actions"])
            self.assertGreater(foe["hp"], 0)
            total = foe["hp"] + foe["block"]
            seen[strikes, combat["energy"], total, foe["block"], player["hp"],
                 intent["intent_type"], intent["damage"], swapped] += 1
            # Preserve a separate End Turn probability and split unequal Strike probabilities.
            attack = (.5 if total == 6 * strikes else .25) + (.125 if swapped else 0)
            rows = {"end_turn": .125, "play:1:none": .875 - attack, "play:0:1": attack}
            if strikes == 2:
                rows["play:0:1"] -= .0625
                rows["play:2:1"] = .0625
            return [dict(action_id=k, probability=p) for k, p in rows.items()]

        actor = act_policy.V10Policy(9)
        with patch("live.reward_probe.advise", side_effect=inspect):
            report = grid.probe(PPOActor(123, 4, actor))
            result = report["summary"]
            intents = [("Attack", n) for n in (5, 8, 12)] + [("Buff", None), ("Defend", None)]
            for strikes, energy, total, block, hp, (intent, damage), swapped in product(
                    (1, 2), (1, 2), (5, 6, 7, 11, 12, 13, 25, 38), (0, 1, 2),
                    (18, 38, 58, 78), intents, (False, True)):
                self.assertEqual(seen[strikes, energy, total, block, hp, intent, damage, swapped], 1)
            self.assertEqual(sum(seen.values()), report["decisions"])
            self.assertEqual(result, grid.summary(actor))
        for prefix in ("one", "two"):
            self.assertEqual(result[f"{prefix}_exact"], .5)
            self.assertEqual(result[f"{prefix}_short"], .25)
        self.assertEqual(result["defend_exact_buff"], .375)
        self.assertEqual(result["defend_high_defend"], .625)
        self.assertEqual(result["max_order_gap"], .125)
        self.assertEqual(report, json.loads(json.dumps(report, allow_nan=False)))

    def test_rejects_incomplete_live_binding(self):
        with patch("live.reward_probe.advise", return_value=[dict(action_id="end_turn", probability=1.)]):
            with self.assertRaisesRegex(ValueError, "Incomplete bindings"):
                grid.summary(act_policy.V10Policy(3))
