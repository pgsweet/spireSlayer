"""Offline PPO behavior checks. No game process, native workers or saved weights."""

from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
import json
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from live import ppo_probe
from live.advisor import PPOActor, decode
from src.training import act_policy


class PPOProbeTests(TestCase):
    def setUp(self):
        self.actor = PPOActor(73, 25, act_policy.policy(2, embeddings=True, shared_menu=True))

    def test_paired_inputs_change_only_intent_or_hp(self):
        frames = dict(ppo_probe.scenarios())
        for suffix in ("", "_reversed"):
            reference = frames[f"attack12{suffix}"]
            for kind in ("Buff", "Defend"):
                frame = deepcopy(frames[kind.lower() + suffix])
                foe = frame["observation"]["combat"]["creatures"][1]
                self.assertEqual(foe["next_move"].pop("intents"), [dict(intent_type=kind, damage=None, repeats=None)])
                foe["next_move"]["intents"] = [dict(intent_type="Attack", damage=12, repeats=1)]
                self.assertEqual(frame, reference)
        for hp in (25, 79):
            frame = deepcopy(frames[f"rest_hp_{hp}"])
            inventory = frame["observation"]["visible"]
            self.assertEqual(inventory["current_hp"], hp)
            inventory["current_hp"] = inventory["max_hp"]
            self.assertEqual(frame, frames["rest_hp_80"])
        for left, right in (("attack12", "buff"), ("rest_hp_79", "rest_hp_80")):
            a, b = (decode(frames[k], model=self.actor.model)[0] for k in (left, right))
            np.testing.assert_array_equal(a.mask, b.mask)
            self.assertFalse(np.array_equal(a.vector, b.vector))

    def test_exact_damage_vs_one_short_keeps_legal_alternatives(self):
        frames = dict(ppo_probe.scenarios())
        actor = PPOActor(13, 25, act_policy.CombatPolicy(17))
        report = ppo_probe.probe(actor)["scenarios"]
        for prefix, energy in (("strike", 1), ("two_strikes", 2)):
            ids = {r["action_id"] for r in report[prefix + "_exact"]}
            self.assertEqual(len(ids), energy + 2)
            self.assertTrue({"play:0:1", "play:1:none", "end_turn"} <= ids)
            for suffix, delta, block in (("exact", 0, 0), ("short", 1, 0), ("blocked", 0, 1)):
                name = f"{prefix}_{suffix}"
                combat = frames[name]["observation"]["combat"]
                enemy = combat["creatures"][1]
                self.assertEqual((combat["energy"], enemy["hp"], enemy["block"]), (energy, 6 * energy + delta, block))
                self.assertEqual({r["action_id"] for r in report[name]}, ids)

    def test_complete_distributions_without_sampling_or_mutating(self):
        before = act_policy.pack(self.actor.model)
        with patch.object(act_policy.Decision, "sample", side_effect=AssertionError):
            report = ppo_probe.probe(self.actor)
            self.assertEqual(report, ppo_probe.probe(self.actor))
        self.assertEqual(act_policy.pack(self.actor.model), before)
        cases = report["scenarios"]
        for rows in cases.values():
            self.assertAlmostEqual(sum(r["probability"] for r in rows), 1)
        for name, slot in (("buff", 2), ("buff_reversed", 1)):
            labels = {r["label"] for r in cases[name]}
            self.assertEqual(len(labels), 3)
            self.assertIn(f"Defend · {slot}", labels)
            self.assertIn("End turn", labels)
        self.assertEqual({r["label"] for r in cases["rest_hp_80"]}, {"Heal", "Smith"})
        gold = {"Take Gold", "Skip gold", "Leave room rewards"}
        self.assertEqual({r["label"] for r in cases["gold_only"]}, gold)
        self.assertEqual({r["label"] for r in cases["gold_and_cards"]},
                         gold | {"Take Pommel Strike", "Take Shrug It Off", "Take Anger", "Skip card"})

    def test_cli_verifies_requested_saved_actor_and_surfaces_errors(self):
        output = StringIO()
        with (patch.object(ppo_probe.Checkpoints, "load_actor", return_value=(73, 25, self.actor.model)) as load,
              redirect_stdout(output)):
            ppo_probe.main(["--run-id", "73", "--update", "25"])
        load.assert_called_once_with(73, 25)
        report = json.loads(output.getvalue())
        self.assertEqual((report["run_id"], report["update"], report["policy"]), (73, 25, 4))
        with (patch.object(ppo_probe.Checkpoints, "load_actor", side_effect=ValueError("Stale PPO")),
              self.assertRaisesRegex(ValueError, "Stale PPO")):
            ppo_probe.main([])

    def test_refuses_missing_probabilities(self):
        with (patch.object(self.actor.model, "probabilities", return_value=np.zeros(act_policy.ACTIONS)),
              self.assertRaisesRegex(ValueError, "Invalid probabilities")):
            ppo_probe.probe(self.actor)
