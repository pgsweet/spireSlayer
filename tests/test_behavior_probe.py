"""Fixed, offline combat checks stored alongside frozen PPO assessments."""

from collections import Counter
import json
import unittest
from unittest.mock import patch

from src import behavior_probe
from src.training import act_policy, ppo


class BehaviorProbeTests(unittest.TestCase):
    def test_paired_inputs_and_total_probability_of_either_strike(self):
        seen = Counter()

        def inspect(actor, name, frame):
            obs = frame["observation"]
            combat = obs["combat"]
            player, foe = combat["creatures"]
            intent, = foe["next_move"]["intents"]
            self.assertEqual(player["hp"], obs["visible"]["current_hp"])
            self.assertEqual(obs["visible"]["potions"], [None] * 3)
            strikes = [a["action_id"] for a in frame["legal_actions"]
                       if a["parameters"].get("target_id") == 1]
            self.assertEqual(len(strikes), combat["energy"])
            seen[(name, player["hp"], foe["hp"], foe["block"], intent["damage"])] += 1
            if name.startswith("defend_"):
                defend = {"Attack": .8, "Buff": .1, "Defend": .2}[intent["intent_type"]]
            else:
                defend = .25 if foe["hp"] + foe["block"] == 6 * len(strikes) else .75
            return [dict(action_id="play:1:none", probability=defend),
                    *(dict(action_id=key, probability=(1 - defend) / len(strikes)) for key in strikes)]

        with patch("live.reward_probe._checked", side_effect=inspect):
            result = behavior_probe.measure(act_policy.CombatPolicy(12))
        self.assertEqual(sum(seen.values()), 3 * 12 + 4 * 36)
        self.assertEqual(len(seen), sum(seen.values()))
        expected = dict(defend_attack=.8, defend_buff=.1, defend_defend=.2,
                        strike_exact=.75, strike_short=.25, two_exact=.75, two_short=.25)
        self.assertEqual(result.keys(), expected.keys())
        for key, value in expected.items():
            self.assertAlmostEqual(result[key], value)

    def test_read_only_reproducible_and_strict_probabilities(self):
        actor = act_policy.CombatPolicy(73)
        upgrade = ppo.upgrade_action(ppo.initialize(actor))
        before = act_policy.pack(actor)
        for weights in actor._parameters():
            weights.flags.writeable = False
        result = behavior_probe.measure(actor)
        self.assertEqual(result, behavior_probe.measure(actor))
        self.assertEqual(result, behavior_probe.measure(upgrade.actor))
        self.assertEqual(act_policy.pack(actor), before)
        behavior_probe.validate(json.loads(json.dumps(result, allow_nan=False)))
        behavior_probe.validate(dict(result, strike_exact=1., strike_short=0.))
        for bad in [None, [], {}, dict(result, extra=.5),
                    *(dict(result, strike_exact=v) for v in (True, "0", None, -.01, 1.01, float("nan"), float("inf")))]:
            with self.subTest(data=bad), self.assertRaises(ValueError):
                behavior_probe.validate(bad)
