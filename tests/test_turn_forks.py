"""Offline guardrails for the frozen last-energy branch audit."""

from hashlib import sha256
from unittest import TestCase

from live.ppo_probe import _combat
from tests.check_turn_forks import Fork, targets


class ForkTests(TestCase):
    def test_strict_defends_only_and_every_other_legal_option(self):
        frame = _combat("Attack", True)
        combat = frame["observation"]["combat"]
        combat["energy"] = 1
        combat["creatures"][1].update(hp=6, block=0)
        defend, strike = "play:1:none", "play:0:1"
        rows = [(frame, defend, 0), (frame, strike, 0)]
        labels = [(1,) + (0,) * 12] * 2
        self.assertEqual(targets(rows, labels), {0: [a["action_id"] for a in frame["legal_actions"]
                                                   if a["action_id"] != defend]})
        combat["energy"] = 2
        self.assertEqual(targets(rows, labels), {})
        combat["energy"] = 1
        combat["creatures"][1]["hp"] = 7
        self.assertEqual(targets(rows, labels), {})
        with self.assertRaises(ValueError):
            targets(rows, labels[:1])

    def test_only_one_change_after_identical_trace_menu_and_sample(self):
        trace = sha256(b"prefix")
        slots = ("a", None, "b", "c")
        base = Fork()
        self.assertTrue(base.matches(5, 1, "combat_action", {}, []))
        self.assertEqual(base.choose(trace, slots, "a"), "a")
        for prefix, menu, pick, alt in [(sha256(b"changed"), slots, "a", "b"),
                                        (trace, slots[::-1], "a", "b"),
                                        (trace, slots, "c", "b"),
                                        (trace, slots, "a", "a"),
                                        (trace, slots, "a", "unknown"),
                                        (trace, slots, "a", None)]:
            replay = Fork(5, base.prefixes[5], alt)
            self.assertFalse(replay.matches(4, 1, "combat_action", {}, []))
            self.assertTrue(replay.matches(5, 1, "combat_action", {}, []))
            with self.assertRaises(ValueError):
                replay.choose(prefix, menu, pick)
            self.assertFalse(replay.changed)
        replay = Fork(5, base.prefixes[5], "b")
        self.assertTrue(replay.matches(5, 1, "combat_action", {}, []))
        self.assertEqual(replay.choose(trace, slots, "a"), "b")
        self.assertTrue(replay.changed)
        self.assertFalse(replay.matches(6, 1, "combat_action", {}, []))
        with self.assertRaises(ValueError):
            replay.choose(trace, slots, "a")

    def test_fight_hp_uses_verified_end_after_decision_and_skips_earlier_forced_fights(self):
        from types import SimpleNamespace
        from tests.check_turn_forks import _measure

        frame = _combat("Attack", True)
        row = frame, "play:1:none", 0
        case = dict(outcome="death", trace_sha256="x")
        records = SimpleNamespace(_ends=[(1, 0, 1, 64, 80), (1, 0, 2, 70, 80), (3, 0, 3, 61, 80)],
                                  rows=[None, [None] * 4 + [(0, 57, 1)]])
        labels = [1, 0, 0, 61 / 80] + [0] * 5 + [0.2, 0, 0, 0]
        result = _measure(case, row, labels, records, 1, {row[1]: .8})
        self.assertEqual((result["probability"], result["turn_hp"], result["fight_hp"]), (.8, 57, 61))
        self.assertTrue(result["fight"])
        self.assertFalse(result["turn"])
        labels[3] = 57 / 80
        with self.assertRaisesRegex(ValueError, "Conflicting fight HP"):
            _measure(case, row, labels, records, 1, {row[1]: .8})

    def test_audit_rejects_non_training_inputs_before_native_calls(self):
        from src import act_worker, benchmark_worker
        from src.training import act_policy
        from tests.check_turn_forks import audit

        with self.assertRaisesRegex(ValueError, "mixed training host"):
            with benchmark_worker._lane(None, None, turn_audit=True):
                self.fail("Opened a worker")
        for seed, mode in [(act_worker.COMBAT_HOLDOUTS[0], act_worker.PPO_EVAL),
                           (act_worker.PPO_TEST_MAPS[0], act_worker.PPO_TEST)]:
            with self.assertRaises(ValueError):
                audit(self.fail, [seed, 73001, 0, act_policy.V10_VERSION, "0" * 64, mode, b""])
