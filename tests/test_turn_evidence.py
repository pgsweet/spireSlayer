"""Synthetic, decoded PPO rows with known turn and fight outcomes."""

from copy import deepcopy
from unittest import TestCase

from live.ppo_probe import _finish
from src.training import decision_stats as evidence
from tests.check_turns import compare
from tests.test_room_choices import action


DEFEND = "play:1:none"
STRIKE = "play:0:1"


def labels(won, remaining, kill=0):
    return (won, 0, 0, .3, -1, -1, 0, kill, 0, remaining, -1, -1, -1)


class TurnEvidenceTests(TestCase):
    def test_confirmed_win_is_distinct_from_a_defeat_or_later_victory(self):
        frame = _finish(5, block=1)
        path = [(frame, key, 0) for key in (DEFEND, DEFEND, DEFEND, STRIKE, "end_turn")]
        outcomes = [labels(1, 0), labels(1, .2, 1), labels(0, 0, 1), labels(1, 0, 1), labels(0, 0)]
        before = deepcopy((path, outcomes))
        result = evidence.count(path, outcomes)
        self.assertEqual(result, dict(evidence.count([], []), strike_lethal=5, lethal_defend=3, lethal_strike=1,
                                      strict=5, strict_defend=3,
                                      strict_defend_win=1, strict_other_win=1))
        self.assertEqual((path, outcomes), before)

    def test_surplus_includes_free_plays_x_costs_and_potions_only_when_legal(self):
        original = _finish(6)
        hand = original["observation"]["combat"]["piles"][0]["cards"]
        hand.append(dict(hand[0], net_id=2, model_id="ANGER", instance_id="extra", energy_cost=0))
        free, potion, x_cost = [deepcopy(original) for _ in range(3)]
        free["legal_actions"].append(action("free", "play_card", card_id=2, instance_id="extra", target_id=1))
        potion["legal_actions"].append(action("fire", "use_potion", slot=0, target_id=1))
        x_cost["observation"]["combat"]["piles"][0]["cards"][1]["costs_x"] = True
        frames = [original, free, potion, x_cost, _finish(12, second=True), _finish(7)]
        path = [(frame, DEFEND, 0) for frame in frames]
        result = evidence.count(path, [labels(1, .2)] * len(path))
        self.assertEqual((result["strict"], result["surplus"]), (1, 4))
        self.assertEqual(result["strict_defend"] + result["surplus_defend"], evidence.count(path)["lethal_defend"])

    def test_quiet_can_overlap_lethal_and_ignores_unknown_intent(self):
        quiet, unknown, high = _finish(6), _finish(6), _finish(25)
        for frame, intent in ((quiet, "Buff"), (unknown, "Other"), (high, "Defend")):
            foe = frame["observation"]["combat"]["creatures"][1]
            foe["next_move"]["intents"] = [dict(intent_type=intent)]
        path = [(quiet, DEFEND, 0), (unknown, STRIKE, 0), (high, STRIKE, 0)]
        result = evidence.count(path, [labels(1, 0), labels(1, 0), labels(1, .2)])
        self.assertEqual(result["strict"], 2)
        self.assertEqual((result["quiet"], result["quiet_defend"], result["quiet_defend_win"],
                          result["quiet_other_win"]), (2, 1, 1, 0))

    def test_rejects_unaligned_or_missing_combat_labels(self):
        path = [(_finish(6), DEFEND, 0)]
        for outcomes in ([], [labels(1, 0)] * 2, [()], [None], [labels(-1, 0)], [labels(1, -1)],
                         [labels(1, 1)], [labels(True, 0)], [labels(1, None)]):
            with self.subTest(outcomes=outcomes), self.assertRaises(ValueError):
                evidence.count(path, outcomes)

    def test_surplus_turn_wins_and_batch_sums_agree_with_full_path(self):
        frame = _finish(6)
        frame["observation"]["combat"]["energy"] = 2
        path = [(frame, DEFEND, 0), (frame, STRIKE, 0)]
        outcomes = [labels(1, 0), labels(1, 0, 1)]
        result = evidence.count(path, outcomes)
        self.assertEqual((result["strict"], result["surplus"], result["surplus_defend"],
                          result["surplus_defend_win"], result["surplus_other_win"]), (0, 2, 1, 1, 1))
        self.assertEqual(result, evidence.combine([evidence.count([row], [label])
                                                   for row, label in zip(path, outcomes, strict=True)]))

    def test_frozen_comparisons_pair_by_area_seed_and_draw(self):
        frame = _finish(6)
        defend = evidence.count([(frame, DEFEND, 0)], [labels(1, .2)])
        strike = evidence.count([(frame, STRIKE, 0)], [labels(1, 0)])
        shared = (0, "map", 7)
        rows = compare({"a": {shared: defend, (1, "map", 7): strike},
                        "b": {shared: strike, (1, "map", 8): defend}})
        self.assertEqual(rows["a"], dict(matched=1, unmatched=1, behavior=defend))
        self.assertEqual(rows["b"], dict(matched=1, unmatched=1, behavior=strike))
        with self.assertRaises(ValueError):
            compare({"a": {shared: defend}, "b": {(1, "map", 7): strike}})

    def test_optional_fields_are_complete_and_combine_only_with_matching_protocols(self):
        path = [(_finish(6), DEFEND, 0)]
        plain = evidence.count(path)
        detailed = evidence.count(path, [labels(1, 0)])
        self.assertNotIn("strict", plain)
        self.assertEqual(plain, {k: detailed[k] for k in plain})
        self.assertEqual(evidence.combine([detailed, detailed]), {k: 2 * v for k, v in detailed.items()})
        for rows in ([plain, detailed], [detailed, plain]):
            with self.assertRaises(ValueError):
                evidence.combine(rows)
        for broken in (dict(plain, strict=1), dict(detailed, surplus=1), dict(detailed, strict_defend=0),
                       dict(detailed, strict_other_win=1), dict(detailed, strict_defend_win=2),
                       dict(detailed, quiet=1), dict(detailed, quiet_defend=1), dict(detailed, strict=True)):
            with self.subTest(broken=broken), self.assertRaises(ValueError):
                evidence.validate(broken, 1)

    def test_experiment_requires_complete_log_and_final_learner_digest(self):
        import json
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from src.training import act_policy, ppo
        from tests.check_learning import _save
        from tests.check_turns import load_model

        with TemporaryDirectory() as directory:
            arm = Path(directory)
            learner = ppo.initialize(act_policy.V10Policy(42))
            digest = _save(arm, "2", learner)
            log = arm / "results.jsonl"
            header = dict(mode=arm.name, run=77, updates=2)
            rows = [header, dict(update=1), dict(update=2, checkpoint=digest)]
            for invalid in [rows[:2], [*rows[:2], dict(update=2, checkpoint="0" * 64)],
                            [header, rows[2], rows[2]]]:
                log.write_text("\n".join(map(json.dumps, invalid)))
                with self.assertRaises(ValueError):
                    load_model(arm)
            log.write_text("\n".join(map(json.dumps, rows)))
            run, n, restored = load_model(arm)
            self.assertEqual((run, n), (77, 2))
            self.assertTrue(ppo.pack(restored) == ppo.pack(learner))
