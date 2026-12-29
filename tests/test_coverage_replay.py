"""V10 Coverage sampling and diagnostics on synthetic, isolated replay pairs."""

from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from src.training import counterfactual as cf
from tests.test_room_choices import rewards


def combat(*hp):
    creatures = [dict(side="Player", alive=True, hp=4)]
    creatures.extend(dict(side="Enemy", alive=n > 0, hp=n) for n in hp)
    return dict(combat=dict(creatures=creatures), visible=dict(floor=2, current_hp=4, max_hp=80),
                run=dict(act_index=0), decision=dict(kind="combat_action"))


class CoverageSamplingTests(TestCase):
    def test_draws_are_preassigned_with_more_late_card_menus(self):
        plans = [cf.Intervention(i, cf.COVERAGE).target for i in range(1200)]
        self.assertEqual(plans, [cf.coverage_target(i) for i in range(1200)])
        cards = [p for p in plans if p.bucket == "cards"]
        self.assertEqual({(p.act, p.skip) for p in cards}, {(0, 0), (1, 0), (2, 0)})
        self.assertTrue(250 <= sum(p.act > 0 for p in cards) <= 350)
        self.assertTrue(250 <= sum(p.bucket == "Boss" and p.act == 2 for p in plans) <= 350)
        self.assertEqual({p.bucket for p in plans},
                         {"full", "injured", "cards", "Boss", "fight", "hp_1_4", "hp_5_8", "hp_9_12"})

    def test_first_cards_only_offer_in_assigned_act(self):
        with patch.object(cf, "coverage_target", return_value=cf.Target("room_reward_choice", 1, 0, "cards")):
            fork = cf.Intervention(12, cf.COVERAGE)
        obs = rewards()["observation"]
        obs["visible"] = {}
        kind = obs["decision"]["kind"]
        actions = obs["decision"]["legal_actions"]
        self.assertFalse(fork.matches(0, 1, kind, obs))
        obs["decision"]["legal_actions"] = actions[:2] + actions[-1:]
        self.assertFalse(fork.matches(1, 1, kind, obs))
        obs["decision"]["legal_actions"] = actions[2:]
        self.assertFalse(fork.matches(2, 0, kind, obs))
        self.assertTrue(fork.matches(3, 1, kind, obs))
        self.assertFalse(fork.matches(4, 1, kind, obs))

    def test_hp_bands_use_one_living_enemy_regardless_of_intent_or_moves(self):
        for bucket, lo, hi in (("hp_1_4", 1, 4), ("hp_5_8", 5, 8), ("hp_9_12", 9, 12)):
            with patch.object(cf, "coverage_target", return_value=cf.Target("combat_action", None, 1, bucket)):
                fork = cf.Intervention(42, cf.COVERAGE)
            for index, hp in enumerate([(), (0,), (lo - 1,), (hi + 1,), (lo, hi)]):
                self.assertFalse(fork.matches(index, 0, "combat_action", combat(*hp)))
            for index, (hp, intent) in enumerate(((lo, "Attack"), (hi, "Buff")), start=5):
                obs = combat(0, hp)
                obs["combat"]["creatures"][-1]["next_move"] = dict(intents=[dict(type=intent)])
                self.assertEqual(fork.matches(index, 1, "combat_action", obs), index == 6)
            self.assertEqual(fork.seen, 2)


class CoverageEvidenceTests(TestCase):
    def test_distinguish_turn_wins_fight_wins_and_turn_hp_loss_from_fitness(self):
        stage = dict(route=[dict(point_type="Monster")])
        case = dict(seed="same", draw=10, acts=[stage], fitness=900, clears=0, trace_sha256="a"*64)
        other = dict(case, trace_sha256="b"*64)
        trace, digest = "c"*64, "d"*64
        frame = dict(observation=combat(4))
        first = (1, 0, 0, .1, -1, -1, 0, 1, 0, 0, .5, 0, 1)
        second = [1, 0, 0, .1, -1, -1, 0, 0, .025, .2, .5, 0, 0]
        response = [other, [], trace, cf.binding(case, other, digest, trace, version=cf.COVERAGE)]

        def unpack(*args, outcomes):
            outcomes.append(tuple(second))
            return [(frame, "b", 900)]

        plan = cf.Target("combat_action", None, 0, "hp_1_4")
        self.enterContext(patch.object(cf, "coverage_target", return_value=plan))
        self.enterContext(patch("src.act_worker.validate_case"))
        self.enterContext(patch("src.training.rollout.unpack", side_effect=unpack))
        choices = SimpleNamespace(slots=("a", None, "b"))
        self.enterContext(patch("src.training.act_policy.encode_act", return_value=choices))

        def verify():
            return cf.verify(case, digest, None, [(frame, "a", 900)], response, version=cf.COVERAGE, outcomes=[first])

        pair = verify()
        self.assertEqual((pair.other, pair.other_outcomes, pair.delta), (2, tuple(second), 0))
        second[0], second[9], second[8] = 0, 0, .05
        loss = verify()
        second[0], second[8] = 1, .025
        hp_only = verify()
        second[8] = 0
        equal = verify()
        paths = [SimpleNamespace(contrast=p, failed_alternative=False) for p in (pair, loss, hp_only, equal)]
        paths.append(SimpleNamespace(contrast=None, failed_alternative=True))
        counts = cf.counts(paths, coverage=True)
        self.assertEqual(counts, dict(attempted=12, reached=5, verified=4, rests=0, full_hp=0,
            elites=0, bosses=0, act3_bosses=0, combat=4, turn_flips=2, hp_swings=3, fight_flips=1,
            early_deck=0, late_deck=0, tied=4, worse=0, better=0))
        second[8] = -1
        with self.assertRaisesRegex(ValueError, "paired HP"):
            verify()
        response[-1] = cf.binding(case, other, digest, trace, version=cf.TACTICAL)
        with self.assertRaisesRegex(ValueError, "Mismatched counterfactual evidence"):
            verify()

    def test_coverage_counters_are_combat_subsets_and_exclusive_to_coverage(self):
        deck = cf.Contrast(0, 1, -100, "room_reward_choice", "a"*64, dict(act=3))
        counts = cf.counts([SimpleNamespace(contrast=deck, failed_alternative=False)], coverage=True)
        self.assertEqual((counts["late_deck"], counts["better"]), (1, 1))
        for key in ("turn_flips", "hp_swings", "fight_flips"):
            with self.assertRaises(ValueError):
                cf.validate_counts(counts | {key: 1}, coverage=True)
        with self.assertRaises(ValueError):
            cf.validate_counts(counts, tactical=True)
        with self.assertRaises(ValueError):
            cf.validate_counts(cf.counts([], tactical=True), coverage=True)
