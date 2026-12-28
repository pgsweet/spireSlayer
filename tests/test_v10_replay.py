"""V10 replay sampling, credit and counter invariants on synthetic observations."""

from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from src.training import counterfactual as cf


class TargetTests(TestCase):
    def picker(self, kind, bucket, act=None, skip=0):
        with patch.object(cf, "v10_target", return_value=cf.Target(kind, act, skip, bucket)):
            return cf.Intervention(42, cf.V10)

    @staticmethod
    def obs(hp, reward=None):
        actions = [dict(parameters=dict(reward_kind=reward))] if reward else []
        return dict(visible=dict(current_hp=hp, max_hp=80, floor=2), decision=dict(legal_actions=actions))

    def test_health_strata_choose_a_prompt_without_inspecting_the_move(self):
        for group, wrong, right in (("full", 79, 80), ("injured", 80, 79)):
            fork = self.picker("rest_choice", group)
            self.assertFalse(fork.matches(0, 0, "rest_choice", self.obs(wrong)))
            self.assertFalse(fork.matches(1, 0, "card_choice", self.obs(right)))
            self.assertTrue(fork.matches(2, 0, "rest_choice", self.obs(right)))
            self.assertFalse(fork.matches(3, 0, "rest_choice", self.obs(right)))

    def test_late_replay_uses_the_current_room_and_act_only(self):
        for name in ("Elite", "Boss"):
            fork = self.picker("combat_action", name, 2, 1)
            route = [dict(point_type=name)]
            self.assertFalse(fork.matches(0, 1, "combat_action", self.obs(70), route))
            self.assertFalse(fork.matches(1, 2, "combat_action", self.obs(70), [dict(point_type="Monster")]))
            self.assertFalse(fork.matches(2, 2, "combat_action", self.obs(70), route))
            self.assertTrue(fork.matches(3, 2, "combat_action", self.obs(70), route))
        deck = self.picker("room_reward_choice", "deck", 1)
        self.assertFalse(deck.matches(0, 0, "room_reward_choice", self.obs(55, "card")))
        self.assertFalse(deck.matches(1, 1, "room_reward_choice", self.obs(55, "gold")))
        self.assertTrue(deck.matches(2, 1, "room_reward_choice", self.obs(55, "card")))

    def test_stable_plan_covers_later_acts_and_both_health_bands(self):
        plans = [cf.v10_target(i) for i in range(500)]
        self.assertEqual(plans, [cf.v10_target(i) for i in range(500)])
        self.assertEqual({(p.bucket, p.act) for p in plans},
                         {("full", None), ("injured", None)} |
                         {(room, act) for room in ("Elite", "Boss", "deck") for act in (1, 2)})

    def test_credit_is_balanced_by_health_without_using_action_names(self):
        class Path:
            def __len__(self):
                return 1

        def path(hp, kind="rest_choice"):
            row = Path()
            row.samples = [SimpleNamespace(mask=np.array([True, True]), action=0)]
            row.failed_alternative = False
            row.contrast = cf.Contrast(0, 1, 1000, kind, "d"*64, dict(hp=hp, maximum=80, room="Boss"))
            return row
        paths = [path(80), path(62), path(40), path(51), path(18, "combat_action")]
        raw = cf.coefficients(paths, 1000.)
        balanced = cf.coefficients(paths, 1000., balance=True)
        self.assertAlmostEqual(balanced[0, 0], sum(balanced[1:4, 0]))
        self.assertLessEqual(np.abs(balanced).max(), 4)
        np.testing.assert_array_equal(balanced[-1], raw[-1])
        np.testing.assert_array_equal(balanced.sum(1), 0)
        paths.append(path(55))
        paths[-1].contrast = None
        paths[-1].failed_alternative = True
        info = cf.counts(paths)
        self.assertEqual(info, dict(attempted=8, reached=6, verified=5, rests=4, full_hp=1,
                                    elites=0, bosses=1, late_deck=0))
        cf.validate_counts(info)
        for bad in (dict(full_hp=5), dict(elites=1), dict(verified=7), dict(reached=9), dict(full_hp=True)):
            with self.assertRaises(ValueError):
                cf.validate_counts(info | bad)
