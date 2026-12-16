"""Offline outcome evidence from synthetic Act 1 host frames."""

from copy import deepcopy
import unittest

from src.training.act_reward import damage_bonus, fitness, validate_reward
from tests.test_act_policy import boss_trace


def enemies(frame):
    return frame["observation"]["combat"]["creatures"][1:]


class DamageTests(unittest.TestCase):
    def test_weight_by_entry_hp_even_if_damaged_and_reordered(self):
        frames = boss_trace(loss=True)
        end = frames[-1]
        left, right = enemies(end)
        left["hp"], right["hp"] = 15, 5
        end["observation"]["combat"]["creatures"][1:] = [right, left]
        end["scoring_features"].update(damage=999, reward=999)
        # 12 of 32 HP removed, not 12 of the two enemies' combined max HP.
        self.assertEqual(damage_bonus(frames, 1), 38)

    def test_healing_and_repeated_hits_only_count_net_loss_once(self):
        _, start, end = boss_trace(loss=True)
        middle = deepcopy(start)
        enemies(middle)[0]["hp"] = 1
        enemies(end)[0]["hp"] = 28
        self.assertEqual(damage_bonus([start, middle, end], 0), 0)
        enemies(end)[0]["hp"] = 17
        self.assertEqual(damage_bonus([start, middle, middle, end], 0), 25)

    def test_defeat_escape_and_disappearance_are_not_damage(self):
        _, start, end = boss_trace(loss=True)
        end["observation"]["combat"]["creatures"].pop()
        enemies(end)[0]["hp"] = 20
        for outcome in ("defeated", "escaped", "alive"):
            # A missing "alive" combatant is also rejected by the pilot's feed check.
            end["enemy_outcomes"][1]["outcome"] = outcome
            self.assertEqual(damage_bonus([start, end], 0), 20)
        end["observation"]["combat"]["creatures"].pop()
        self.assertEqual(damage_bonus([start, end], 0), 0)

    def test_summon_needs_a_baseline_in_the_same_fight(self):
        _, start, end = boss_trace(loss=True)
        prior = deepcopy(start)
        middle = deepcopy(start)
        start["observation"]["combat"]["creatures"].pop()
        enemies(middle)[1]["hp"] = 15
        enemies(end)[1]["hp"] = 5
        self.assertEqual(damage_bonus([prior, start, end], 1), 0)
        self.assertEqual(damage_bonus([prior, start, middle, end], 1), 25)


class RewardTests(unittest.TestCase):
    def setUp(self):
        self.case = dict(route=[dict(row=i, col=3, point_type=kind) for i, kind in enumerate(
            ("Monster", "Elite", "RestSite", "Elite"), 1)], outcome="death",
            points=4, fights=3, elites=1, damage_bonus=50, fitness=620)

    def test_dying_floor_is_not_completed_and_clearing_stacks_with_entry(self):
        self.assertEqual(fitness(self.case), 620)
        validate_reward(self.case)
        self.case["route"][-1]["point_type"] = "Boss"
        self.assertEqual(fitness(self.case), 920)
        self.case.update(outcome="boss_clear", damage_bonus=0, fitness=2970)
        self.assertEqual(fitness(self.case), 2970)
        validate_reward(self.case)
        with self.assertRaises(ValueError):
            validate_reward(dict(self.case, damage_bonus=1, fitness=2971))

    def test_reject_even_numerically_equal_nonintegers_and_stale_scores(self):
        for key in ("fitness", "elites", "damage_bonus"):
            for value in (float(self.case[key]), True, -1, None):
                with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                    validate_reward(dict(self.case, **{key: value}))
        with self.assertRaises(ValueError):
            validate_reward(dict(self.case, points=5))

    def test_reject_impossible_bonuses_even_with_recomputed_fitness(self):
        for change in (dict(elites=2), dict(points=0), dict(fights=1), dict(damage_bonus=101)):
            case = dict(self.case, **change)
            case["fitness"] = fitness(case)
            with self.subTest(change=change), self.assertRaises(ValueError):
                validate_reward(case)
        self.case["route"][-1]["point_type"] = "Shop"
        with self.assertRaises(ValueError):
            validate_reward(self.case)
        self.case["route"][-1]["point_type"] = "Unknown"
        validate_reward(dict(self.case, damage_bonus=100, fitness=670))
