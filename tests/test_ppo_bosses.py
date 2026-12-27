"""Boss reporting from already verified PPO campaigns."""

from copy import deepcopy
import json
from unittest import TestCase

from src.training import ppo_bosses


def trial(*bosses, won=False):
    return dict(acts=[dict(boss=name, route=[dict(point_type="Boss")], cleared=i < len(bosses) or won)
                      for i, name in enumerate(bosses, 1)])


class PpoBossTests(TestCase):
    def test_route_visits_not_scheduled_bosses_and_separate_acts(self):
        early = trial("A", "B", "C")
        early["acts"][-1]["route"][-1]["point_type"] = "Monster"
        cases = [early, trial("A", "B", "B"), trial("A", "B", "B", won=True),
                 trial("A", "A"), trial("Z", "C")]
        rows = ppo_bosses.combine([ppo_bosses.summarize(cases)])
        self.assertEqual([(r["act"], r["boss"], r["attempts"], r["wins"]) for r in rows],
                         [(1, "A", 4, 4), (1, "Z", 1, 1), (2, "B", 3, 3),
                          (2, "A", 1, 0), (2, "C", 1, 0), (3, "B", 2, 1)])
        self.assertEqual(rows[-1], dict(act=3, boss="B", attempts=2, wins=1, hp=None, deck=None,
                                       relics=None, damage=None, samples=0, relic_samples=0, damage_samples=0))
        self.assertEqual(json.loads(json.dumps(rows, allow_nan=False)), rows)

    def test_pool_measured_entry_totals_and_keep_distinct_sample_counts(self):
        cases = [trial("A", "B", "C", won=i == 0) for i in range(6)]
        for i, case in enumerate(cases[:5]):
            case["metrics"] = dict(floors=[[1], [2], [3, i]])
            case["deck"] = [{"model_id": "AFTER"}]
            case["relics"] = ["AFTER"]
            if i < 4:
                case["metrics"]["bosses"] = [
                    dict(hp=50, cards=["FIRST"], damage_bp=10000),
                    dict(hp=60, cards=["SECOND"], damage_bp=10000),
                    dict(hp=10 + i, cards=["THIRD"] * (i + 1), damage_bp=[10000, 0, 5002, None][i]),
                ]
        original = deepcopy(cases)
        batches = [ppo_bosses.summarize(cases[:1]), ppo_bosses.summarize(cases[1:])]
        saved = deepcopy(batches)
        rows = ppo_bosses.combine(iter(batches))
        self.assertEqual(rows[-1], dict(act=3, boss="C", attempts=6, wins=1, hp=11.5, deck=2.5,
                                       relics=2, damage=50.01, samples=4, relic_samples=5, damage_samples=3))
        self.assertEqual(rows, ppo_bosses.combine([ppo_bosses.summarize(cases)]))
        self.assertEqual(cases, original)
        self.assertEqual(batches, saved)

    def test_empty_and_no_boss_visits(self):
        case = trial("A")
        case["acts"][0]["route"] = [dict(point_type="Elite")]
        self.assertEqual(ppo_bosses.combine([]), [])
        self.assertEqual(ppo_bosses.combine([ppo_bosses.summarize([]), ppo_bosses.summarize([case])]), [])
