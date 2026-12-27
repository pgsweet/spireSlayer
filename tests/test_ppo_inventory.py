"""Reporting from complete campaign evidence, separate from the learner."""
import json
from unittest import TestCase

from src.training import ppo_inventory as inventory


def sample(won=False):
    # A disappears and is later seen again, B upgrades in place.
    stage = dict(boss="QUEEN_BOSS", route=[dict(point_type="Boss")], cleared=True)
    return dict(acts=[stage, stage, dict(stage, cleared=won)],
                outcome="victory" if won else "death",
                metrics=dict(held=[["BURNING_BLOOD", "OLD"], ["OLD", "NEW"], ["NEW"]],
                             floors=[[2], [2], [1]],
                             bosses=[dict(cards=names, hp=20, damage_bp=None) for names in
                                     (["A", "A", "B", "BASH"], ["B", "BASH"], ["A", "B", "C"])]),
                deck=[dict(model_id=name, upgrades=1) for name in ["A", "B", "B", "DEFEND_IRONCLAD"]],
                relics=["NEW", "END"])


class InventoryTests(TestCase):
    def test_gains_deduplicate_games_and_count_positive_differences_only(self):
        rows = [inventory.summarize([sample()]), inventory.summarize([sample(True)])]
        result = inventory.combine(rows)
        self.assertEqual(result["games"], 2)
        self.assertEqual(result["bosses"][-1]["wins"], 1)
        cards = {r["name"]: r for r in result["cards"]}
        self.assertEqual(cards["A"], dict(name="A", gained=6, games=2, act3=2, wins=1,
                                         held=2, copies=2, upgraded=2))
        self.assertEqual(cards["B"]["gained"], 4)
        self.assertEqual(cards["B"]["copies"], 4)
        self.assertEqual(cards["C"]["games"], 2)
        self.assertEqual(cards["C"]["held"], 0)
        self.assertEqual(cards["DEFEND_IRONCLAD"]["gained"], 2)
        self.assertEqual(cards.get("BASH", {}).get("gained", 0), 0)
        relics = {r["name"]: r for r in result["relics"]}
        self.assertEqual(relics["OLD"]["held"], 0)
        self.assertEqual(relics["OLD"]["games"], 2)
        self.assertEqual(relics["NEW"]["gained"], 2)
        self.assertEqual(relics["END"]["gained"], 2)
        self.assertNotIn("BURNING_BLOOD", relics)
        self.assertEqual(result, inventory.combine(rows))
        self.assertEqual(result, json.loads(json.dumps(result, allow_nan=False)))

    def test_legacy_end_inventory_with_starters_no_boss_and_no_valid_games(self):
        case = sample()
        del case["metrics"]
        case["acts"] = [dict(route=[dict(point_type="Elite")], cleared=False, boss="A")]
        case["relics"].append("BURNING_BLOOD")
        report = inventory.combine([inventory.summarize([case])])
        self.assertEqual(report["bosses"], [])
        self.assertEqual(report["games"], 1)
        self.assertTrue(all(not r["act3"] and not r["wins"] for r in report["cards"]))
        self.assertEqual(next(r for r in report["cards"] if r["name"] == "DEFEND_IRONCLAD")["gained"], 0)
        self.assertEqual(next(r for r in report["relics"] if r["name"] == "BURNING_BLOOD")["gained"], 0)
        self.assertEqual(inventory.combine([inventory.summarize([])]),
                         dict(games=0, bosses=[], cards=[], relics=[]))
