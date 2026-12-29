"""Boss deck diagnostics use only evidence available before a recorded visit."""

from contextlib import closing
from copy import deepcopy
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from unittest import TestCase

from src import act_worker as worker
from tests import analyze_ppo_decks as decks
from tests.check_linked_build import RETURNING_HOSTS
from tests.test_act_speed import campaign_case
from tests.test_ppo_inventory import sample


def visit(cards, hp, won):
    case = sample(won)
    case["metrics"]["bosses"][-1].update(cards=cards, hp=hp)
    return case


class DeckTests(TestCase):
    def test_entry_deck_counts_copies_and_net_increases_without_later_inventory(self):
        case = sample()
        original = deepcopy(case)
        result = decks.summary([("overgrowth", case)])
        self.assertEqual(case, original)
        first, second, last = result["bosses"]
        self.assertEqual(first["wins"], 1)  # The campaign ended in Act 3.
        self.assertEqual(first["won"]["deck"], 4)
        self.assertEqual(first["won"]["unique"], 3)
        self.assertEqual(first["won"]["relics"], 2)
        self.assertEqual(first["cards"]["A"]["with_card"], dict(visits=1, wins=1))
        self.assertEqual(first["cards"]["A"]["copies"], 2)
        self.assertEqual(first["cards"]["A"]["increases"], 2)
        self.assertEqual(first["cards"]["BASH"]["increases"], 0)
        self.assertNotIn("A", second["cards"])
        self.assertEqual(last["cards"]["A"]["increases"], 1)
        self.assertEqual(last["cards"]["B"]["increases"], 0)
        self.assertNotIn("DEFEND_IRONCLAD", last["cards"])
        self.assertEqual(last["lost"]["deck"], 3)
        self.assertIsNone(last["won"]["deck"])
        self.assertEqual(json.loads(json.dumps(result, allow_nan=False)), result)

    def test_only_reached_bosses_and_recorded_decks_contribute(self):
        missing = sample()
        del missing["metrics"]["bosses"]
        early = sample()
        early["acts"][-1]["route"] = [dict(point_type="Monster")]
        early["metrics"]["bosses"].pop()
        invalid = dict(outcome="invalid", reason="native_error")
        result = decks.summary([("overgrowth", c) for c in (missing, early, invalid)])
        self.assertEqual((result["valid"], result["invalid"]), (2, {"native_error": 1}))
        last = result["bosses"][-1]
        self.assertEqual((last["visits"], last["measured"]), (1, 0))
        self.assertEqual(last["cards"], {})
        self.assertEqual(last["lost"]["visits"], 0)

    def test_overlapping_area_and_hp_bands_only(self):
        rows = [("overgrowth", visit(["A"], 20, True)),
                ("overgrowth", visit(["B"], 1, False)),
                ("overgrowth", visit(["A"], 21, False)),
                ("underdocks", visit(["A"], 20, False))]
        report = decks.summary(rows)["bosses"][-1]
        card = report["cards"]["A"]
        self.assertEqual(card["with_card"], dict(visits=3, wins=1))
        self.assertEqual(card["without_card"], dict(visits=1, wins=0))
        self.assertEqual(card["overlap"], dict(with_card=1, without_card=1, gap_pp=100))
        self.assertEqual(report["areas"]["underdocks"], dict(visits=1, wins=0))
        self.assertIsNone(decks.summary(rows[1:])["bosses"][-1]["cards"]["A"]["overlap"]["gap_pp"])

    def test_verified_abandonment_keeps_prior_clears_and_excludes_unreached_boss(self):
        case = sample()
        case["outcome"] = "abandoned"
        case["acts"][-1]["route"] = [dict(point_type="Unknown")]
        case["metrics"]["bosses"].pop()
        invalid = dict(outcome="invalid", reason="abandon_run")
        report = decks.summary([("overgrowth", case), ("underdocks", invalid)])
        self.assertEqual((report["valid"], report["abandoned"], report["invalid"]), (1, 1, {"abandon_run": 1}))
        self.assertEqual([b["wins"] for b in report["bosses"]], [1, 1])

    def test_pool_within_band_differences_by_overlap(self):
        rows = [("overgrowth", visit(["A"], 60, True)), ("overgrowth", visit(["B"], 60, False))]
        rows += [("overgrowth", visit(["A"], 61, False))] * 3 + [("overgrowth", visit(["B"], 61, True))]
        result = decks.summary(rows)["bosses"][-1]["cards"]
        self.assertEqual(result["A"]["overlap"]["gap_pp"], -20)
        self.assertEqual(result["B"]["overlap"]["gap_pp"], 20)

    def test_window_keeps_slot_area_and_rejects_unrelated_history(self):
        db = self.enterContext(closing(sqlite3.connect(":memory:")))
        db.execute("CREATE TABLE batches(run,n,record)")
        for run, n in ((1, 4), (1, 3), (2, 4)):
            raw = json.dumps(dict(cases=[sample(won) for won in (True, False, True, False)]))
            db.execute("INSERT INTO batches VALUES(?,?,?)", (run, n, raw))
        report = decks.summary(decks._training(db, 1, 4))
        self.assertEqual(report["valid"], 4)
        self.assertEqual(report["bosses"][-1]["areas"],
                         {"overgrowth": dict(visits=2, wins=2), "underdocks": dict(visits=2, wins=0)})

    def test_frozen_files_require_matching_lineage_and_complete_unique_maps_in_each_area(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        seeds = ("SPIREQ0001", "SPIREQ0002")
        invalid = dict(seed=seeds[1], draw=worker.PPO_GROUP_DRAW, outcome="invalid", reason="native_error")
        valid = campaign_case(seeds[0], worker.PPO_GROUP_DRAW, 0)
        previous = {area: "old" + area for area in RETURNING_HOSTS}
        panel = dict(mode="25", actor="abc", cases=[invalid, valid])

        def write(hosts, **changes):
            for area, pin in hosts.items():
                row = dict(panel, area=area, host=pin)
                if area == "underdocks":
                    row.update(changes)
                (root / f"{area}-25.json").write_text(json.dumps(row))

        def read():
            return decks.frozen(root, "25", "abc", seeds, previous)

        write(RETURNING_HOSTS)
        result = read()
        self.assertEqual(result["valid"], 2)
        self.assertEqual(result["invalid"], {"native_error": 2})
        self.assertEqual(result["hosts"], RETURNING_HOSTS)
        for change in (dict(actor="other"), dict(host=previous["underdocks"]), dict(mode="50"), dict(cases=[valid]),
                       dict(cases=[valid, valid]), dict(cases=[dict(invalid, reason="unknown"), valid]),
                       dict(cases=[dict(invalid, draw=9), valid]), dict(cases=[invalid, dict(valid, hp=99)])):
            write(RETURNING_HOSTS, **change)
            with self.assertRaises(ValueError):
                read()
        write(previous)
        self.assertEqual(read()["hosts"], previous)
