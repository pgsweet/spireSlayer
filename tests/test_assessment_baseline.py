"""Offline comparisons of synthetic frozen assessments, including evicted weights."""

from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest

from src import assessment_baseline as report
from src.training.champion_archive import receipt
from tests.test_act_training import batch


class AssessmentBaselineTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.path = report.act_training.Checkpoints(self.root).path
        with closing(sqlite3.connect(self.path)) as db:
            db.execute("CREATE TABLE champions(run, gen, cases, model, digest)")

    def save(self, run, gen, missing=(), host=0):
        policy = sha256(f"{run}-{gen}".encode()).digest()
        seeds = report.act_training.generation_seeds(run, gen, False)
        raw = json.dumps(dict(cases=batch(20000 + gen, winner=2, seeds=seeds), seeds=seeds, diversity=0.5))
        with closing(sqlite3.connect(self.path)) as db:
            db.execute("INSERT INTO champions VALUES(?, ?, ?, NULL, ?)", (run, gen, raw, receipt(raw, policy)))
            db.commit()
        header = dict(run_id=run, generation=gen, network=2, policy=policy.hex(),
                      host=report.act_training.ACT_HOSTS[host], draw=report.measurements.DRAW)
        rows = []
        for i, seed in enumerate(report.HOLDOUTS):
            row = dict(generation=gen, seed=seed, outcome="invalid")
            if i not in missing:
                row.update(outcome="boss_clear" if i == 0 else "death", hp=int(i == 0),
                           floor=16 if i < 2 else 4, boss=i < 2, kills=3, trace="a" * 64)
            rows.append(row)
        path = report.measurements._path(self.root, run, gen)
        path.write_text(json.dumps(dict(header=header, rows=rows)), encoding="utf-8")
        return path

    def test_compare_same_generation_same_host_only_on_common_valid_seeds(self):
        self.save(1, 25)
        self.save(2, 25)
        self.save(1, 50, [2])
        self.save(2, 50, [3])
        self.save(1, 100)
        self.save(3, 25, range(50), host=1)
        before = self.path.read_bytes()
        hosts = sorted(report.baseline(self.root)["hosts"], key=lambda h: h["assessments"])
        self.assertEqual(before, self.path.read_bytes())
        self.assertEqual(len(hosts), 2)
        self.assertIsNone(hosts[0]["latest"][0]["observed"]["mean_death_floor"])
        self.assertEqual(hosts[1]["latest"][0]["generation"], 100)
        common = hosts[1]["latest_common"]
        self.assertEqual(len(common["matched_seeds"]), 48)
        for row in common["runs"]:
            self.assertEqual(row["generation"], 50)
            self.assertEqual(row["observed"]["valid"], 49)
            self.assertEqual(row["matched"]["death_floors"], {4: 46, 16: 1})
            self.assertEqual(row["matched"]["boss_reaches"], 2)
            self.assertEqual(row["matched"]["clears"], 1)

    def test_reject_changed_network_policy_draw_and_duplicate_seed(self):
        path = self.save(1, 25)
        original = path.read_bytes()
        for field, value in (("network", 3), ("policy", "0" * 64), ("draw", 0), ("seed", report.HOLDOUTS[1])):
            data = json.loads(original)
            target = data["rows"][0] if field == "seed" else data["header"]
            target[field] = value
            path.write_text(json.dumps(data), encoding="utf-8")
            with self.assertRaises(ValueError):
                report.baseline(self.root)
