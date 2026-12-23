"""Offline tests for full generation timing and checkpoint isolation."""

from contextlib import closing
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from unittest import TestCase

from src import act_training as training
from tests import check_campaign_speed as speed


class SpeedCheckTests(TestCase):
    def test_gate_counts_cold_and_slow_runs_even_with_fast_median(self):
        seconds = speed.timing([3, 0.5, 1, 2, 4])
        self.assertEqual(seconds, dict(first=3, warm_median=1.5, mean=2.1, maximum=4, within_two=3, under_one=1))
        report = dict(seconds=seconds, sha256="same")
        speed.verify(report, "same", 4)
        with self.assertRaises(AssertionError):
            speed.verify(report, "same", 2)
        with self.assertRaises(ValueError):
            speed.verify(report, "different", 4)
        for bad in ([1], [1, 0], [1, float("nan")]):
            with self.assertRaises(ValueError):
                speed.timing(bad)

    def test_snapshot_cannot_overwrite_existing_database_or_modify_original(self):
        source = Path(self.enterContext(TemporaryDirectory()))
        target = Path(self.enterContext(TemporaryDirectory()))
        path = training.Checkpoints(source).path
        with closing(sqlite3.connect(path)) as db, db:
            db.execute("CREATE TABLE active (id,run,gen,spec)")
            db.execute("INSERT INTO active VALUES (1,7,2,?)", (training._json(training.campaign_spec(False, True)),))
        before = path.read_bytes()
        speed.copy_run(source, target)
        with closing(sqlite3.connect(training.Checkpoints(target).path)) as db, db:
            self.assertEqual(db.execute("SELECT gen FROM active").fetchone(), (2,))
            db.execute("UPDATE active SET gen=3")
        for occupied in (source, target):
            with self.assertRaises(FileExistsError):
                speed.copy_run(source, occupied)
        self.assertEqual(path.read_bytes(), before)
