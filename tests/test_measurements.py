"""Periodic assessment uses frozen saved parents and independent evaluation maps."""
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from src import act_worker, measurements
from src.act_training import ActTraining
from src.dashboard import Runs
from src.training.act_policy import policy


class MeasurementsTests(TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(TemporaryDirectory()))
        self.info = dict(run_id=6, generation=25, network=11)
        self.model = policy(31)
        self.enterContext(patch.object(measurements, "load_champion", return_value=(self.model, self.info)))
        self.rows = [dict(generation=25, seed=s, outcome="invalid") for s in act_worker.HOLDOUTS]
        self.rows[0].update(outcome="boss_clear", hp=5, kills=7, floor=16, boss=True, trace="0"*64)
        self.compare = self.enterContext(patch.object(measurements, "compare", return_value=self.rows))

    def test_measurements_use_champion_and_keep_errors_out_of_means(self):
        before = act_worker.pack_policy(self.model)
        result = measurements.measure(None, self.folder, 6, 25)
        self.assertEqual((result["valid"], result["invalid"], result["wins"], result["floor"]),
                         (1, 49, 1, 16))
        self.assertEqual(self.compare.call_args.args[1][0][2], before)
        self.assertEqual(self.compare.call_args.args[2], 71001)
        self.assertEqual(act_worker.pack_policy(self.model), before)
        self.assertEqual(measurements.read(self.folder, 6, 25), result)
        self.assertIsNone(measurements.read(self.folder, 7, 25))
        self.model._b1[0] += 1
        with self.assertRaises(ValueError):
            measurements.read(self.folder, 6, 25)

    def test_rejects_missing_duplicate_or_wrong_trial_and_does_not_replace_good_report(self):
        saved = measurements.measure(None, self.folder, 6, 25)
        for bad in (self.rows[:-1], self.rows[:-1] + [self.rows[0]],
                    self.rows[:-1] + [dict(self.rows[-1], generation=50)]):
            self.compare.return_value = bad
            with self.assertRaises(ValueError):
                measurements.measure(None, self.folder, 6, 25)
            self.assertEqual(measurements.read(self.folder, 6, 25), saved)
        for run, n in ((7, 25), (6, 24), (6, 0)):
            with self.assertRaises(ValueError):
                measurements.measure(None, self.folder, run, n)

    def test_after_commit_uses_independent_pool_and_preserves_training_on_error(self):
        job = ActTraining(Runs(self.folder), ("root",))
        job.run_id = 6
        job.history = [dict(cases=[{}, {}])] * 24
        job.batches = [[] for _ in job.history]
        with patch.object(act_worker, "prepared", return_value=nullcontext("holdout")) as prepare:
            job._assess()
            prepare.assert_not_called()
            job.history.append(dict(cases=[dict(seed="A"), dict(seed="B")]))
            job.batches.append([])
            with patch.object(measurements, "measure", side_effect=RuntimeError("private")), \
                    self.assertLogs("src.act_training"):
                job._assess()
            self.assertEqual(job.generation, 25)
            self.assertEqual(job.measurements, [])
            self.assertNotIn("private", job.measurement_error)
            prepare.assert_called_once_with("root")
            job._assess()
            job._assess()
            self.assertEqual(job.measurements[0]["trials"], 1250)
            self.assertIsNone(job.measurement_error)
            self.assertEqual(len(job.measurements), 1)
            self.assertIsNone(job.assessing)
            self.compare.assert_called_once()
            self.assertEqual(self.compare.call_args.args[0], "holdout")
            self.assertFalse(job.store.path.exists())

    def test_cancelled_evaluation_does_not_persist_a_partial_report(self):
        job = ActTraining(Runs(self.folder), ("root",))
        job.cancelled.set()
        with self.assertRaises(InterruptedError):
            measurements.measure(None, self.folder, 6, 25, job.cancelled)
        self.assertIsNone(measurements.read(self.folder, 6, 25))
