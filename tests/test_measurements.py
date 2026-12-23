"""Periodic assessment uses frozen saved parents and independent evaluation maps."""
from contextlib import contextmanager, nullcontext
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from src import act_worker, holdout, measurements
from src.act_training import ActTraining
from src.dashboard import Runs
from src.training.act_policy import policy
from tests.test_act_worker import result


class MeasurementsTests(TestCase):
    def test_archived_policy_verifies_old_assessment_without_replaying(self):
        from src.frozen_champion import WeightsEvicted
        from hashlib import sha256
        report = measurements.measure(None, self.folder, 6, 25)
        digest = sha256(act_worker.pack_policy(self.model)).hexdigest()
        for expected in (digest, "0" * 64):
            with patch.object(measurements, "load_champion", side_effect=WeightsEvicted(6, 25, 11, expected)):
                if expected == digest:
                    self.assertEqual(measurements.read(self.folder, 6, 25), report)
                else:
                    with self.assertRaises(ValueError):
                        measurements.read(self.folder, 6, 25)
        self.compare.assert_called_once()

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

    def test_previous_host_reports_still_require_exact_frozen_identity(self):
        saved = measurements.measure(None, self.folder, 6, 25)
        path = measurements._path(self.folder, 6, 25)
        report = json.loads(path.read_bytes())
        for host in measurements.ACT_HOSTS:
            report["header"]["host"] = host
            path.write_text(json.dumps(report))
            self.assertEqual(measurements.read(self.folder, 6, 25), saved)
        for field, changed in (("host", "other"), ("policy", "0" * 64)):
            bad = dict(report, header=dict(report["header"], **{field: changed}))
            path.write_text(json.dumps(bad))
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

    def _resuming(self):
        job = ActTraining(Runs(self.folder), ("root",))
        job.run_id, job.target = 6, 50
        job.history = [dict(cases=[{}, {}])] * 25
        job.batches = [[] for _ in job.history]

        def generation(runtime):
            self.assertEqual(runtime, "campaign")
            job.history.append(dict(cases=[{}, {}]))
            job.batches.append([])

        job._generation = generation
        measurements.load_champion.side_effect = lambda _, n: (self.model, dict(self.info, generation=n))
        self.compare.side_effect = holdout.compare
        return job

    def test_reuse_independent_pool_on_resume_still_rechecks_host_and_recycles_at_limit(self):
        job = self._resuming()
        counts = []
        closed = []

        @contextmanager
        def lane(root, directory, *, act, pooled, campaign):
            self.assertEqual((root, directory, act, pooled, campaign), ("root", "evaluation", True, True, False))
            counts.append(0)

            def send(request):
                counts[-1] += 1
                return result(*request[:3]), request[4]

            try:
                yield send
            finally:
                closed.append(counts[-1])

        def prepared(root, *, campaign=False):
            if campaign:
                return nullcontext("campaign")
            return act_worker._Lanes((root, "evaluation", "digest"), 1)

        bridge = act_worker.bridge
        with (patch.object(act_worker, "prepared", side_effect=prepared) as build,
              patch.object(bridge, "_lane", lane), patch.object(bridge, "verify_sources") as verify,
              patch.object(bridge, "_host_digest", return_value="digest") as digest):
            job._run()
        self.assertEqual(job.status, "completed")
        self.assertEqual([(r["generation"], r["valid"]) for r in job.measurements], [(25, 50), (50, 50)])
        self.assertEqual((verify.call_count, digest.call_count), (2, 2))
        self.assertEqual(build.call_count, 2)  # one campaign, one Act 1
        self.assertEqual(counts, [64, 36])
        self.assertEqual(closed, counts)

    def test_failed_assessment_drops_pool_and_cancellation_closes_replacement(self):
        job = self._resuming()
        events = []

        @contextmanager
        def prepared(root, *, campaign=False):
            pool = "campaign" if campaign else job.generation
            events.append(("start", pool))
            try:
                yield pool
            finally:
                events.append(("stop", pool))

        def measure(pool, directory, run, generation, cancelled):
            self.assertEqual(pool, generation)
            if generation == 25:
                raise ValueError("invalid assessment")
            cancelled.set()
            raise InterruptedError

        with (patch.object(act_worker, "prepared", prepared),
              patch.object(measurements, "measure", measure), self.assertLogs("src.act_training")):
            job._run()
        self.assertEqual(job.status, "cancelled")
        self.assertEqual(job.generation, 50)
        self.assertIsNone(job.assessing)
        self.assertEqual(job.measurements, [])
        self.assertEqual([item for item in events if item[1] != "campaign"],
                         [("start", 25), ("stop", 25), ("start", 50), ("stop", 50)])

    def test_assessment_shutdown_error_leaves_committed_training_intact(self):
        job = self._resuming()
        job.target = 26

        @contextmanager
        def prepared(root, *, campaign=False):
            yield "campaign" if campaign else "holdout"
            if not campaign:
                raise OSError("private path")

        with (patch.object(act_worker, "prepared", prepared),
              patch.object(measurements, "measure", return_value=dict(generation=25)),
              self.assertLogs("src.act_training")):
            job._run()
        self.assertEqual((job.status, job.generation, job.error), ("completed", 26, None))
        self.assertEqual(job.measurements, [dict(generation=25, trials=1250)])
        self.assertIn("shut down", job.measurement_error)
        self.assertNotIn("private", job.measurement_error)
