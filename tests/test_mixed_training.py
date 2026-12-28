"""Offline dashboard contracts for training on both first areas."""

from contextlib import nullcontext
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from src import act_worker, holdout, ppo_checkpoint as store
from src.dashboard import Runs
from src.ppo_training import PPOTraining
from src.training import act_policy, ppo
from tests import test_dashboard
from tests.test_act_speed import campaign_case
from tests.test_ppo_training import attention_rollouts


MIXED = dict(fresh=True, attention=True, action=True, extended=True, relic_bonus=False,
             mixed=True, updates=1)


class DashboardTests(TestCase):
    setUp = test_dashboard.DashboardTests.setUp
    start_server = test_dashboard.DashboardTests.start_server
    restart = test_dashboard.DashboardTests.restart
    post = test_dashboard.DashboardTests.post
    request = test_dashboard.DashboardTests.request

    def test_explicit_new_environment_only(self):
        self.restart((Path("fake"),))
        path = "/api/ppo-training"
        params = dict(MIXED, update=0, run_id=0)
        for extra in (dict(warm=True), dict(warm=1), dict(warm=False), dict(mixed=1),
                      dict(mixed=False), dict(action=False), dict(extended=False), dict(relic_bonus=True),
                      dict(fresh=False), dict(source={}), dict(area="underdocks")):
            self.assertEqual(self.post(json.dumps(params | extra), path)[0], 400, extra)
        with patch.object(PPOTraining, "request", return_value=9) as request:
            for payload in (params, dict(params, warm=True)):
                self.assertEqual(self.post(json.dumps(payload), path)[0], 201)
                request.assert_called_once_with(**payload, stop=False)
                request.reset_mock()


class MixedJobTests(TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.object(act_worker, "prepared", return_value=nullcontext("original")))
        self.lanes = act_worker._Lanes((None, None), 2, campaign=True, mixed=True)
        self.mixed = self.enterContext(patch.object(act_worker, "prepared_mixed", return_value=nullcontext(self.lanes)))
        self.collect = self.enterContext(patch.object(act_worker, "run_rollouts", side_effect=attention_rollouts))

    def load(self):
        return PPOTraining(Runs(self.root), (None,))

    def run_job(self, job, **kwargs):
        result = job.request(job.update, job.run_id, **kwargs)
        self.assertIsNotNone(result)
        job.runs.worker.join(15)
        self.assertEqual(job.status, "completed", job.error)
        return result

    def test_mixed_fresh_restore_and_refuse_environment_change(self):
        job = self.load()
        run = self.run_job(job, **MIXED)
        self.assertIs(self.collect.call_args.args[0], self.lanes)
        self.assertTrue(job.view()["mixed"])
        self.assertIsNone(job.view()["source"])
        job = self.load()
        self.assertTrue(job.mixed)
        before = job.store.path.read_bytes()
        with self.assertRaisesRegex(ValueError, "environment"):
            job._batch(act_worker._Lanes(None, 2, campaign=True))
        for options in (dict(extended=False, relic_bonus=False), dict(extended=True, relic_bonus=True),
                        dict(mixed=True), dict(warm=True), dict(MIXED, warm=True)):
            with self.assertRaises(ValueError):
                job.request(1, run, **(dict(updates=1) | options))
        self.assertEqual(job.store.path.read_bytes(), before)
        self.assertEqual(self.run_job(job, updates=1), run)
        self.assertEqual(self.mixed.call_count, 2)
        self.assertEqual(ppo.pack(self.load().state), ppo.pack(job.state))

    def test_recurring_campaign_uses_both_areas_and_reloads(self):
        self.enterContext(patch.object(store, "INTERVAL", 1))
        self.enterContext(patch.object(store, "CAMPAIGN_INTERVAL", 1))
        rows = [dict(generation=1, seed=s, outcome="invalid") for s in act_worker.HOLDOUTS]
        panel = [campaign_case(s, store.CAMPAIGN_DRAW, 0) for s in act_worker.COMBAT_HOLDOUTS]
        job = self.load()
        with patch.object(holdout, "compare", return_value=rows) as intro, \
                patch.object(act_worker, "run_ppo_holdout", return_value=panel) as full:
            self.run_job(job, **MIXED)
        self.assertEqual(intro.call_args.args[0], "original")
        self.assertIs(full.call_args.args[0], self.lanes)
        saved = self.load().assessments
        self.assertEqual(saved, job.assessments)
        self.assertEqual(set(saved[0]["campaign"]["areas"]), set(act_worker.MIXED_AREAS))
        with self.assertRaisesRegex(ValueError, "environment"):
            job._assess(None, None)

    def test_warm_start_preserves_policy_only_and_rolls_back_on_failure(self):
        job = self.load()
        old = self.run_job(job, fresh=True, action=True, extended=True, relic_bonus=False, updates=1)
        self.assertFalse(job.mixed)
        before = ppo.pack(job.state)
        actor = act_policy.pack(job.state.actor)
        with patch.object(job.store, "save", side_effect=OSError("write failed")), self.assertLogs("src.ppo_training"):
            job.request(1, old, **MIXED, warm=True)
            job.runs.worker.join(15)
        self.assertEqual((job.run_id, job.update, job.status, job.mixed, job.source),
                         (old, 1, "failed", False, None))
        self.assertEqual(ppo.pack(self.load().state), before)
        with patch.object(ppo, "update", wraps=ppo.update) as learn:
            new = self.run_job(job, **MIXED, warm=True)
            initial = learn.call_args.args[0]
            self.assertEqual(ppo.pack(initial), ppo.pack(ppo.upgrade_turn(ppo.initialize(act_policy.unpack(actor)))))
        self.assertNotEqual(new, old)
        self.assertEqual(job.update, 1)
        resumed = self.load()
        self.assertEqual(resumed.view()["source"], dict(run_id=old, update=1,
                                                       actor_sha256=sha256(actor).hexdigest()))
        self.run_job(resumed, updates=1)
        self.assertEqual(self.load().source, job.source)
