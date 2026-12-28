"""Offline dashboard contracts for training on both first areas."""

from contextlib import closing, nullcontext
from hashlib import sha256
import json
import sqlite3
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
                      dict(v9=False), dict(v9=1), dict(from_update=1), dict(from_update=True),
                      dict(v9=True, warm=True, from_update=None),
                      dict(mixed=False), dict(action=False), dict(extended=False), dict(relic_bonus=True),
                      dict(fresh=False), dict(source={}), dict(area="underdocks")):
            self.assertEqual(self.post(json.dumps(params | extra), path)[0], 400, extra)
        with patch.object(PPOTraining, "request", return_value=9) as request:
            for payload in (params, dict(params, warm=True), dict(params, v9=True),
                            dict(params, v9=False, warm=True, from_update=1, update=2),
                            dict(params, v9=True, warm=True, from_update=1, update=2)):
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

    def test_v9_branch_from_retained_mixed_actor_and_resume(self):
        self.enterContext(patch.object(store, "INTERVAL", 2))
        rows = [dict(generation=2, seed=s, outcome="invalid") for s in act_worker.HOLDOUTS]
        self.enterContext(patch.object(holdout, "compare", return_value=rows))
        job = self.load()
        old = self.run_job(job, **dict(MIXED, updates=3))
        expected = job.store.load_actor(old, 2)[2]
        before = job.store.path.read_bytes()
        source = dict(run_id=old, update=2, parent_update=3,
                      actor_sha256=sha256(act_policy.pack(expected)).hexdigest())
        with closing(sqlite3.connect(job.store.path)) as db:
            store._check_active_source(db, source)
            for invalid in (dict(parent_update=4), dict(actor_sha256="0" * 64), dict(update=1)):
                with self.subTest(invalid=invalid), self.assertRaisesRegex(ValueError, "Stale PPO warm start"):
                    store._check_active_source(db, source | invalid)
        for change in (dict(from_update=True), dict(from_update=1), dict(from_update=3),
                       dict(from_update=4), dict(from_update=2, warm=None), dict(mixed=None)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                job.request(3, old, **(dict(MIXED, warm=True, v9=True) | change))
        self.assertEqual(job.store.path.read_bytes(), before)
        with patch.object(ppo, "update", wraps=ppo.update) as learn:
            new = self.run_job(job, **MIXED, warm=True, v9=True, from_update=2)
            self.assertTrue(learn.call_args.kwargs["v9"])
            self.assertEqual(act_policy.pack(learn.call_args.args[0].actor), act_policy.pack(expected))
        self.assertNotEqual(new, old)
        restored = self.load()
        self.assertEqual(restored.source["update"], 2)
        self.assertTrue(restored.view()["v9"])
        with self.assertRaises(ValueError):
            restored.request(1, new, updates=1, v9=True)
        self.run_job(restored, updates=1)
        self.assertTrue(self.load().v9)
        self.assertEqual(self.load().source, restored.source)
        self.assertEqual(ppo.pack(self.load().state), ppo.pack(restored.state))

    def test_mixed_control_can_branch_without_changing_objective(self):
        self.enterContext(patch.object(store, "INTERVAL", 2))
        rows = [dict(generation=2, seed=s, outcome="invalid") for s in act_worker.HOLDOUTS]
        self.enterContext(patch.object(holdout, "compare", return_value=rows))
        job = self.load()
        old = self.run_job(job, **dict(MIXED, updates=3))
        expected = job.store.load_actor(old, 2)[2]
        with patch.object(ppo, "update", wraps=ppo.update) as learn:
            new = self.run_job(job, **MIXED, warm=True, v9=False, from_update=2)
            self.assertFalse(learn.call_args.kwargs["v9"])
            self.assertEqual(act_policy.pack(learn.call_args.args[0].actor), act_policy.pack(expected))
        restored = self.load()
        self.assertFalse(restored.v9)
        self.assertEqual((restored.run_id, restored.source["update"]), (new, 2))

    def test_v9_warm_start_from_latest_keeps_saved_actor_and_resets_optimizer(self):
        job = self.load()
        old = self.run_job(job, **MIXED)
        expected = ppo.upgrade_turn(ppo.initialize(job.state.actor))
        with patch.object(ppo, "update", wraps=ppo.update) as learn:
            self.assertNotEqual(self.run_job(job, **MIXED, warm=True, v9=True), old)
            self.assertEqual(ppo.pack(learn.call_args.args[0]), ppo.pack(expected))
        self.assertTrue(self.load().v9)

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
