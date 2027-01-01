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
from src.training import act_policy, counterfactual, ppo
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

    def test_parent_only_on_explicit_coverage_warm_start(self):
        self.restart((Path("fake"),))
        path = "/api/ppo-training"
        params = dict(MIXED, update=2, run_id=5, coverage=True, warm=True, from_parent=True)
        with patch.object(PPOTraining, "request", return_value=9) as request:
            for change in (dict(from_update=1), dict(from_parent=1), dict(from_parent=False), dict(parent_policy={}),
                           dict(from_parent=None), dict(warm=False), dict(coverage=False), dict(fresh=False)):
                self.assertEqual(self.post(json.dumps(params | change), path)[0], 400, change)
            old = dict(params, focused=True)
            del old["coverage"]
            self.assertEqual(self.post(json.dumps(old), path)[0], 400)
            request.assert_not_called()
            self.assertEqual(self.post(json.dumps(params), path)[0], 201)
            request.assert_called_once_with(**params, stop=False)

    def test_forecast_parent_requires_explicit_warm_launch(self):
        self.restart((Path("fake"),))
        path = "/api/ppo-training"
        params = dict(MIXED, update=100, run_id=5, forecast=True, warm=True, from_parent=True)
        with patch.object(PPOTraining, "request", return_value=9) as request:
            for change in (dict(from_update=1), dict(coverage=True), dict(forecast=False),
                           dict(fresh=False), dict(warm=False), dict(forecast=1)):
                self.assertEqual(self.post(json.dumps(params | change), path)[0], 400, change)
            request.assert_not_called()
            self.assertEqual(self.post(json.dumps(params), path)[0], 201)
            request.assert_called_once_with(**params, stop=False)

    def test_boss_replay_requires_direct_warm_launch(self):
        self.restart((Path("fake"),))
        path = "/api/ppo-training"
        params = dict(MIXED, update=2500, run_id=5, boss_replay=True)
        with patch.object(PPOTraining, "request", return_value=9) as request:
            for change in ({}, dict(warm=True, from_parent=True), dict(warm=True, forecast=True),
                           dict(warm=True, boss_replay=1), dict(warm=True, fresh=False)):
                self.assertEqual(self.post(json.dumps(params | change), path)[0], 400, change)
            request.assert_not_called()
            for change in (dict(warm=True), dict(warm=True, from_update=100)):
                self.assertEqual(self.post(json.dumps(params | change), path)[0], 201)
                request.assert_called_once_with(**params, **change, stop=False)
                request.reset_mock()

    def test_balanced_requires_one_direct_mixed_warm_start(self):
        self.restart((Path("fake"),))
        path = "/api/ppo-training"
        params = dict(MIXED, update=2500, run_id=5, balanced_replay=True, warm=True, from_update=2400)
        with patch.object(PPOTraining, "request", return_value=9) as request:
            for change in (dict(warm=False), dict(boss_replay=True), dict(from_parent=True),
                           dict(balanced_replay=1), dict(mixed=False), dict(fresh=False)):
                self.assertEqual(self.post(json.dumps(params | change), path)[0], 400, change)
            for missing in ("warm", "mixed"):
                self.assertEqual(self.post(json.dumps({k: v for k, v in params.items() if k != missing}), path)[0], 400)
            request.assert_not_called()
            self.assertEqual(self.post(json.dumps(params), path)[0], 201)
            request.assert_called_once_with(**params, stop=False)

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

    def test_v10_transfer_reload_and_objective_lock(self):
        job = self.load()
        old = self.run_job(job, **MIXED)
        actor = job.state.actor
        expected = ppo.upgrade_v10(ppo.initialize(actor))
        before = job.store.path.read_bytes()
        for flags in (dict(v10=True, slow=True), dict(v10=True, v9=False), dict(slow=False), dict(v10=1)):
            with self.assertRaises(ValueError):
                job.request(1, old, **MIXED, warm=True, **flags)
        self.assertEqual(job.store.path.read_bytes(), before)

        def rollouts(*args, pairs_per_area, pair_version, **kw):
            self.assertEqual((pairs_per_area, pair_version), (counterfactual.V10_PER_AREA, counterfactual.V10))
            return attention_rollouts(*args, **kw)

        self.collect.side_effect = rollouts
        with patch.object(ppo, "update", wraps=ppo.update) as learn:
            new = self.run_job(job, **MIXED, warm=True, v10=True)
            self.assertEqual(ppo.pack(learn.call_args.args[0]), ppo.pack(expected))
        self.assertEqual(job.source["actor_sha256"], sha256(act_policy.pack(actor)).hexdigest())
        job = self.load()
        self.assertTrue(job.view()["v10"])
        self.assertEqual(job.view()["learning_rate"], 0.00003)
        self.assertEqual(job.history[0]["pairs"]["verified"], 0)
        for options in (dict(v10=True), dict(slow=True), dict(MIXED, warm=True, slow=True)):
            with self.assertRaises(ValueError):
                job.request(1, new, **(dict(updates=1) | options))
        self.run_job(job, updates=1)
        restored = self.load()
        self.assertEqual(ppo.pack(restored.state), ppo.pack(job.state))
        self.assertTrue(restored.v10)
        self.run_job(restored, **MIXED, warm=True, v10=True)
        self.assertTrue(self.load().v10)

    def test_weighted_replay_warm_start_resume_and_return_to_targeted(self):
        def rollouts(*args, pairs_per_area, pair_version, **kw):
            self.assertEqual((pairs_per_area, pair_version), (counterfactual.V10_PER_AREA, counterfactual.V10))
            return attention_rollouts(*args, **kw)

        self.collect.side_effect = rollouts
        job = self.load()
        old = self.run_job(job, **MIXED, v10=True)
        expected = ppo.pack(ppo.initialize(job.state.actor))
        before = job.store.path.read_bytes()
        for flags in (dict(weighted=False), dict(weighted=1), dict(weighted=True, slow=True),
                      dict(weighted=True, v10=True), dict(weighted=True, from_update=2)):
            with self.subTest(flags=flags), self.assertRaises(ValueError):
                job.request(1, old, **MIXED, warm=True, **flags)
        self.assertEqual(job.store.path.read_bytes(), before)
        with patch.object(ppo, "update", wraps=ppo.update) as learn:
            new = self.run_job(job, **MIXED, warm=True, weighted=True)
            self.assertTrue(learn.call_args.kwargs["weighted"])
            self.assertEqual(ppo.pack(learn.call_args.args[0]), expected)
        self.assertNotEqual(old, new)
        restored = self.load()
        self.assertTrue(restored.view()["v10"])
        self.assertTrue(restored.view()["weighted"])
        counts = restored.history[0]["pairs"]
        self.assertEqual([counts[key] for key in ("better", "worse", "tied")], [0, 0, 0])
        for forced in (dict(weighted=True), dict(v10=True)):
            with self.assertRaises(ValueError):
                restored.request(1, new, updates=1, **forced)
        self.assertEqual(self.run_job(restored, updates=1), new)
        self.assertTrue(self.load().weighted)
        self.assertEqual(ppo.pack(self.load().state), ppo.pack(restored.state))
        self.run_job(restored, **MIXED, warm=True, v10=True)
        self.assertFalse(self.load().weighted)
        self.assertNotIn("better", restored.history[0]["pairs"])

    def test_focused_replay_warm_start_persists_after_resume(self):
        def rollouts(*args, pairs_per_area, pair_version, **kw):
            self.assertEqual((pairs_per_area, pair_version), (counterfactual.V10_PER_AREA, counterfactual.V10))
            return attention_rollouts(*args, **kw)

        self.collect.side_effect = rollouts
        job = self.load()
        old = self.run_job(job, **MIXED, v10=True)
        expected = ppo.pack(ppo.initialize(job.state.actor))
        before = job.store.path.read_bytes()
        for flags in (dict(focused=False), dict(focused=1), dict(focused=True, weighted=True),
                      dict(focused=True, v10=True), dict(focused=True, slow=True)):
            with self.subTest(flags=flags), self.assertRaises(ValueError):
                job.request(1, old, **MIXED, warm=True, **flags)
        self.assertEqual(job.store.path.read_bytes(), before)
        with patch.object(ppo, "update", wraps=ppo.update) as learn:
            new = self.run_job(job, **MIXED, warm=True, focused=True)
            self.assertTrue(learn.call_args.kwargs["focused"])
            self.assertEqual(ppo.pack(learn.call_args.args[0]), expected)
        self.assertNotEqual(new, old)
        restored = self.load()
        self.assertTrue(restored.view()["v10"])
        self.assertTrue(restored.view()["focused"])
        self.assertFalse(restored.view()["weighted"])
        self.assertEqual(restored.history[0]["pairs"]["better"], 0)
        with self.assertRaises(ValueError):
            restored.request(1, new, updates=1, focused=True)
        self.assertEqual(self.run_job(restored, updates=1), new)
        self.assertTrue(self.load().focused)
        self.assertEqual(ppo.pack(self.load().state), ppo.pack(restored.state))

    def test_coverage_from_retained_source_resumes_and_rechecks_the_active_run(self):
        self.enterContext(patch.object(store, "INTERVAL", 2))
        rows = [dict(generation=2, seed=s, outcome="invalid") for s in act_worker.HOLDOUTS]
        self.enterContext(patch.object(holdout, "compare", return_value=rows))

        def rollouts(*args, pairs_per_area, pair_version, **kw):
            return attention_rollouts(*args, **kw)

        self.collect.side_effect = rollouts
        job = self.load()
        first = self.run_job(job, **dict(MIXED, updates=2, focused=True))
        expected = act_policy.pack(job.state.actor)
        self.assertIsNone(job.view()["parent_policy"])
        with self.assertRaises(ValueError):
            job.request(2, first, **MIXED, coverage=True, warm=True, from_parent=True)
        second = self.run_job(job, **MIXED, warm=True, tactical=True)
        job = self.load()
        parent = dict(run_id=first, update=2, actor_sha256=sha256(expected).hexdigest())
        self.assertEqual(job.view()["parent_policy"], parent)
        options = dict(MIXED, coverage=True, warm=True, from_parent=True)
        for flags in (dict(from_parent=1), dict(from_update=2), dict(tactical=True), dict(warm=None)):
            with self.assertRaises(ValueError):
                job.request(1, second, **(options | flags))
        self.assertIsNone(job.request(2, second, **options))
        # The request is bound to the current learner, even though the actor is older.
        third = self.run_job(job, **options)
        self.assertEqual(act_policy.pack(self.collect.call_args.args[1]), expected)
        self.assertEqual(self.collect.call_args.kwargs["pair_version"], counterfactual.COVERAGE)
        self.assertEqual(self.collect.call_args.kwargs["pairs_per_area"], 6)
        self.assertEqual(job.source, dict(parent, via_run_id=second, via_update=1))
        restored = self.load()
        view = restored.view()
        self.assertTrue(view["coverage"] and view["v10"] and not view["tactical"])
        self.assertEqual(view["coverage_targets_per_update"], 12)
        self.assertIn("strict_defend_win", view["history"][0]["behavior"])
        self.assertEqual(view["history"][0]["behavior"]["strict_defend_win"], 0)
        self.assertEqual(view["history"][0]["pairs"], counterfactual.counts([], coverage=True))
        with self.assertRaisesRegex(ValueError, "Stale"):
            restored.store.load_parent(job.source)
        self.assertEqual(self.run_job(restored, updates=1), third)
        self.assertEqual(ppo.pack(self.load().state), ppo.pack(restored.state))

    def test_forecast_from_previous_focused_actor_reloads_and_retains_objective(self):
        self.enterContext(patch.object(store, "INTERVAL", 2))
        rows = [dict(generation=2, seed=s, outcome="invalid") for s in act_worker.HOLDOUTS]
        self.enterContext(patch.object(holdout, "compare", return_value=rows))

        def rollouts(*args, pairs_per_area, pair_version, **kw):
            return attention_rollouts(*args, **kw)

        self.collect.side_effect = rollouts
        job = self.load()
        first = self.run_job(job, **dict(MIXED, updates=2, focused=True))
        actor = act_policy.pack(job.state.actor)
        second = self.run_job(job, **MIXED, warm=True, tactical=True)
        job = self.load()
        third = self.run_job(job, **MIXED, warm=True, forecast=True, from_parent=True)
        self.assertEqual(act_policy.pack(self.collect.call_args.args[1]), actor)
        self.assertEqual((job.source["run_id"], job.source["via_run_id"]), (first, second))
        restored = self.load()
        view = restored.view()
        self.assertTrue(view["forecast"] and view["v10"] and not view["coverage"])
        self.assertEqual(view["forecast_targets_per_update"], 12)
        self.assertTrue(view["history"][0]["forecast"])
        self.assertEqual(view["history"][0]["pairs"], counterfactual.counts([], coverage=True))
        with self.assertRaises(ValueError):
            restored.request(1, third, updates=1, coverage=True)
        self.assertEqual(self.run_job(restored, updates=1), third)
        self.assertEqual(self.collect.call_args.kwargs["pair_version"], counterfactual.COVERAGE)
        self.assertEqual(self.collect.call_args.kwargs["pairs_per_area"], 6)
        self.assertTrue(self.load().forecast)
        self.assertTrue(ppo.pack(self.load().state) == ppo.pack(restored.state))

    def test_boss_replay_copies_current_v10_and_resumes_its_sampler(self):
        def rollouts(*args, pairs_per_area, pair_version, **kw):
            return attention_rollouts(*args, **kw)

        self.collect.side_effect = rollouts
        job = self.load()
        old = self.run_job(job, **MIXED, forecast=True)
        expected = ppo.pack(ppo.initialize(job.state.actor))
        before = job.store.path.read_bytes()
        for flags in ({}, dict(warm=True, from_parent=True), dict(warm=True, coverage=True),
                      dict(warm=True, forecast=True), dict(warm=True, v10=True)):
            with self.subTest(flags=flags), self.assertRaises(ValueError):
                job.request(1, old, **MIXED, boss_replay=True, **flags)
        self.assertEqual(job.store.path.read_bytes(), before)
        with patch.object(ppo, "update", wraps=ppo.update) as learn:
            new = self.run_job(job, **MIXED, warm=True, boss_replay=True)
            self.assertEqual(ppo.pack(learn.call_args.args[0]), expected)
            self.assertTrue(learn.call_args.kwargs["forecast"])
        self.assertNotEqual(old, new)
        restored = self.load()
        view = restored.view()
        self.assertEqual(view["source"]["run_id"], old)
        self.assertTrue(view["boss_replay"] and view["v10"] and not view["forecast"])
        self.assertEqual(view["boss_replay_targets_per_update"], 12)
        self.assertTrue(view["history"][0]["boss_replay"])
        self.assertEqual(view["history"][0]["pairs"], counterfactual.counts([], coverage=True))
        with self.assertRaises(ValueError):
            restored.request(1, new, updates=1, forecast=True)
        self.assertEqual(self.run_job(restored, updates=1), new)
        for call in self.collect.call_args_list[-2:]:
            self.assertEqual(call.kwargs["pair_version"], counterfactual.BOSS_REPLAY)
            self.assertEqual(call.kwargs["pairs_per_area"], 6)
        self.assertEqual(ppo.pack(self.load().state), ppo.pack(restored.state))

    def test_balanced_warm_start_from_retained_boss_and_resume(self):
        self.enterContext(patch.object(store, "INTERVAL", 2))
        rows = [dict(generation=2, seed=s, outcome="invalid") for s in act_worker.HOLDOUTS]
        self.enterContext(patch.object(holdout, "compare", return_value=rows))

        def rollouts(*args, pairs_per_area, pair_version, **kw):
            return attention_rollouts(*args, **kw)

        self.collect.side_effect = rollouts
        job = self.load()
        self.run_job(job, **MIXED, forecast=True)
        previous = self.run_job(job, **dict(MIXED, updates=3, warm=True, boss_replay=True))
        expected = job.store.load_actor(previous, 2)[2]
        before = job.store.path.read_bytes()
        for flags in ({}, dict(warm=True, from_parent=True), dict(warm=True, boss_replay=True),
                      dict(warm=True, forecast=True), dict(warm=True, from_update=1)):
            with self.subTest(flags=flags), self.assertRaises(ValueError):
                job.request(3, previous, **MIXED, balanced_replay=True, **flags)
        self.assertEqual(job.store.path.read_bytes(), before)
        with patch.object(ppo, "update", wraps=ppo.update) as learn:
            new = self.run_job(job, **MIXED, warm=True, from_update=2, balanced_replay=True)
            self.assertEqual(ppo.pack(learn.call_args.args[0]), ppo.pack(ppo.initialize(expected)))
            self.assertTrue(learn.call_args.kwargs["forecast"])
        restored = self.load()
        view = restored.view()
        self.assertEqual(view["source"], dict(run_id=previous, update=2, parent_update=3,
                         actor_sha256=sha256(act_policy.pack(expected)).hexdigest()))
        self.assertTrue(view["balanced_replay"] and view["v10"] and view["history"][0]["balanced_replay"])
        self.assertFalse(view["boss_replay"] or view["forecast"])
        self.assertEqual(view["balanced_replay_targets_per_update"], 12)
        self.assertEqual(view["history"][0]["pairs"], counterfactual.counts([], coverage=True))
        with self.assertRaises(ValueError):
            restored.request(1, new, updates=1, boss_replay=True)
        self.assertEqual(self.run_job(restored, updates=1), new)
        for call in self.collect.call_args_list[-2:]:
            self.assertEqual(call.kwargs["pair_version"], counterfactual.BALANCED_REPLAY)
            self.assertEqual(call.kwargs["pairs_per_area"], 6)
        self.assertEqual(ppo.pack(self.load().state), ppo.pack(restored.state))
        from tests.check_replay_progress import selected
        for update in (1, 2):
            with self.assertRaises(ValueError):
                selected(job.store, previous, update)
        with self.assertRaisesRegex(ValueError, "Missing retained assessment"):
            selected(job.store, new, 1)
        self.assertEqual(self.run_job(restored, updates=1), new)
        for update in (2, 3):
            source, actors = selected(job.store, new, update)
            self.assertEqual((source["run_id"], source["update"]), (previous, 2))
            self.assertEqual(act_policy.pack(actors["source"]), act_policy.pack(expected))
            self.assertEqual(act_policy.pack(actors["candidate"]), act_policy.pack(job.store.load_actor(new, update)[2]))

    def test_tactical_warm_start_from_focused_and_resume(self):
        def rollouts(*args, pairs_per_area, pair_version, **kw):
            return attention_rollouts(*args, **kw)

        self.collect.side_effect = rollouts
        job = self.load()
        old = self.run_job(job, **MIXED, focused=True)
        for flags in (dict(tactical=1), dict(tactical=True, focused=True), dict(tactical=True, v10=True)):
            with self.assertRaises(ValueError):
                job.request(1, old, **MIXED, warm=True, **flags)
        new = self.run_job(job, **MIXED, warm=True, tactical=True)
        self.assertNotEqual(new, old)
        self.assertEqual(job.source["run_id"], old)
        restored = self.load()
        self.assertEqual(self.run_job(restored, updates=1), new)
        self.assertEqual(self.collect.call_args.kwargs["pair_version"], counterfactual.TACTICAL)
        self.assertEqual(self.collect.call_args.kwargs["pairs_per_area"], 6)
        view = self.load().view()
        self.assertTrue(view["tactical"] and view["v10"] and not view["focused"])
        self.assertEqual(view["tactical_targets_per_update"], 12)
        self.assertEqual(view["replay_targets_per_update"], 8)
        self.assertEqual(view["history"][-1]["pairs"], counterfactual.counts([], tactical=True))

    def test_incomplete_rotating_check_retries_same_checkpoint_before_next_update(self):
        self.enterContext(patch.object(store, "INTERVAL", 2))
        self.enterContext(patch.object(store, "CAMPAIGN_INTERVAL", 2))
        intro = [dict(generation=2, seed=s, outcome="invalid") for s in act_worker.HOLDOUTS]
        campaign = [campaign_case(seed, store.CAMPAIGN_DRAW, 0) for seed in act_worker.COMBAT_HOLDOUTS]
        self.enterContext(patch.object(holdout, "compare", return_value=intro))
        self.enterContext(patch.object(act_worker, "run_ppo_holdout", return_value=campaign))
        seeds = store.rotating_panel(2)
        rotating = {area: [campaign_case(s, act_worker.PPO_GROUP_DRAW, 0) for s in seeds]
                    for area in act_worker.MIXED_AREAS}
        attempts = []

        def assess(lanes, model, panel, report, cancelled):
            self.assertIs(lanes, self.lanes)
            self.assertEqual(panel, seeds)
            attempts.append(act_policy.pack(model))
            report(1, 100, None)
            return {} if len(attempts) == 1 else rotating

        def rollouts(*args, pairs_per_area, pair_version, **kw):
            return attention_rollouts(*args, **kw)

        self.collect.side_effect = rollouts
        self.enterContext(patch.object(act_worker, "run_generalization", side_effect=assess))
        job = self.load()
        with self.assertLogs("src.ppo_training", level="ERROR"):
            run = job.request(0, 0, **dict(MIXED, updates=2, focused=True))
            job.runs.worker.join(15)
        self.assertEqual((job.status, job.update), ("failed", 2))
        self.assertIn("evaluation failed", job.error)
        saved = self.load()
        self.assertTrue(saved._due())
        self.assertEqual(saved.view()["generalization"], [])
        self.assertEqual(self.run_job(saved, updates=1), run)
        self.assertEqual(len(attempts), 2)
        self.assertEqual(attempts[0], attempts[1])
        self.assertEqual(self.collect.call_count, 3)
        restored = self.load().view()
        self.assertEqual(restored["generalization"], saved.view()["generalization"])
        self.assertEqual(restored["generalization"][0]["valid"], 100)
        self.assertEqual(restored["generalization"][0]["update"], 2)
        self.assertEqual(len(restored["campaign_assessments"]), 1)

    def test_slow_control_restores_lower_rate_without_replay(self):
        job = self.load()
        self.run_job(job, **MIXED, slow=True)
        job = self.load()
        self.assertTrue(job.view()["slow"])
        self.assertFalse(job.view()["v10"])
        self.assertEqual(job.view()["learning_rate"], 0.00003)
        with patch.object(ppo, "update", wraps=ppo.update) as learn:
            self.run_job(job, updates=1)
            self.assertTrue(learn.call_args.kwargs["slow"])
        pilot, _ = ppo.update(*learn.call_args.args, extended=True, experiment="rate")
        self.assertEqual(ppo.pack(job.state), ppo.pack(pilot))
        self.assertNotIn("pairs_per_area", self.collect.call_args.kwargs)
        self.assertNotIn("pairs", self.load().history[-1])

    def test_v10_retained_source_rollback_and_retry(self):
        self.enterContext(patch.object(store, "INTERVAL", 2))
        rows = [dict(generation=2, seed=s, outcome="invalid") for s in act_worker.HOLDOUTS]
        self.enterContext(patch.object(holdout, "compare", return_value=rows))
        job = self.load()
        old = self.run_job(job, **dict(MIXED, updates=3), slow=True)
        expected = ppo.upgrade_v10(ppo.initialize(job.store.load_actor(old, 2)[2]))
        before = job.store.path.read_bytes()
        options = dict(MIXED, warm=True, from_update=2, v10=True)

        def cancel(*args, **kwargs):
            self.assertEqual(job.request(0, job.run_id, stop=True), job.run_id)
            job._check_stop()
            self.fail("Expected collection to stop")

        self.collect.side_effect = cancel
        self.assertIsNotNone(job.request(3, old, **options))
        job.runs.worker.join(15)
        self.assertEqual((job.run_id, job.update, job.status, job.v10, job.slow), (old, 3, "cancelled", False, True))
        self.assertEqual(job.store.path.read_bytes(), before)

        def rollouts(*args, pairs_per_area, pair_version, **kw):
            return attention_rollouts(*args, **kw)

        self.collect.side_effect = rollouts
        with patch.object(ppo, "update", wraps=ppo.update) as learn:
            self.run_job(job, **options)
            self.assertEqual(ppo.pack(learn.call_args.args[0]), ppo.pack(expected))
        restored = self.load()
        self.assertTrue(restored.v10)
        self.assertFalse(restored.slow)
        self.assertEqual(restored.source["update"], 2)
        self.assertEqual(restored.source["parent_update"], 3)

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
