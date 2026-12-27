"""Offline PPO job, restart and simulator API contracts."""

from contextlib import closing, nullcontext
from hashlib import sha256
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from threading import Event
from unittest import TestCase
from unittest.mock import patch

from live.reward_probe import _combat
from src import act_worker, holdout, ppo_checkpoint as store
from src.dashboard import Runs
from src.ppo_training import PPOTraining
from src.training import act_policy, ppo, rollout
from tests import check_ppo, test_dashboard
from tests.check_linked_build import (PRE_CRUSHER_CAMPAIGN, PRE_FAST_CAMPAIGN, PRE_LANTERN_CAMPAIGN,
                                      PRE_PPO_MAPS_CAMPAIGN, PRE_TEST_SUBJECT_CAMPAIGN)
from tests.test_act_speed import campaign_case


class DashboardTests(TestCase):
    setUp = test_dashboard.DashboardTests.setUp
    start_server = test_dashboard.DashboardTests.start_server
    restart = test_dashboard.DashboardTests.restart
    request = test_dashboard.DashboardTests.request
    post = test_dashboard.DashboardTests.post
    wait_for_worker = test_dashboard.DashboardTests.wait_for_worker

    def test_stats_only_read_completed_batches_and_validate_windows(self):
        path = "/api/ppo-stats/"
        self.assertEqual(self.request(path + "25")[0], 404)
        self.restart((Path("fake"),))
        for suffix in ("1", "2500", "-25", "25?seed=test", "all/extra"):
            self.assertEqual(self.request(path + suffix)[0], 404)
        job = self.server.benchmarks.ppo
        self.assertEqual(self.request(path + "25")[0], 404)
        case = campaign_case("TEST", 1, 0, track=True)
        case["deck"] = [dict(model_id="CARD", upgrades=1)]
        data = store.summary(1, 0, [case], dict.fromkeys(store.METRICS, 1))
        job.run_id = 91
        job.history = [dict(data, update=i, action=i >= 3) for i in range(1, 33)]
        for window, games in (("all", 30), ("100", 30), ("25", 25)):
            status, report = self.request(path + window)
            self.assertEqual(status, 200)
            self.assertEqual((report["run_id"], report["update"], report["first"], report["games"]),
                             (91, 32, 33 - games, games))
            self.assertEqual(report["cards"][0]["upgraded"], games)
            self.assertNotIn("seed", report)
        self.assertEqual(self.request(path + "evaluation")[0], 404)
        self.assertEqual(self.request(path + "all", Host="example.com")[0], 403)
        job.blocked = True
        self.assertEqual(self.request(path + "all")[0], 404)

    def test_context_flag_is_explicit_and_does_not_change_plain_attention_requests(self):
        self.restart((Path("fake"),))
        params = dict(update=0, run_id=0, fresh=True, updates=1)
        with patch.object(PPOTraining, "request", return_value=17) as request:
            for settings in (dict(attention=True), dict(context=True), dict(fresh=False, context=True),
                             dict(combat=True), dict(fresh=False, combat=True),
                             dict(action=True), dict(fresh=False, action=True)):
                args = params | settings
                self.assertEqual(self.post(json.dumps(args), "/api/ppo-training")[0], 201)
                request.assert_called_once_with(**args, stop=False)
                request.reset_mock()

    def test_only_simulator_has_ppo_and_uses_the_shared_job_slot(self):
        path = "/api/ppo-training"
        params = dict(update=0, run_id=0, fresh=True, updates=1)
        # Rejected before body parsing. Avoid an unread POST body resetting the Windows socket.
        self.assertEqual(self.post(b"", path)[0], 404)
        self.restart((Path("fake"),))
        initial = self.request("/api/benchmarks")[1]
        for change in (dict(extended=1, relic_bonus=False), dict(extended=True),
                       dict(extended=False, relic_bonus=True), dict(relic_bonus=None, extended=None),
                       dict(attention=1), dict(attention=None), dict(fresh=False, attention=True),
                       dict(context=1), dict(context=False), dict(context=True, attention=False),
                       dict(action=1), dict(action=False), dict(action=True, combat=True),
                       dict(action=True, context=True), dict(action=True, fresh=False),
                       dict(combat=True, context=True), dict(combat=False), dict(combat=1),
                       dict(combat=True, fresh=False), dict(context=True, fresh=False)):
            self.assertEqual(self.post(json.dumps(params | change), path)[0], 400)
        self.assertEqual(initial["ppo"]["status"], "ready")
        self.assertEqual(initial["ppo"]["games_per_update"], 40)
        for bad in (dict(fresh=1), dict(updates=True), dict(updates=0), dict(updates=2501),
                    dict(update=True), dict(run_id=-1), dict(path="anything"), dict(draw=1)):
            self.assertEqual(self.post(json.dumps(params | bad), path)[0], 400)
        self.assertEqual(self.post(json.dumps(params | {"fresh": False}), path)[0], 409)
        self.assertEqual(self.post(b"", path, Origin="https://untrusted.example")[0], 403)
        ready, release = Event(), Event()

        def block(*args, **kwargs):
            ready.set()
            release.wait(5)
            raise InterruptedError

        with patch.object(act_worker, "prepared", side_effect=block):
            try:
                status, reply = self.post(json.dumps(params | dict(extended=True, relic_bonus=True, context=True)), path)
                self.assertEqual(status, 201)
                self.assertTrue(ready.wait(4))
                self.assertTrue(self.request("/api/benchmarks")[1]["busy"])
                self.assertTrue(self.request("/api/benchmarks")[1]["ppo"]["relic_bonus"])
                self.assertTrue(self.request("/api/benchmarks")[1]["ppo"]["attention"])
                self.assertTrue(self.request("/api/benchmarks")[1]["ppo"]["context"])
                self.assertEqual(self.post(json.dumps(params), path)[0], 409)
                self.assertEqual(self.post("{}", "/api/benchmarks")[0], 409)
                campaign = dict(generation=0, run_id=0, fresh=True, generations=1)
                self.assertEqual(self.post(json.dumps(campaign), "/api/act-training")[0], 409)
                cancel = path + "/cancel"
                self.assertEqual(self.post(json.dumps(params), cancel)[0], 400)
                self.assertEqual(self.post(json.dumps(dict(update=0, run_id=reply["id"], action=True)), cancel)[0], 400)
                self.assertEqual(self.post(json.dumps(dict(update=0, run_id=0)), cancel)[0], 409)
                self.assertEqual(self.post(json.dumps(dict(update=0, run_id=reply["id"])), cancel)[0], 201)
            finally:
                release.set()
                self.wait_for_worker()
        after = self.request("/api/benchmarks")[1]
        self.assertEqual(after["ppo"], dict(initial["ppo"], status="cancelled"))
        self.assertEqual(after["act"], initial["act"])
        self.assertFalse((self.directory / "ppo-training.sqlite3").exists())


def rollouts(lanes, actor, schedule, report, cancelled, *, reserves=(), critic=None):
    rows = []
    for i, (seed, draw) in enumerate(schedule):
        case = campaign_case(seed, draw, 0, track=True)
        frame = _combat(1)
        action = frame["legal_actions"][i % 2]["action_id"]
        rows.append((case, [(frame, action, case["fitness"])]))
        report(i + 1, len(schedule), case)
    return rows


def attention_rollouts(lanes, actor, schedule, report, cancelled, *, reserves, critic):
    digest = sha256(act_policy.pack(actor)).hexdigest()
    rows = rollouts(lanes, actor, schedule, report, cancelled)
    results = []
    for case, path in rows:
        combat = isinstance(actor, act_policy.CombatPolicy)
        record = rollout.Recorder(outcomes=True, long_term=isinstance(actor, act_policy.ContextPolicy),
                                  combat=combat, action=isinstance(actor, act_policy.ActionPolicy))
        for frame, key, _ in path:
            frame["observation"]["visible"]["floor"] = 2
            frame["observation"]["run"]["act_floor"] = 2
            record.record(frame, key, 0, step=0)
        terminal = dict(enemy_outcomes=[], transition=dict(action_id=key, kind="play_card"),
                        observation=dict(decision=dict(kind="terminal"),
                                         visible=dict(current_hp=0, max_hp=case["max_hp"]),
                                         combat=frame["observation"]["combat"]))
        record.fight_result(False, act=0, depth=1, hp=0, maximum=case["max_hp"], frames=[frame, terminal])
        results.append((case, ppo.prepare(case, digest, record.pack(case, digest), actor, critic)))
    return results


class TrainingTests(TestCase):
    def setUp(self):
        self.directory = Path(self.enterContext(TemporaryDirectory()))
        self.job = self.load()
        self.job.run_id = 17
        self.collect = self.enterContext(patch.object(act_worker, "run_rollouts", side_effect=rollouts))

    def load(self):
        return PPOTraining(Runs(self.directory), (None,))

    def test_v5_only_on_new_run_preserves_model_on_resume_and_rejects_replacement(self):
        self.collect.side_effect = attention_rollouts
        with patch.object(act_worker, "prepared", return_value=nullcontext(1)):
            run = self.job.request(0, 17, fresh=True, updates=1, extended=True, relic_bonus=False, attention=True)
            self.job.runs.worker.join(10)
            self.assertEqual(self.job.status, "completed")
            restored = self.load()
            self.assertTrue(restored.view()["attention"])
            self.assertGreater(restored.history[0]["outcome_loss"], 0)
            self.assertEqual(ppo.pack(restored.state), ppo.pack(self.job.state))
            with self.assertRaisesRegex(ValueError, "model"):
                restored.request(1, run, updates=1, attention=False)
            self.assertEqual(restored.request(1, run, updates=1), run)
            restored.runs.worker.join(10)
            self.assertEqual(restored.status, "completed")
        self.assertGreater(restored.state.step, self.job.state.step)
        self.assertEqual(ppo.pack(self.load().state), ppo.pack(restored.state))
        actor = restored.store.load_actor(run, 2)[2]
        self.assertEqual(act_policy.version(actor), 5)
        self.assertEqual(act_policy.pack(actor), act_policy.pack(restored.state.actor))
        self.collect.side_effect = rollouts
        restored.state = ppo.initialize(act_policy.policy(1, embeddings=True, shared_menu=True))
        before = restored.store.path.read_bytes()
        with self.assertRaisesRegex(ValueError, "change PPO model"):
            restored._batch(None)
        self.assertEqual(restored.store.path.read_bytes(), before)

    def test_v6_upgrade_is_atomic_and_retains_assessed_v5_actors(self):
        self.enterContext(patch.object(store, "INTERVAL", 3))
        self.enterContext(patch.object(act_worker, "prepared", return_value=nullcontext(1)))
        self.collect.side_effect = attention_rollouts
        job = self.job
        job.attention = job.extended = True
        for _ in range(3):
            job._batch(None)
        before = ppo.pack(job.state)
        rows = [dict(generation=3, seed=s, outcome="invalid") for s in act_worker.HOLDOUTS]
        with patch.object(holdout, "compare", return_value=rows):
            job._assess(None)
        original = job.store.path.read_bytes()
        with patch.object(job.store, "save", side_effect=OSError("failed save")), self.assertLogs("src.ppo_training"):
            self.assertEqual(job.request(3, 17, updates=1, context=True), 17)
            job.runs.worker.join(10)
        self.assertEqual(job.status, "failed")
        self.assertFalse(job.context)
        self.assertEqual(job.store.path.read_bytes(), original)
        self.assertEqual(ppo.pack(job.state), before)
        self.assertEqual(job.request(3, 17, updates=1, context=True), 17)
        job.runs.worker.join(10)
        self.assertEqual(job.status, "completed")
        resumed = self.load()
        self.assertTrue(resumed.view()["context"])
        self.assertNotIn("_practice", resumed.view()["history"][0])
        self.assertEqual(ppo.pack(resumed.state), ppo.pack(job.state))
        old = resumed.store.load_actor(17, 3)[2]
        self.assertEqual(act_policy.pack(old), act_policy.pack(ppo.unpack(before).actor))
        self.assertEqual(act_policy.version(resumed.store.load_actor(17, 4)[2]), 6)
        with self.assertRaisesRegex(ValueError, "V5"):
            resumed.request(4, 17, updates=1, context=True)
        self.assertEqual(resumed.request(4, 17, updates=1), 17)
        resumed.runs.worker.join(10)
        self.assertEqual(resumed.status, "completed")
        self.assertGreater(resumed.state.step, job.state.step)
        self.assertEqual(ppo.pack(self.load().state), ppo.pack(resumed.state))
        resumed.state, resumed.context = ppo.unpack(before), False
        original = resumed.store.path.read_bytes()
        with self.assertRaisesRegex(ValueError, "change PPO model"):
            resumed._batch(None)
        self.assertEqual(resumed.store.path.read_bytes(), original)

    def test_v7_upgrade_retries_and_retains_earlier_models_and_panels(self):
        self.enterContext(patch.object(store, "INTERVAL", 1))
        self.enterContext(patch.object(store, "CAMPAIGN_INTERVAL", 1))
        self.enterContext(patch.object(act_worker, "prepared", return_value=nullcontext(1)))
        self.collect.side_effect = attention_rollouts
        job = self.job
        job.attention = job.extended = True

        def assess(lanes, models, draw, **options):
            return [dict(generation=job.update, seed=s, outcome="invalid") for s in act_worker.HOLDOUTS]

        def campaigns(lanes, actor, *args):
            panel = act_worker.COMBAT_HOLDOUTS if isinstance(actor, act_policy.CombatPolicy) else act_worker.PPO_HOLDOUTS
            return [dict(seed=s, outcome="invalid") for s in panel]

        self.enterContext(patch.object(holdout, "compare", side_effect=assess))
        self.enterContext(patch.object(act_worker, "run_ppo_holdout", side_effect=campaigns))
        job._batch(None)
        job._assess(None, None)
        with self.assertRaisesRegex(ValueError, "V6"):
            job.request(1, 17, updates=1, combat=True)
        self.assertEqual(job.request(1, 17, updates=1, context=True), 17)
        job.runs.worker.join(10)
        self.assertEqual(job.status, "completed")
        before = job.store.path.read_bytes()
        with patch.object(job.store, "save", side_effect=OSError("save")), self.assertLogs("src.ppo_training"):
            job.request(2, 17, updates=1, combat=True)
            job.runs.worker.join(10)
        self.assertEqual(job.status, "failed")
        self.assertFalse(job.combat)
        self.assertEqual(job.store.path.read_bytes(), before)
        for n, options in ((2, {"combat": True}), (3, {})):
            self.assertEqual(job.request(n, 17, updates=1, **options), 17)
            job.runs.worker.join(10)
            self.assertEqual(job.status, "completed")
        restored = self.load()
        self.assertTrue(restored.view()["combat"])
        self.assertEqual([x["invalid"] for x in restored.view()["campaign_assessments"]], [50, 50, 100, 100])
        self.assertEqual(ppo.pack(restored.state), ppo.pack(job.state))
        self.assertEqual(restored.history, job.history)
        self.assertIn("behavior", restored.history[-1])
        self.assertNotIn("behavior", restored.history[1])
        self.assertEqual([act_policy.version(restored.store.load_actor(17, i)[2]) for i in range(1, 5)], [5, 6, 7, 7])
        with self.assertRaisesRegex(ValueError, "V6"):
            restored.request(4, 17, updates=1, combat=True)

    def test_v8_upgrade_and_measured_probes_survive_retry_and_reload(self):
        from src import behavior_probe
        self.enterContext(patch.object(store, "INTERVAL", 1))
        self.enterContext(patch.object(store, "CAMPAIGN_INTERVAL", 2))
        self.enterContext(patch.object(act_worker, "prepared", return_value=nullcontext(1)))
        self.collect.side_effect = attention_rollouts
        job = self.job
        job.attention = job.context = job.combat = job.extended = True

        def assess(lanes, models, draw, **options):
            return [dict(generation=models[0][0]["generation"], seed=s, outcome="invalid")
                    for s in act_worker.HOLDOUTS]

        self.enterContext(patch.object(holdout, "compare", side_effect=assess))
        self.enterContext(patch.object(act_worker, "run_ppo_holdout",
                                       return_value=[dict(seed=s, outcome="invalid")
                                                     for s in act_worker.COMBAT_HOLDOUTS]))
        self._historical_batch(store.PRE_ACTION_CAMPAIGN)
        job = self.load()
        before = ppo.pack(job.state)
        reference = behavior_probe.measure(job.state.actor)
        with patch.object(job.store, "save", side_effect=OSError("failed")), self.assertLogs("src.ppo_training"):
            job.request(1, 17, updates=1, action=True)
            job.runs.worker.join(15)
        self.assertFalse(job.action)
        self.assertEqual(ppo.pack(self.load().state), before)
        self.assertNotIn("probe", job.assessments[0])
        def cancel_assessment(*args, cancelled):
            cancelled.set()
            raise InterruptedError

        with patch.object(holdout, "compare", side_effect=cancel_assessment):
            job.request(1, 17, updates=1, action=True)
            job.runs.worker.join(15)
        self.assertEqual(job.status, "cancelled")
        job = self.load()
        self.assertTrue(job.action and job.combat and job.context and job.attention)
        self.assertEqual(job.view()["baseline_probe"], dict(update=1, probe=reference))
        self.assertTrue(job._due())
        with self.assertRaisesRegex(ValueError, "V7"):
            job.request(2, 17, updates=1, action=True)
        job.request(2, 17, updates=1)
        job.runs.worker.join(15)
        self.assertEqual(job.status, "completed")
        restored = self.load()
        # Timing belongs to the current dashboard session, never to the learner.
        self.assertIsNone(restored.view()["performance"])
        performance = job.view()["performance"]
        self.assertEqual(performance["updates"], 1)
        self.assertGreater(performance["evaluation_s"], 0)
        self.assertGreater(performance["detail"]["backward"], 0)
        self.assertEqual(dict(restored.view(), performance=performance), job.view())
        events = [json.loads(line) for line in (self.directory / "ppo-performance.jsonl").read_text().splitlines()]
        self.assertEqual(events[-1]["summary"], performance)
        self.assertEqual(events[-2]["metrics"].keys(), {"act1", "probe", "save"})
        self.assertTrue(any("campaign" in event.get("metrics", {}) for event in events))
        self.assertTrue(any(event["event"] == "update" and not event["complete"] for event in events))
        self.assertEqual(ppo.pack(restored.state), ppo.pack(job.state))
        self.assertEqual(len(restored.assessments), 3)
        self.assertEqual(restored.assessments[1]["campaign"]["invalid"], 100)
        self.assertEqual(restored.assessments[-1]["probe"], behavior_probe.measure(restored.state.actor))
        self.assertEqual([act_policy.version(restored.store.load_actor(17, i)[2]) for i in (1, 2, 3)], [7, 8, 8])

    def test_v8_from_scratch_without_an_upgrade_baseline(self):
        self.collect.side_effect = attention_rollouts
        with patch.object(act_worker, "prepared", return_value=nullcontext(1)):
            self.job.request(0, 17, fresh=True, updates=1, action=True)
            self.job.runs.worker.join(15)
        self.assertEqual(self.job.status, "completed")
        resumed = self.load()
        self.assertTrue(resumed.action)
        self.assertTrue(resumed.view()["turn"])
        self.assertTrue(resumed.state.turn.any())
        self.assertFalse(resumed.extended)
        self.assertIsNone(resumed.view().get("baseline_probe"))
        self.assertEqual(ppo.pack(resumed.state), ppo.pack(self.job.state))

    def test_cuda_is_local_opt_in_and_failure_does_not_commit_or_retry_on_cpu(self):
        self.collect.side_effect = attention_rollouts
        job = self.job
        job.attention = job.context = job.combat = job.action = job.extended = True
        self.assertEqual(job.view()["v8_backend"], "numpy")
        job._batch(None)
        original = ppo.pack(job.state)
        resumed = PPOTraining(job.runs, job.runtime, cuda=True)
        self.assertEqual(resumed.view()["v8_backend"], "cuda")
        with patch.object(ppo, "update", side_effect=RuntimeError("CUDA unavailable")) as learn:
            with self.assertRaisesRegex(RuntimeError, "CUDA unavailable"):
                resumed._batch(None)
            learn.assert_called_once()
            self.assertEqual(learn.call_args.kwargs["backend"], "cuda")
        self.assertEqual(ppo.pack(resumed.state), original)
        self.assertEqual(ppo.pack(self.load().state), original)
        self.assertEqual(self.load().view()["v8_backend"], "numpy")

    def test_profiled_host_continues_v8_turn_learner_without_rewriting_history(self):
        self.collect.side_effect = attention_rollouts
        job = self.job
        job.attention = job.context = job.combat = job.action = job.extended = True
        self._historical_batch(store.PRE_PROFILE_CAMPAIGN)
        with closing(sqlite3.connect(job.store.path)) as db:
            previous = db.execute("SELECT * FROM batches WHERE n=1").fetchone()
        loaded = self.load()
        self.assertEqual(ppo.pack(loaded.state), ppo.pack(job.state))
        loaded._batch(None)
        self.assertEqual(ppo.pack(self.load().state), ppo.pack(loaded.state))
        with closing(sqlite3.connect(job.store.path)) as db:
            self.assertEqual(db.execute("SELECT * FROM batches WHERE n=1").fetchone(), previous)
            spec = json.loads(db.execute("SELECT spec FROM learners").fetchone()[0])
            self.assertEqual((spec["campaign"], spec["learning"]), (store.CAMPAIGN_PIN, "ppo-v6"))

    def test_original_v8_turn_upgrade_only_commits_with_a_complete_batch(self):
        self.collect.side_effect = attention_rollouts
        job = self.job
        job.attention = job.context = job.combat = job.action = job.extended = True
        job._batch(None)
        # Reconstruct the prior learner layout and its original host-bound history.
        s = job.state
        old = ppo.State(s.actor, s.critic, s.first[:-1], s.second[:-1], s.step)
        previous = ppo.pack(old)
        spec = store._spec(store.PRE_GROUP_CAMPAIGN, extended=True, attention=True,
                           context=True, combat=True, action=True)
        self.assertEqual(json.loads(spec)["learning"], "ppo-v5")
        with closing(sqlite3.connect(job.store.path)) as db, db:
            raw, fingerprint = db.execute("SELECT record,fingerprint FROM batches").fetchone()
            raw = store._json(dict(json.loads(raw), campaign=store.PRE_GROUP_CAMPAIGN))
            db.execute("UPDATE batches SET record=?, digest=?", (raw, store._digest(17, 1, spec, raw, fingerprint)))
            db.execute("UPDATE learners SET state=?, spec=?, digest=?",
                       (previous, spec, store._digest(17, 1, spec, "", previous)))
        job = self.load()
        self.assertFalse(job.view()["turn"])
        self.assertEqual(ppo.pack(job.state), previous)
        with patch.object(job.store, "save", side_effect=OSError("no space")), self.assertRaises(OSError):
            job._batch(None)
        self.assertEqual(ppo.pack(job.state), previous)
        self.assertEqual(ppo.pack(self.load().state), previous)
        job._batch(None)
        resumed = self.load()
        self.assertTrue(resumed.view()["turn"])
        self.assertEqual(ppo.pack(resumed.state), ppo.pack(job.state))
        self.assertTrue(resumed.state.turn.any())
        self.assertGreater(resumed.state.step, old.step)
        with closing(sqlite3.connect(job.store.path)) as db:
            self.assertEqual(db.execute("SELECT record FROM batches WHERE n=1").fetchone(), (raw,))
            self.assertEqual(json.loads(db.execute("SELECT spec FROM learners").fetchone()[0])["learning"], "ppo-v6")

    def test_fresh_v7_with_original_schedule(self):
        self.collect.side_effect = attention_rollouts
        with patch.object(act_worker, "prepared", return_value=nullcontext(1)):
            self.job.request(0, 17, updates=1, fresh=True, combat=True)
            self.job.runs.worker.join(10)
        self.assertEqual(self.job.status, "completed")
        resumed = self.load()
        self.assertTrue(resumed.combat and resumed.context and resumed.attention)
        self.assertFalse(resumed.extended)

    def test_fresh_v6_and_reject_upgrading_v4(self):
        self.job._batch(None)
        with self.assertRaisesRegex(ValueError, "V5"):
            self.job.request(1, 17, updates=1, context=True)
        self.collect.side_effect = attention_rollouts
        with patch.object(act_worker, "prepared", return_value=nullcontext(1)):
            run = self.job.request(1, 17, fresh=True, updates=1, context=True)
            self.job.runs.worker.join(10)
        self.assertEqual(self.job.status, "completed")
        self.assertNotEqual(run, 17)
        self.assertTrue(self.load().context)
        self.assertFalse(self.load().extended)
        self.assertEqual(act_policy.version(self.job.store.load_actor(run, 1)[2]), 6)

    def test_expanded_schedule_is_distinct_reproducible_and_uses_only_training_results(self):
        history = []
        seen = set()
        for n in range(1, 40):
            pairs = store.schedule(17, n, 0, history=history)
            seeds = [s for s, _ in pairs]
            self.assertEqual(len(set(seeds)), 40)
            self.assertEqual(pairs, store.schedule(17, n, 0, history=history))
            self.assertTrue(set(seeds) <= set(act_worker.PPO_POOL))
            self.assertNotEqual(seeds, [s for s, _ in store.schedule(17, n, 1, history=history)])
            if n == 2:
                self.assertTrue(set(history[-1]["_late"][3]) <= set(seeds))
            seen.update(seeds)
            history.append(dict(_late={2: seeds[:18], 3: seeds[18:22]}))
        self.assertGreater(len(seen), 440)
        with self.assertRaises(ValueError):
            store.schedule(17, 2, 0, history=[dict(_late={2: [act_worker.PPO_HOLDOUTS[0]], 3: []})])

    def test_expanded_batch_only_replaces_failed_slots_and_validates_spares(self):
        self.job.extended = True
        def replace(lanes, actor, schedule, report, cancelled, *, reserves, critic):
            self.assertEqual(critic.shape, (49,))
            batches = [schedule, *reserves]
            self.assertEqual(len({s for batch in batches[:4] for s, _ in batch}), 160)
            self.assertEqual(len({s for batch in batches for s, _ in batch}), 320)
            chosen = schedule.copy()
            chosen[4] = reserves[1][4]
            chosen[15] = reserves[0][15]
            return rollouts(lanes, actor, chosen, report, cancelled)

        self.collect.side_effect = replace
        self.job._batch(None)
        restored = self.load()
        self.assertEqual(restored.history, self.job.history)
        self.assertEqual(restored.history[-1]["replacements"], 3)
        self.assertEqual(restored.history[-1]["retries"], 2)
        self.assertEqual(self.collect.call_count, 1)
        cases = [campaign_case(s, draw, 0) for s, draw in store.schedule(17, 1, 0, history=[])]
        with self.assertRaisesRegex(ValueError, "retry"):
            store.validate_batch(17, 1, 1, cases, history=[])
        s, draw = store.schedule(17, 1, 1, history=[])[1]
        cases[0] = campaign_case(s, draw, 0)
        with self.assertRaisesRegex(ValueError, "Mismatched"):
            store.validate_batch(17, 1, 1, cases, history=[])

    def test_expanded_batch_recovers_after_three_failed_reserves_and_reloads(self):
        self.job.extended = True
        self.job._batch(None)

        def replace(lanes, actor, schedule, report, cancelled, *, reserves, critic):
            self.assertGreaterEqual(len(reserves), 4)
            chosen = schedule.copy()
            chosen[20] = reserves[3][20]
            chosen[1] = reserves[0][1]
            return rollouts(lanes, actor, chosen, report, cancelled)

        self.collect.side_effect = replace
        self.job._batch(None)
        restored = self.load()
        self.assertEqual(restored.history, self.job.history)
        self.assertEqual(restored.history[-1]["retries"], 4)
        self.assertEqual(restored.history[-1]["replacements"], 5)
        self.assertEqual(ppo.pack(restored.state), ppo.pack(self.job.state))

    def test_extra_reserves_are_disjoint_and_expanded_only(self):
        seen = set()
        for n in (1, 2, store.LIMIT):
            history = [dict(_late={2: [], 3: []})] * (n - 1)
            for i in range(act_worker.PPO_RESERVES + 1):
                batch = store.schedule(2**52 - 1, n, i, history=history)
                draws = {draw for _, draw in batch}
                self.assertEqual(len(draws), store.GAMES)
                self.assertTrue(seen.isdisjoint(draws))
                seen.update(draws)
                if i <= store.RETRIES:
                    self.assertEqual(draws, {d for _, d in store.schedule(2**52 - 1, n, i)})
                else:
                    self.assertTrue(all(100_000 <= d < 1_000_000 for d in draws))
        with self.assertRaises(ValueError):
            store.schedule(17, 1, 4)
        with self.assertRaises(ValueError):
            store.schedule(17, 1, act_worker.PPO_RESERVES + 1, history=[])

    def test_bonus_comparison_preserves_origin_and_matches_first_rollouts(self):
        self.job._batch(None)
        before = self.job.store.path.read_bytes()
        rows = [campaign_case(s, store.CAMPAIGN_DRAW, 0) for s in act_worker.PPO_HOLDOUTS]
        self.collect.reset_mock()
        with patch.object(check_ppo, "RUNS", self.directory), \
                patch.object(act_worker, "prepared", return_value=nullcontext(1)), \
                patch.object(act_worker, "run_ppo_holdout", return_value=rows):
            report = check_ppo.compare_bonus(None, 17, self.directory, 1)
        self.assertEqual(report["games_per_arm"], 40)
        self.assertEqual(set(report["arms"]), {"outcomes", "bonus"})
        a, b = self.collect.call_args_list
        self.assertEqual(a.args[2], b.args[2])
        self.assertEqual(act_policy.pack(a.args[1]), act_policy.pack(b.args[1]))
        self.assertEqual(before, self.job.store.path.read_bytes())

    def test_extend_loaded_learner_and_roundtrip_both_assessments(self):
        self.enterContext(patch.object(store, "INTERVAL", 2))
        self.enterContext(patch.object(store, "CAMPAIGN_INTERVAL", 2))
        self.job._batch(None)
        previous = self.job.state.step
        loaded = self.load()
        self.assertFalse(loaded.extended)
        with self.assertRaises(ValueError):
            loaded.request(1, 17, updates=1, extended=False, relic_bonus=True)
        with self.assertRaises(ValueError):
            loaded.request(1, 17, updates=1, extended=1)
        rows = [dict(generation=2, seed=s, outcome="invalid") for s in act_worker.HOLDOUTS]
        panel = [campaign_case(s, store.CAMPAIGN_DRAW, 0) for s in act_worker.PPO_HOLDOUTS]
        panel[0] = dict(seed=act_worker.PPO_HOLDOUTS[0], outcome="invalid")
        with patch.object(act_worker, "prepared", return_value=nullcontext(1)), \
                patch.object(holdout, "compare", return_value=rows), \
                patch.object(act_worker, "run_ppo_holdout", return_value=panel) as evaluate:
            self.assertEqual(loaded.request(1, 17, updates=1, extended=True, relic_bonus=True), 17)
            loaded.runs.worker.join(5)
            self.assertEqual(loaded.status, "completed")
            self.assertIs(evaluate.call_args.args[1], loaded.state.actor)
        restored = self.load()
        self.assertEqual(restored.update, 2)
        self.assertTrue(restored.extended and restored.relic_bonus)
        self.assertGreater(restored.state.step, previous)
        self.assertEqual(ppo.pack(restored.state), ppo.pack(loaded.state))
        self.assertEqual(restored.history, loaded.history)
        self.assertEqual(restored.view()["campaign_assessments"],
                         [dict(update=2, valid=49, invalid=1, clears=0, act3=0, victories=0)])
        self.assertNotIn("_late", restored.view()["history"][0])
        self.assertNotIn("_inventory", restored.view()["history"][0])
        self.assertNotIn("_inventory", restored.view()["assessments"][-1])
        self.assertEqual(restored.stats("evaluation")["games"], 49)
        self.assertEqual(restored.stats("evaluation")["invalid"], 1)
        self.assertEqual(restored.stats("all"), loaded.stats("all"))
        self.assertEqual(restored.stats("all")["games"], 80)
        self.assertEqual(restored.view()["history"][-1]["boss2"], 0)
        self.assertEqual(restored.view()["history"][-1]["boss3"], 0)
        self.assertEqual(restored.store.load_actor(17, 2)[:2], (17, 2))
        for bad in (panel[:-1], panel[::-1], [dict(panel[0], fitness=0), *panel[1:]]):
            with self.assertRaises(ValueError):
                store.campaign_summary(2, bad)

    def test_live_actor_pins_latest_or_assessed_weights_without_writing(self):
        self.enterContext(patch.object(store, "INTERVAL", 2))
        db = self.job.store
        with self.assertRaises(ValueError):
            db.load_actor()
        self.assertFalse(db.path.exists())
        self.job._batch(None)
        self.job._batch(None)
        prior = act_policy.pack(self.job.state.actor)
        rows = [dict(generation=2, seed=s, outcome="invalid") for s in act_worker.HOLDOUTS]
        with patch.object(holdout, "compare", return_value=rows):
            self.job._assess(None)
        self.job._batch(None)
        latest = act_policy.pack(self.job.state.actor)
        self.assertNotEqual(prior, latest)
        before = db.path.read_bytes()
        for requested, expected in ((None, latest), (3, latest), (2, prior)):
            run, update, actor = db.load_actor(17, requested)
            self.assertEqual((run, update), (17, requested or 3))
            self.assertEqual(act_policy.pack(actor), expected)
            self.assertTrue(all(not weights.flags.writeable for weights in actor._parameters()))
        for run, update in ((18, 2), (17, 1), (17, 4), (17, 2.0), (17, True), (17, 0)):
            with self.subTest(run=run, update=update), self.assertRaises(ValueError):
                db.load_actor(run, update)
        self.assertEqual(db.path.read_bytes(), before)
        with closing(sqlite3.connect(db.path)) as conn, conn:
            conn.execute("UPDATE batches SET actor=? WHERE n=2", (latest,))
        with self.assertRaisesRegex(ValueError, "Invalid PPO history"):
            db.load_actor(17, 2)

    def _historical_batch(self, host, *, spec_host=None):
        """Recreate the old checkpoint format, including its host-bound digests."""
        self.job._batch(None)
        n = self.job.update

        def digest(data, payload):
            return sha256(store._json([17, n, spec]).encode() + data.encode() + payload).digest()

        with closing(sqlite3.connect(self.job.store.path)) as db, db:
            state, current = db.execute("SELECT state,spec FROM learners").fetchone()
            pin = spec_host or host
            spec = store._json(dict(json.loads(current), campaign=pin,
                                    evaluation=store._EVALUATORS.get(pin, store.PRE_FAST_ACT)))
            raw, actor = db.execute("SELECT record,fingerprint FROM batches WHERE n=?", (n,)).fetchone()
            record = json.loads(raw)
            if host == PRE_LANTERN_CAMPAIGN:
                del record["campaign"]
            else:
                record["campaign"] = host
            raw = store._json(record)
            db.execute("UPDATE learners SET spec=?, digest=?", (spec, digest("", state)))
            db.execute("UPDATE batches SET record=?, digest=? WHERE n=?", (raw, digest(raw, actor), n))
        return spec

    def test_pre_lantern_checkpoint_resumes_without_rewriting_prior_updates(self):
        self.enterContext(patch.object(store, "INTERVAL", 1))
        original = self._historical_batch(PRE_LANTERN_CAMPAIGN)
        path = self.job.store.path
        before = sha256(path.read_bytes()).digest()
        loaded = self.load()
        self.assertFalse(loaded.blocked)
        self.assertEqual(ppo.pack(loaded.state), ppo.pack(self.job.state))
        self.assertEqual(sha256(path.read_bytes()).digest(), before)
        rows = [dict(generation=1, seed=s, outcome="invalid") for s in act_worker.HOLDOUTS]
        with patch.object(holdout, "compare", return_value=rows):
            loaded._assess(None)
        with closing(sqlite3.connect(path)) as db:
            self.assertEqual(db.execute("SELECT spec FROM learners").fetchone(), (original,))
            previous = db.execute("SELECT * FROM batches WHERE n=1").fetchone()
        resumed = self.load()
        self.assertEqual(resumed.assessments, loaded.assessments)
        resumed._batch(None)
        with closing(sqlite3.connect(path)) as db:
            self.assertEqual(db.execute("SELECT spec FROM learners").fetchone(), (store._spec(),))
            self.assertEqual(db.execute("SELECT * FROM batches WHERE n=1").fetchone(), previous)
        restored = self.load()
        self.assertEqual(restored.history, resumed.history)
        self.assertEqual(restored.assessments, resumed.assessments)
        self.assertEqual(ppo.pack(restored.state), ppo.pack(resumed.state))

    def test_mixed_host_history_finishes_assessment_and_continues_with_current_host(self):
        self._continue_mixed_history((PRE_LANTERN_CAMPAIGN, PRE_CRUSHER_CAMPAIGN))

    def test_pre_test_subject_history_upgrades_without_rewriting_older_batches(self):
        self._continue_mixed_history((PRE_LANTERN_CAMPAIGN, PRE_CRUSHER_CAMPAIGN, PRE_TEST_SUBJECT_CAMPAIGN))

    def test_pre_fast_history_keeps_both_expanded_plans_and_pending_campaign_assessment(self):
        self.enterContext(patch.object(store, "INTERVAL", 3))
        self.enterContext(patch.object(store, "CAMPAIGN_INTERVAL", 3))
        self._historical_batch(PRE_FAST_CAMPAIGN)
        self.job.extended = True
        self._historical_batch(PRE_FAST_CAMPAIGN)
        self.job.relic_bonus = True
        original = self._historical_batch(PRE_FAST_CAMPAIGN)
        path = self.job.store.path
        before = sha256(path.read_bytes()).digest()
        loaded = self.load()
        self.assertFalse(loaded.blocked)
        self.assertTrue(loaded.extended and loaded.relic_bonus)
        self.assertEqual(loaded.history, self.job.history)
        self.assertEqual(ppo.pack(loaded.state), ppo.pack(self.job.state))
        old_actor = act_policy.pack(loaded.state.actor)
        self.assertEqual(act_policy.pack(loaded.store.load_actor(17, 3)[2]), old_actor)
        self.assertEqual(sha256(path.read_bytes()).digest(), before)

        rows = [dict(generation=3, seed=s, outcome="invalid") for s in act_worker.HOLDOUTS]
        panel = [campaign_case(s, store.CAMPAIGN_DRAW, 0) for s in act_worker.PPO_HOLDOUTS]
        with patch.object(holdout, "compare", return_value=rows), \
                patch.object(act_worker, "run_ppo_holdout", return_value=panel):
            loaded._assess(None)
        with closing(sqlite3.connect(path)) as db:
            self.assertEqual(db.execute("SELECT spec FROM learners").fetchone(), (original,))
            prior = db.execute("SELECT * FROM batches ORDER BY n").fetchall()
            report = json.loads(db.execute("SELECT assessment FROM batches WHERE n=3").fetchone()[0])
            self.assertEqual(report["evaluation"], store.ACT_PIN)
            self.assertEqual(report["campaign_host"], store.CAMPAIGN_PIN)
            self.assertEqual(report["rows"], dict(act1=rows, campaign=panel))
        resumed = self.load()
        self.assertEqual(resumed.assessments, loaded.assessments)
        self.assertEqual(resumed.assessments[0]["campaign"]["valid"], len(panel))
        resumed._batch(None)
        with closing(sqlite3.connect(path)) as db:
            self.assertEqual(db.execute("SELECT * FROM batches WHERE n<=3 ORDER BY n").fetchall(), prior)
            self.assertEqual(db.execute("SELECT spec FROM learners").fetchone(),
                             (store._spec(extended=True, relic_bonus=True),))
        restored = self.load()
        self.assertEqual(restored.history, resumed.history)
        self.assertEqual(restored.assessments, resumed.assessments)
        self.assertEqual(ppo.pack(restored.state), ppo.pack(resumed.state))
        self.assertEqual(act_policy.pack(restored.store.load_actor(17, 3)[2]), old_actor)

    def test_pending_v6_panel_records_changed_campaign_host_even_when_act_pin_is_unchanged(self):
        self.enterContext(patch.object(store, "INTERVAL", 1))
        self.enterContext(patch.object(store, "CAMPAIGN_INTERVAL", 1))
        self.collect.side_effect = attention_rollouts
        self.job.extended = self.job.attention = self.job.context = True
        self._historical_batch(store.PRE_COMBAT_CAMPAIGN)
        job = self.load()
        rows = [dict(generation=1, seed=s, outcome="invalid") for s in act_worker.HOLDOUTS]
        full = [dict(seed=s, outcome="invalid") for s in act_worker.PPO_HOLDOUTS]
        with (patch.object(holdout, "compare", return_value=rows),
              patch.object(act_worker, "run_ppo_holdout", return_value=full)):
            job._assess(None, None)
        with closing(sqlite3.connect(job.store.path)) as db:
            report = json.loads(db.execute("SELECT assessment FROM batches").fetchone()[0])
        self.assertEqual(report.get("campaign_host"), store.CAMPAIGN_PIN)
        self.assertEqual(self.load().assessments, job.assessments)

    def test_expanded_history_must_use_the_exact_recorded_host_spec(self):
        self.job.extended = True
        self._historical_batch(PRE_FAST_CAMPAIGN, spec_host=store.CAMPAIGN_PIN)
        self.job._batch(None)
        with self.assertRaisesRegex(ValueError, "Invalid PPO history"):
            self.job.store.load()

    def _reject_expanded_host(self, host):
        self.job.extended = True
        self._historical_batch(host)
        before = sha256(self.job.store.path.read_bytes()).digest()
        with self.assertRaisesRegex(ValueError, "Invalid PPO state"):
            self.job.store.load()
        with self.assertRaisesRegex(ValueError, "Stale PPO checkpoint"):
            self.job._batch(None)
        self.assertEqual(sha256(self.job.store.path.read_bytes()).digest(), before)

    def test_expanded_plan_rejects_pre_map_host(self):
        self._reject_expanded_host(PRE_PPO_MAPS_CAMPAIGN)

    def test_expanded_plan_rejects_unknown_host(self):
        self._reject_expanded_host("a" * 64)

    def test_expanded_history_cannot_go_back_to_pre_fast_host(self):
        self.job.extended = True
        self.job._batch(None)
        self._historical_batch(PRE_FAST_CAMPAIGN)
        with self.assertRaisesRegex(ValueError, "campaign host went backwards"):
            self.job.store.load()

    def _continue_mixed_history(self, hosts):
        last = len(hosts)
        self.enterContext(patch.object(store, "INTERVAL", last))
        for host in hosts[:-1]:
            self._historical_batch(host)
        original = self._historical_batch(hosts[-1])
        loaded = self.load()
        self.assertFalse(loaded.blocked)
        self.assertEqual(loaded.history, self.job.history)
        self.assertEqual(ppo.pack(loaded.state), ppo.pack(self.job.state))
        rows = [dict(generation=last, seed=s, outcome="invalid") for s in act_worker.HOLDOUTS]
        with patch.object(holdout, "compare", return_value=rows):
            loaded._assess(None)
        with closing(sqlite3.connect(self.job.store.path)) as db:
            self.assertEqual(db.execute("SELECT spec FROM learners").fetchone(), (original,))
            prior = db.execute("SELECT * FROM batches ORDER BY n").fetchall()
        loaded._batch(None)
        with closing(sqlite3.connect(self.job.store.path)) as db:
            self.assertEqual(db.execute("SELECT * FROM batches WHERE n<=? ORDER BY n", (last,)).fetchall(), prior)
            self.assertEqual(db.execute("SELECT spec FROM learners").fetchone(), (store._spec(),))
            raw, = db.execute("SELECT record FROM batches WHERE n=?", (last + 1,)).fetchone()
            self.assertEqual(json.loads(raw)["campaign"], store.CAMPAIGN_PIN)
        resumed = self.load()
        self.assertEqual(resumed.history, loaded.history)
        self.assertEqual(resumed.assessments, loaded.assessments)
        self.assertEqual(ppo.pack(resumed.state), ppo.pack(loaded.state))

    def test_known_host_downgrades_rejected_even_with_valid_digests(self):
        self.job._batch(None)
        self._historical_batch(PRE_CRUSHER_CAMPAIGN)
        with self.assertLogs("src.ppo_training", "ERROR"):
            self.assertTrue(self.load().blocked)

    def test_downgrade_within_historical_batches_rejected_after_new_host_upgrade(self):
        self._historical_batch(PRE_TEST_SUBJECT_CAMPAIGN)
        self._historical_batch(PRE_CRUSHER_CAMPAIGN)
        self.job._batch(None)
        with self.assertRaisesRegex(ValueError, "campaign host went backwards"):
            self.job.store.load()

    def test_unknown_host_cannot_resume_even_if_all_checksums_match(self):
        self._historical_batch("a" * 64)
        with self.assertLogs("src.ppo_training", "ERROR"):
            self.assertTrue(self.load().blocked)

    def test_all_draws_separate_across_updates_and_retries(self):
        draws = set()
        for update in (1, 2, store.LIMIT):
            for retry in range(store.RETRIES + 1):
                batch = store.schedule(2**52 - 1, update, retry)
                self.assertEqual([k for k, d in batch], list(act_worker.TRAINING_POOL) * 2)
                self.assertTrue(all(10**6 <= d < 2**32 and d not in draws for k, d in batch))
                draws.update(d for k, d in batch)
        self.assertEqual(len(draws), 3 * store.GAMES * (1 + store.RETRIES))

    def test_frozen_replay_uses_only_next_update_draws_and_cannot_save(self):
        self.enterContext(patch.object(check_ppo, "RUNS", self.directory))
        self.job._batch(None)
        self.collect.reset_mock()
        before = sha256(self.job.store.path.read_bytes()).digest()
        pairs = [store.schedule(17, 2, r)[r] for r in (0, 3)]
        draws = [draw for _, draw in pairs]
        with patch.object(act_worker, "prepared", return_value=nullcontext(1)) as prepare:
            for run, invalid in ((16, draws), (17, draws * 2), (17, [store.schedule(17, 1, 0)[0][1]])):
                with self.assertRaises(ValueError):
                    check_ppo.replay(None, run, self.directory, invalid)
            prepare.assert_not_called()
            result = check_ppo.replay(None, 17, self.directory, draws)
        self.assertEqual(result["update"], 2)
        self.assertEqual([case["draw"] for case in result["cases"]], draws)
        self.assertEqual(self.collect.call_count, 2)
        for call in self.collect.call_args_list:
            self.assertEqual(call.args[2], pairs)
            self.assertEqual(act_policy.pack(call.args[1]), act_policy.pack(self.job.state.actor))
        self.assertEqual(sha256(self.job.store.path.read_bytes()).digest(), before)

    def test_frozen_replay_rejects_changed_decisions_even_if_results_match(self):
        self.enterContext(patch.object(check_ppo, "RUNS", self.directory))
        self.job._batch(None)
        self.collect.reset_mock()

        def drift(*args):
            batch = rollouts(*args)
            if self.collect.call_count == 2:
                batch[0][1].clear()
            return batch

        self.collect.side_effect = drift
        with patch.object(act_worker, "prepared", return_value=nullcontext(1)):
            with self.assertRaisesRegex(ValueError, "Changed PPO replay"):
                check_ppo.replay(None, 17, self.directory, [store.schedule(17, 2, 0)[0][1]])

    def test_retry_discard_and_resume_optimizer_exactly(self):
        def retry(*args, **kwargs):
            if self.collect.call_count == 1:
                raise act_worker.TrialFailure(*args[2][0], 0)
            return rollouts(*args, **kwargs)

        self.collect.side_effect = retry
        with self.assertLogs("src.ppo_training", "WARNING"):
            self.job._batch(None)
        first, second = self.collect.call_args_list
        self.assertIs(first.args[1], second.args[1])
        self.assertTrue(set(first.args[2]).isdisjoint(second.args[2]))
        self.assertEqual(self.job.history[0]["retries"], 1)
        self.assertNotEqual(act_policy.pack(first.args[1]), act_policy.pack(self.job.state.actor))
        resume = self.load()
        self.assertEqual(resume.history, self.job.history)
        self.assertEqual(ppo.pack(resume.state), ppo.pack(self.job.state))
        resume._batch(None)
        self.assertGreater(resume.state.step, self.job.state.step)
        self.assertEqual(self.load().history, resume.history)
        with self.assertRaisesRegex(ValueError, "Stale PPO"):
            self.job._batch(None)
        self.assertEqual(self.job.update, 1)
        self.assertEqual(ppo.pack(self.load().state), ppo.pack(resume.state))

    def test_incomplete_or_mismatched_evidence_cannot_train(self):
        rows = rollouts(None, None, store.schedule(17, 1, 0), lambda *args: None, Event())
        self.collect.side_effect = None
        with patch.object(ppo, "update") as learn:
            for bad in (rows[:-1], rows[::-1], rows[:-1] + [rows[0]], rows[:-1] + [(rows[-1][0], [])]):
                self.collect.return_value = bad
                with self.assertRaises(ValueError):
                    self.job._batch(None)
            frame, action, reward = rows[0][1][0]
            rows[0][1][0] = frame, action, reward + 1
            self.collect.return_value = rows
            with self.assertRaisesRegex(ValueError, "reward"):
                self.job._batch(None)
            learn.assert_not_called()
        self.assertFalse(self.job.store.path.exists())

    def test_disk_failure_or_cancellation_preserves_last_commit(self):
        self.job._batch(None)
        before = ppo.pack(self.job.state)
        with patch.object(self.job.store, "save", side_effect=sqlite3.OperationalError):
            with self.assertRaises(sqlite3.OperationalError):
                self.job._batch(None)
        self.assertEqual(ppo.pack(self.job.state), before)

        def cancel(*args, **kwargs):
            rows = rollouts(*args, **kwargs)
            self.job.cancelled.set()
            return rows

        self.collect.side_effect = cancel
        with self.assertRaises(InterruptedError):
            self.job._batch(None)
        self.assertEqual(self.job.update, 1)
        self.assertEqual(ppo.pack(self.load().state), before)
        with patch.object(act_worker, "prepared", return_value=nullcontext(1)):
            self.job.request(1, 17, fresh=True, updates=1)
            self.job.runs.worker.join(5)
        self.assertEqual((self.job.status, self.job.run_id, self.job.update), ("cancelled", 17, 1))
        self.assertEqual(ppo.pack(self.job.state), before)

    def test_corruption_blocks_only_ppo(self):
        old = self.directory / "act-training.sqlite3"
        old.write_bytes(b"untouched")
        self.job._batch(None)
        with closing(sqlite3.connect(self.job.store.path)) as db, db:
            db.execute("UPDATE batches SET record='{}'")
        with self.assertLogs("src.ppo_training", "ERROR"):
            resume = self.load()
        self.assertTrue(resume.blocked)
        self.assertIsNone(resume.request(0, 0, fresh=True, updates=1))
        self.assertEqual(old.read_bytes(), b"untouched")

    def test_new_run_uses_its_own_learner_and_retains_the_previous_one(self):
        self.job._batch(None)
        saved = ppo.pack(self.job.state)
        with patch.object(act_worker, "prepared", return_value=nullcontext(1)), \
                patch("src.ppo_training.secrets.randbelow", return_value=39):
            self.assertEqual(self.job.request(1, 17, fresh=True, updates=1), 40)
            self.job.runs.worker.join(5)
        self.assertEqual(self.job.status, "completed")
        loaded = self.load()
        self.assertEqual((loaded.run_id, loaded.update), (40, 1))
        self.assertNotEqual(saved, ppo.pack(loaded.state))
        with closing(sqlite3.connect(self.job.store.path)) as db:
            self.assertEqual(db.execute("SELECT state FROM learners WHERE run=17").fetchone(), (saved,))
        self.assertIsNone(loaded.request(1, 17, updates=1))

    def test_interrupted_final_assessment_reuses_frozen_actor_with_no_updates(self):
        self.enterContext(patch.object(store, "INTERVAL", 1))
        self.enterContext(patch.object(store, "LIMIT", 1))
        self.enterContext(patch.object(act_worker, "prepared", return_value=nullcontext(1)))
        self.job._batch(None)
        learner = ppo.pack(self.job.state)
        rows = [dict(generation=1, seed=s, outcome="death", floor=1, boss=False, hp=0,
                     kills=1, trace="a" * 64) for s in act_worker.HOLDOUTS]
        rows[0] = dict(generation=1, seed=act_worker.HOLDOUTS[0], outcome="invalid")
        resume = self.load()
        with patch.object(holdout, "compare", return_value=rows) as compare:
            self.assertEqual(resume.request(1, 17, updates=0), 17)
            resume.runs.worker.join(5)
            self.assertEqual(compare.call_args.args[1][0][2], act_policy.pack(resume.state.actor))
        self.assertEqual(resume.status, "completed")
        self.assertEqual(self.collect.call_count, 1)
        self.assertEqual(resume.assessments[0]["valid"], 49)
        self.assertEqual(resume.assessments[0]["invalid"], 1)
        loaded = self.load()
        self.assertEqual(loaded.assessments, resume.assessments)
        self.assertEqual(ppo.pack(loaded.state), learner)
        self.assertIsNone(loaded.request(1, 17, updates=0))


class ComparisonTests(TestCase):
    def test_attention_comparison_rejects_bad_budgets_and_stops_when_pairing_breaks(self):
        prepared = self.enterContext(patch.object(act_worker, "prepared", return_value=nullcontext(1)))
        for run, updates in ((0, 2), (True, 2), (17, 1), (17, 2.0), (17, store.INTERVAL + 1)):
            with self.assertRaisesRegex(ValueError, "comparison"):
                check_ppo.compare_attention(None, run, updates)
        prepared.assert_not_called()
        with TemporaryDirectory() as temp, patch.object(check_ppo, "RUNS", Path(temp)), \
                patch.object(PPOTraining, "_batch", autospec=True) as batch:
            batch.side_effect = lambda job, lanes: job.history.append(dict(retries=1))
            with self.assertRaisesRegex(ValueError, "retry"):
                check_ppo.compare_attention(None, 7, 2)
            batch.assert_called_once()
            self.assertEqual(list(Path(temp).iterdir()), [])

    def test_equal_budget_and_complete_triples_on_both_draws(self):
        def assess(lanes, models, draw):
            self.assertFalse(lanes)
            self.assertEqual(models, ["ppo", "hybrid", "evolution"])
            return [dict(generation=arm, seed=s, floor=3, boss=False, kills=2,
                         outcome="invalid" if i == j else "death")
                    for i, arm in enumerate(models) for j, s in enumerate(act_worker.HOLDOUTS)]

        self.enterContext(patch.object(act_worker, "prepared",
                                       side_effect=lambda root, campaign=False: nullcontext(campaign)))
        learner = self.enterContext(patch.object(check_ppo, "_learner", return_value=({"games": 1680}, "ppo")))
        self.enterContext(patch.object(check_ppo.check_hybrid, "_arm",
                                       side_effect=lambda lanes, root, run, name: ({}, name)))
        compare = self.enterContext(patch.object(holdout, "compare", side_effect=assess))
        results = check_ppo.experiment(None, 7, compare=True)["act1_holdout"]
        learner.assert_called_once_with(None, 7, 42)
        self.assertEqual([call.args[-1] for call in compare.call_args_list], [71001, 71002])
        self.assertEqual([(r["draw"], r["paired"]) for r in results], [(71001, 47), (71002, 47)])
        learner.return_value = ({"games": 1679}, "ppo")
        with self.assertRaisesRegex(ValueError, "Unmatched"):
            check_ppo.experiment(None, 7, compare=True)
        self.assertEqual(compare.call_count, 2)
