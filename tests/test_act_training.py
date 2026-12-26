"""Act 1 ranking, publication and checkpoint boundaries, with synthetic trial evidence."""

from contextlib import closing, nullcontext
from itertools import product
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from threading import Event
from unittest import TestCase
from unittest.mock import patch

from src import act_training as training
from src.dashboard import Runs
from src.frozen_champion import load_champion
from src.training.act_reward import fitness
from tests import test_dashboard
from tests.check_linked_build import PRE_CRUSHER_CAMPAIGN, PRE_LANTERN_CAMPAIGN, PRE_TEST_SUBJECT_CAMPAIGN
from tests.test_act_worker import result


SCHEMA_2 = dict(training.SPEC, schema=2, policy=1, inputs=9741, actions=247,
                host="95C949B9ED2BC2DA630F1A3C9AD08A6587CCD614992A528669014AA485FE7848",
                genetics="adaptive-v1", reward="progress-v1")


def batch(draw, winner=4, *, seeds=training.SEEDS):
    cases = []
    for seed, slot in product(seeds, range(training.SIZE)):
        case = result(seed, draw, slot)
        if slot == 0:
            case["points"] = 3
        if slot == winner and seed == seeds[0]:
            case.update(outcome="boss_clear", hp=2, steps=150, fights=8, points=4,
                        route=[dict(col=3, row=i, point_type="Monster" if i < 16 else "Boss")
                               for i in range(1, 17)])
            case["deck"].append(dict(model_id="BASH", upgrades=1))
            case["relics"].append("OTHER")
        case["fitness"] = fitness(case)
        cases.append(case)
    return cases


def run(runtime, models, draw, progress, cancelled, *, seeds):
    for i, case in enumerate(batch(draw, seeds=seeds), 1):
        progress(i, training.TOTAL, case)


class RankingTests(TestCase):
    def test_earlier_campaign_hosts_preserve_archive_and_hybrid_metadata(self):
        layouts = (dict(), dict(species_size=25), dict(species_size=50, selective=True),
                   dict(species_size=50, selective=True, archive=True),
                   dict(species_size=50, selective=True, archive=True, exposure=()),
                   dict(species_size=50, selective=True, archive=True, exposure=tuple(range(20)), hybrid=True))
        prior_hosts = (PRE_LANTERN_CAMPAIGN, PRE_CRUSHER_CAMPAIGN, PRE_TEST_SUBJECT_CAMPAIGN)
        for host, options in product(prior_hosts, layouts):
            with self.subTest(host=host, options=options):
                current = training.campaign_spec(True, True, **options)
                prior = dict(current, host=host)
                raw = training._json(prior)
                config = training.campaign_config(raw)
                self.assertEqual(config, training.campaign_config(training._json(current)))
                self.assertEqual(training.compact_archive(raw, config), "species_size" in options)
                for invalid in (dict(prior, host="0" * 64), dict(prior, policy=-1)):
                    self.assertFalse(training.is_campaign_spec(training._json(invalid)))
                    self.assertFalse(training.compact_archive(training._json(invalid), config))

    def test_shuffled_pairs_cover_the_pool_and_retry_exactly(self):
        pool = training.act_worker.TRAINING_POOL
        self.assertEqual(len(set(pool)), 20)
        self.assertTrue(set(pool).isdisjoint(training.act_worker.HOLDOUTS))
        def block(run, start):
            return [training.seed_pair(run, n) for n in range(start, start + 10)]
        pairs = block(7, 441)
        self.assertEqual(pairs, block(7, 441))
        self.assertNotEqual(pairs, block(7, 451))
        self.assertNotEqual(pairs, block(8, 441))
        self.assertCountEqual([seed for pair in pairs for seed in pair], pool)
        cases = batch(20445, seeds=pairs[4])
        scores, best = training.evaluate(7, 445, cases, seeds=pairs[4])
        self.assertEqual(len(scores), 25)
        self.assertEqual(tuple(c["seed"] for c in best["cases"]), pairs[4])
        cases[0]["seed"] = pairs[5][0]
        with self.assertRaises(ValueError):
            training.evaluate(7, 445, cases, seeds=pairs[4])

    def test_boss_before_points_and_distinct_champion_inventories(self):
        cases = batch(20001)
        scores, best = training.evaluate(7, 1, cases)
        self.assertEqual(scores[0], (0, 180))
        self.assertEqual(scores[4], (1, 4050))
        self.assertEqual(best["points"], 5)
        self.assertEqual((best["network"], best["furthest"]), (4, 16))
        first, second = best["cases"]
        self.assertEqual(first["deck"][-1], dict(model_id="BASH", upgrades=1))
        self.assertEqual(second["relics"], ["R"])
        self.assertNotEqual(first["relics"], second["relics"])
        self.assertEqual(training.evaluate(7, 1, cases[::-1]), (scores, best))

    def test_highest_fitness_is_not_necessarily_the_champion(self):
        cases = batch(20001)
        for case in cases:
            if case["network"] == 1:
                case["route"] = [dict(row=i, col=3, point_type="Monster" if i < 16 else "Boss")
                                 for i in range(1, 17)]
                case.update(fights=8, steps=150, points=10)
                case["fitness"] = fitness(case)
        scores, best = training.evaluate(7, 1, cases)
        self.assertEqual(best["network"], 4)
        self.assertGreater(scores[1][1], best["fitness"])
        self.assertEqual(best["max_fitness"], scores[1][1])
        self.assertEqual(best["avg_fitness"], sum(score for _, score in scores) / len(scores))
        ledger, selective = training.evaluate(7, 1, cases, selective=True)
        self.assertEqual(ledger, scores)
        self.assertEqual((selective["network"], selective["clears"]), (1, 0))
        # Two boss losses at 202.5 each tie the 405.0 total with one clear.
        for case in cases:
            if case["network"] == 1:
                case.update(points=7, damage_bonus=15)
                case["fitness"] = fitness(case)
        ledger, tied = training.evaluate(7, 1, cases, selective=True)
        self.assertEqual(ledger[1][1], ledger[4][1])
        self.assertEqual(tied["network"], 4)

    def test_tie_matches_first_elite_and_bad_evidence_never_ranks(self):
        cases = batch(20001, winner=None)
        for case in cases:
            case.update(points=1)
            case["fitness"] = fitness(case)
        scores, best = training.evaluate(7, 1, cases)
        self.assertEqual(best["network"], training._rank(scores, training._rng(7, 1))[0])
        for invalid in (cases[:-1], cases[:-1] + [cases[0]],
                        [cases[0] | {"draw": 17}, *cases[1:]],
                        [cases[0] | {"outcome": "boss_clear", "hp": 1}, *cases[1:]]):
            with self.assertRaises(ValueError):
                training.evaluate(7, 1, invalid)


    def test_progress_can_beat_more_kills(self):
        cases = batch(20001, winner=None)
        cases[1]["route"].extend(dict(row=i, col=4, point_type="Monster") for i in (2, 3))
        cases[1].update(fights=3, damage_bonus=80)
        cases[1]["fitness"] = fitness(cases[1])
        _, best = training.evaluate(7, 1, cases)
        self.assertEqual((best["network"], best["points"], best["fitness"]), (1, 2, 340))
        self.assertEqual(best["survival"], 1 / 50)


class PersistenceTests(TestCase):
    def test_population_swap_is_atomic_on_disk_failure_and_retries_cleanly(self):
        folder = Path(self.enterContext(TemporaryDirectory()))
        store = training.Checkpoints(folder)
        original = training.act_policy.policy(1)
        child = training.act_policy.policy(2)
        store.save(7, 1, batch(20001), original, [original] * training.SIZE, diversity=0)
        with closing(sqlite3.connect(store.path)) as db:
            self.assertEqual(db.execute("PRAGMA page_size").fetchone()[0], 65536)
        packed = training.act_worker.pack_policy(child)
        with patch.object(training.act_worker, "pack_policy",
                          side_effect=[packed] * training.SIZE + [OSError("full disk")]):
            with self.assertRaises(OSError):
                store.save(7, 2, batch(20002), child, [child] * training.SIZE, diversity=0)
        with closing(sqlite3.connect(store.path)) as db:
            self.assertEqual(db.execute("SELECT gen FROM active").fetchone(), (1,))
            self.assertEqual(db.execute("SELECT count(*) FROM champions").fetchone(), (1,))
            self.assertIsNone(db.execute("SELECT name FROM sqlite_master WHERE name='incoming'").fetchone())
        before = store.load()[2]
        expected = training.act_worker.pack_policy(original)
        self.assertTrue(all(training.act_worker.pack_policy(c) == expected for c in before))
        store.save(7, 2, batch(20002), child, [child] * training.SIZE, diversity=0)
        _, rows, restored, _ = store.load()
        self.assertEqual(len(rows), 2)
        self.assertEqual(len(restored), training.SIZE)
        self.assertTrue(all(training.act_worker.pack_policy(c) == packed for c in restored))

    def test_retry_discards_all_partial_scores_and_reloads_same_pair(self):
        from src.campaign import training_case
        folder = Path(self.enterContext(TemporaryDirectory()))
        job = training.ActTraining(Runs(folder), ("root",))
        job.run_id = 9
        attempts = []

        def simulate(runtime, parents, draw, progress, cancelled, *, seeds):
            attempts.append((id(parents), draw, seeds))
            for i, c in enumerate(batch(draw, seeds=seeds), 1):
                c["acts"] = [dict(act=1, ancient="NEOW", cleared=c["outcome"] == "boss_clear",
                                  kills=c["points"], **{k: c[k] for k in (
                                      "fights", "hp", "steps", "opening", "boss", "route",
                                      "elites", "damage_bonus", "trace_sha256")})]
                if c["acts"][0]["cleared"]:
                    c.update(outcome="death", hp=0)
                    c["acts"][0].update(cleared=False, hp=0)
                progress(i, 50, training_case(c))
                if len(attempts) == 1:
                    raise training.act_worker.TrialFailure(seeds[0], draw, 0)

        with patch.object(training.act_worker, "run_population", simulate), self.assertLogs(training.LOG):
            job._generation(training.act_worker._Lanes(None, 1, campaign=True))
        self.assertEqual(attempts, [(attempts[0][0], draw, training.seed_pair(9, 1)) for draw in (20001, 21001)])
        restored = training.ActTraining(Runs(folder), ("root",))
        self.assertEqual(restored.history, job.history)
        self.assertEqual(restored.history[0]["retries"], 1)
        view = restored.view(1)
        for short in view["history"][0]["cases"]:
            full = next(c for c in view["detail"]["cases"]
                        if (c["network"], c["seed"]) == (short["network"], short["seed"]))
            self.assertNotIn("deck", short)
            self.assertIn("deck", full)
            self.assertEqual(short["act_count"], len(full["acts"]))
            self.assertEqual(short["route"], full["route"][-1:])
        self.assertEqual([c["draw"] for c in restored.batches[0]], [21001] * 50)

        # Resume each previous campaign host only with its original schema.
        for schema, host in (
            (5, "F8E4B83490DE0EC7F290DAE83416EE7D03C7CD2D244233E16676BBFAA20D260B"),
            (5, "5418F3EA5503D1B464D2F07C97061F3E358A1DEC5DE1C749551852180D2BEBD0"),
            (6, "1A926EE592FE04D37BD04B982FBFA74DFCA13E01DAB93C5DEFAFEB58F8A85540"),
        ):
            prior = dict(training.CAMPAIGN_SPEC, schema=schema, host=host)
            wrong = dict(prior, schema=6 if schema == 5 else 5)
            self.assertFalse(training.is_campaign_spec(training._json(wrong)))
            with closing(sqlite3.connect(job.store.path)) as db, db:
                db.execute("UPDATE active SET spec=?", (training._json(prior),))
            resumed = training.ActTraining(Runs(folder), ("root",))
            self.assertEqual(resumed.history, job.history)
        with patch.object(training.act_worker, "run_population", simulate):
            resumed._generation(training.act_worker._Lanes(None, 1, campaign=True))
        self.assertEqual(resumed.store.load()[3], resumed.history)
        with closing(sqlite3.connect(job.store.path)) as db:
            spec, = db.execute("SELECT spec FROM active").fetchone()
        self.assertNotEqual(prior["host"], training.CAMPAIGN_PIN)
        self.assertEqual(json.loads(spec), training.CAMPAIGN_SPEC)

    def test_schema_2_reload_and_continue_with_schema_3(self):
        store = training.Checkpoints(Path(self.enterContext(TemporaryDirectory())))
        parents = [training.act_policy.policy(13)] * training.SIZE
        cases = batch(20001)
        store.save(7, 1, cases, parents[4], parents, diversity=0.25)
        with closing(sqlite3.connect(store.path)) as db, db:
            db.execute("UPDATE active SET spec=?", (training._json(SCHEMA_2),))

        run_id, batches, population, history = store.load()
        self.assertEqual((run_id, batches), (7, [cases]))
        self.assertEqual(training.act_worker.pack_policy(population[0]), training.act_worker.pack_policy(parents[0]))
        self.assertEqual((history[0]["network"], history[0]["fitness"], history[0]["diversity"]), (4, 4050, 0.25))

        next_cases = batch(20002)
        store.save(run_id, 2, next_cases, population[4], population, diversity=0.5)
        with closing(sqlite3.connect(store.path)) as db:
            spec, = db.execute("SELECT spec FROM active").fetchone()
        expected = dict(SCHEMA_2, schema=3, host=training.ACT_PIN, policy=training.act_policy.VERSION)
        self.assertEqual(json.loads(spec), expected)
        _, restored, _, winners = store.load()
        self.assertEqual(restored, [cases, next_cases])
        self.assertEqual(winners[0], history[0])

    def test_resume_before_demon_form_animation_fix(self):
        self._resume_before_animation_fix("0F8B88CF664BACE0129A3DB215C75AE842197B9EBF21B803BCD0FAD19211F9CD")

    def test_resume_before_hand_of_greed_animation_fix(self):
        self._resume_before_animation_fix("E4DBA218CAABC628E02FDC113B5FF5279015D26F83469A4841D61F0CAE7C9CDC")

    def test_resume_before_rolling_boulder_animation_fix(self):
        self._resume_before_animation_fix("FED5208F49A77161321379574B591E436AE2D96B4FE2C3D0248B4A1DAFC2C5CA")

    def test_resume_before_toolbox_prompt_fix(self):
        self._resume_before_animation_fix("82DAECC3F0EA862562866667E53E64B3C806E659ED547C984535DF4B6658A684")

    def test_resume_before_holdout_support(self):
        self._resume_before_animation_fix("C5DE6850737048F35DFBCC8B29F675D697B9C87715137BFFA8F13085F0CD5A23")

    def _resume_before_animation_fix(self, host):
        store = training.Checkpoints(Path(self.enterContext(TemporaryDirectory())))
        parent = training.act_policy.policy(13)
        cases = batch(20001)
        store.save(7, 1, cases, parent, [parent] * training.SIZE, diversity=0)
        prior = dict(SCHEMA_2, schema=3, policy=2, host=host)
        with closing(sqlite3.connect(store.path)) as db, db:
            db.execute("UPDATE active SET spec=?", (training._json(prior),))
        run, batches, population, history = store.load()
        self.assertEqual((run, batches), (7, [cases]))
        store.save(run, 2, batch(20002), population[0], population, diversity=0)
        self.assertEqual(store.load()[3][:1], history)
        with closing(sqlite3.connect(store.path)) as db:
            spec, = db.execute("SELECT spec FROM active").fetchone()
        self.assertNotEqual(training.ACT_PIN, prior["host"])
        self.assertEqual(json.loads(spec), dict(prior, host=training.ACT_PIN))

    def test_reject_mismatched_checkpoint_host_or_policy(self):
        store = training.Checkpoints(Path(self.enterContext(TemporaryDirectory())))
        parent = training.act_policy.policy(13)
        store.save(7, 1, batch(20001), parent, [parent] * training.SIZE, diversity=0)
        for spec in (dict(SCHEMA_2, host="0" * 64), dict(SCHEMA_2, policy=2),
                     dict(training.SPEC, host="0" * 64)):
            with self.subTest(schema=spec["schema"], host=spec["host"], policy=spec["policy"]):
                with closing(sqlite3.connect(store.path)) as db, db:
                    db.execute("UPDATE active SET spec=?", (training._json(spec),))
                with self.assertRaises(ValueError):
                    store.load()

    def test_legacy_continuation_keeps_scores_and_restarts_schedule(self):
        folder = Path(self.enterContext(TemporaryDirectory()))
        store = training.Checkpoints(folder)
        parents = [training.act_policy.policy(13)] * 25
        cases = batch(20001, winner=None)
        store.save(7, 1, cases, parents[0], parents, diversity=0)
        for case in cases:
            for key in ("fitness", "elites", "damage_bonus"):
                del case[key]
        raw = training._json(cases)
        digest = training.sha256(raw.encode() + training.act_worker.pack_policy(parents[0])).digest()
        with closing(sqlite3.connect(store.path)) as db, db:
            db.execute("UPDATE champions SET cases=?, digest=?", (raw, digest))
            db.execute("UPDATE active SET spec=?", (training._json(training.LEGACY_SPEC),))
        job = training.ActTraining(Runs(folder), ("root",))
        self.assertTrue(job.view()["legacy"])
        self.assertNotIn("fitness", job.history[0])
        self.assertNotIn("max_fitness", job.history[0])
        self.assertEqual(job.history[0]["points"], 6)
        job.live = []
        with patch.object(training.act_worker, "run_population", run):
            job._generation(None)
        restored = training.ActTraining(Runs(folder), ("root",))
        self.assertFalse(restored.view()["legacy"])
        self.assertEqual(restored.history, job.history)
        self.assertEqual(restored.view()["seeds"], list(training.seed_pair(job.run_id, 2)))
        self.assertEqual(restored.view(1)["seeds"], list(training.SEEDS))
        _, info = load_champion(folder, 2)
        self.assertEqual([c["seed"] for c in info["cases"]], restored.view(2)["seeds"])
        _, old = load_champion(folder, 1)
        self.assertEqual([c["seed"] for c in old["cases"]], list(training.SEEDS))
        self.assertEqual(restored.batches[0], cases)
        self.assertEqual(restored.history[1]["temperature"], 1)
        self.assertEqual(restored.history[1]["origin"], "legacy mutation")

    def test_atomic_failure_recovery_and_exact_parent(self):
        folder = Path(self.enterContext(TemporaryDirectory()))
        job = training.ActTraining(Runs(folder), ("root",))
        self.enterContext(patch.object(training.act_worker, "prepared", return_value=nullcontext()))
        self.enterContext(patch.object(training.act_worker, "run_population", run))
        self.assertTrue(job.request(0, 0, fresh=True, generations=1))
        job.runs.worker.join(20)
        self.assertEqual(job.status, "completed")
        restored = training.ActTraining(Runs(folder), ("root",))
        self.assertEqual(job.view(), restored.view())
        with closing(sqlite3.connect(job.store.path)) as db:
            model, = db.execute("SELECT model FROM champions WHERE gen=1").fetchone()
        self.assertEqual(model, training.act_worker.pack_policy(restored.population[0]))
        self.assertEqual(model, training.act_worker.pack_policy(training.act_policy.policy(job.run_id * 25 + 4)))

        with self.assertRaises(ValueError):
            job.store.save(job.run_id, 2, batch(20002), job.population[0], job.population[:-1], diversity=0.5)
        self.assertEqual(training.ActTraining(Runs(folder), ("root",)).view(), restored.view())

        # Fail after the champion insert, not before the transaction.
        with patch.object(training.act_worker, "pack_policy", side_effect=[model, OSError("full disk")]):
            with self.assertRaises(OSError):
                job.store.save(job.run_id, 2, batch(20002), job.population[0], job.population, diversity=0.5)
        self.assertEqual(training.ActTraining(Runs(folder), ("root",)).view(), restored.view())
        with closing(sqlite3.connect(job.store.path)) as db, db:
            db.execute("UPDATE champions SET cases = '[]'")
        with self.assertRaises(ValueError):
            job.store.load()


class DashboardTests(TestCase):
    # Reuse the loopback fixture without inheriting every dashboard regression test.
    setUp = test_dashboard.DashboardTests.setUp
    start_server = test_dashboard.DashboardTests.start_server
    restart = test_dashboard.DashboardTests.restart
    request = test_dashboard.DashboardTests.request
    post = test_dashboard.DashboardTests.post
    wait_for_worker = test_dashboard.DashboardTests.wait_for_worker

    def test_campaign_uses_selected_checkpoint_and_shared_job_slot(self):
        path = "/api/campaign"
        params = dict(run_id=7, generation=1, fresh_draw=False)
        self.assertEqual(self.post(json.dumps(params), path)[0], 404)
        self.restart((Path("fake"),))
        job = self.server.benchmarks.act
        job.run_id = 7
        job.history = [training.evaluate(7, i, batch(20000 + i))[1] for i in (1, 2)]
        job.batches = [batch(20001), batch(20002)]
        before = job.view()
        self.assertEqual(self.post(json.dumps(params), path, Origin="null")[0], 403)
        for invalid in ({"generation": True}, {"fresh_draw": 1}, {"root": "other"}, {"draw": 0}):
            self.assertEqual(self.post(json.dumps(params | invalid), path)[0], 400)
        for stale in ({"run_id": 8}, {"generation": 3}):
            self.assertEqual(self.post(json.dumps(params | stale), path)[0], 409)
        self.assertIsNone(self.server.runs.worker)
        load = self.enterContext(patch("src.campaign.load_champion", return_value=(None, dict(run_id=7, network=4))))
        self.enterContext(patch("src.campaign.prepared", side_effect=lambda root: nullcontext()))
        release = Event()

        def trial(runtime, model, info, seed, draw):
            release.wait(5)
            return dict(seed=seed, draw=draw)

        with patch("src.campaign.evaluate", trial):
            self.assertEqual(self.post(json.dumps(params), path)[0], 201)
            self.assertEqual(self.post(json.dumps(params), path)[0], 409)
            self.assertEqual(self.post("{}", "/api/benchmarks")[0], 409)
            release.set()
            self.wait_for_worker()
        load.assert_called_once_with(self.directory, 1)
        result = self.request("/api/benchmarks")[1]["evaluation"]
        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["results"], [dict(seed=s, draw=20001) for s in training.SEEDS])
        with patch("src.benchmark.secrets.randbelow", return_value=55), self.assertLogs("src.benchmark"), \
                patch("src.campaign.evaluate", side_effect=RuntimeError("private")):
            self.assertEqual(self.post(json.dumps(params | {"fresh_draw": True}), path)[0], 201)
            self.wait_for_worker()
        result = self.request("/api/benchmarks")[1]["evaluation"]
        self.assertEqual((result["status"], result["results"], result["draw"]), ("failed", [], 55))
        self.assertNotIn("private", str(result))
        self.assertEqual(job.view(), before)
        self.assertFalse(job.store.path.exists())

    def test_failed_trial_and_save_report_stage_without_exposing_exception(self):
        self.restart((Path("fake"),))
        self.enterContext(patch.object(training.act_worker, "prepared", return_value=nullcontext()))
        job = self.server.benchmarks.act

        attempted = []

        def fail(runtime, models, draw, progress, cancelled, *, seeds):
            attempted.extend(seeds)
            progress(1, 50, batch(draw, seeds=seeds)[0])
            raise training.act_worker.TrialFailure(seeds[0], draw, 3) from RuntimeError("private path")

        for runner, expected in [(fail, "network #03"), (run, "checkpoint")]:
            with self.subTest(expected=expected), self.assertLogs(training.LOG), \
                    patch.object(training.act_worker, "run_population", runner), \
                    patch.object(job.store, "save", side_effect=OSError("private path")) as save:
                self.assertTrue(job.request(0, 0, fresh=True, generations=1))
                self.wait_for_worker()
                view = self.request("/api/benchmarks")[1]["act"]
                self.assertEqual((view["status"], view["generation"], view["history"]), ("failed", 0, []))
                self.assertIn(expected, view["error"])
                self.assertIn("Generation 1", view["error"])
                self.assertNotIn("private path", view["error"])
                if runner is fail:
                    save.assert_not_called()
                    self.assertIn(attempted[0], view["error"])
                    self.assertIn("20001", view["error"])
                else:
                    save.assert_called_once()

    def test_experiment_flags_are_boolean_and_fresh_only(self):
        self.restart((Path("fake"),))
        job = self.server.benchmarks.act
        path = "/api/act-training"
        params = dict(generation=0, run_id=0, fresh=True, generations=25, adaptive=True, embeddings=True)
        with patch.object(training, "Thread") as worker:
            for invalid in (dict(adaptive=1), dict(embeddings="yes"), dict(fresh=False), dict(schedule=[10])):
                self.assertEqual(self.post(json.dumps(params | invalid), path)[0], 400)
            self.assertEqual(self.post(json.dumps(dict(generation=0, run_id=0, adaptive=False)),
                                       path + "/cancel")[0], 400)
            worker.assert_not_called()
            self.assertEqual(self.post(json.dumps(params), path)[0], 201)
            worker.return_value.start.assert_called_once()
            self.assertTrue(job.adaptive and job.embeddings)
            job._finish("cancelled", None)
            self.assertEqual((job.run_id, job.adaptive, job.embeddings), (0, False, False))

    def test_species_sizes_are_fresh_only_and_rollback_restores_legacy_mode(self):
        self.restart((Path("fake"),))
        job = self.server.benchmarks.act
        path = "/api/act-training"
        params = dict(generation=0, run_id=0, fresh=True, generations=25)
        with patch.object(training, "Thread") as worker:
            for bad in (None, 0, True, 25.0, "50", 49, 101):
                self.assertEqual(self.post(json.dumps(dict(params, population_size=bad)), path)[0], 400)
            self.assertEqual(self.post(json.dumps(dict(params, fresh=False, population_size=50)), path)[0], 400)
            worker.assert_not_called()
            for size in (25, 50, 100):
                self.assertEqual(self.post(json.dumps(dict(params, population_size=size)), path)[0], 201)
                view = job.view()
                self.assertEqual((view["networks"], view["total"], view["species_enabled"]), (size, 2 * size, True))
                job._finish("cancelled", None)
                self.assertEqual((job.view()["networks"], job.view()["species_enabled"]), (25, False))
                self.server.runs.worker = None

    def test_hybrid_api_is_a_fresh_v4_campaign_setting_only(self):
        self.restart((Path("fake"),))
        job = self.server.benchmarks.act
        path = "/api/act-training"
        params = dict(generation=0, run_id=0, fresh=True, generations=2, population_size=25,
                      embeddings=True, reward_curriculum=True, hybrid=True)
        with patch.object(training, "Thread") as worker:
            for invalid in (dict(hybrid=1), dict(hybrid="yes"), dict(reward_curriculum=False),
                            dict(embeddings=False), dict(learning_rate=0.1)):
                self.assertEqual(self.post(json.dumps(params | invalid), path)[0], 400)
            for endpoint, body in ((path, dict(fresh=False, generations=1)), (path + "/cancel", {})):
                self.assertEqual(self.post(json.dumps(dict(body, generation=0, run_id=0, hybrid=False)),
                                           endpoint)[0], 400)
            worker.assert_not_called()
            self.assertEqual(self.post(json.dumps(params), path)[0], 201)
            worker.return_value.start.assert_called_once()
            self.assertTrue(job.view()["hybrid"])
            job._finish("cancelled", None)
            self.assertFalse(job.view()["hybrid"])

    def test_continue_for_400_keeps_the_resumable_population(self):
        self.restart((Path("fake"),))
        job = self.server.benchmarks.act
        job.run_id = 7
        population = job.population = [object()] * training.SIZE
        job.batches = [[] for _ in range(399)]
        params = dict(generation=399, run_id=7, fresh=False, generations=400)
        with patch.object(training, "Thread"):
            self.assertEqual(self.post(json.dumps(params), "/api/act-training")[0], 201)
            self.assertEqual((job.generation, job.target), (399, 799))
            self.assertIs(job.population, population)

    def test_continue_past_100_and_inspect_the_last_generation(self):
        self.restart((Path("fake"),))
        job = self.server.benchmarks.act
        job.run_id = 7
        job.population = [object()] * training.SIZE
        job.history = [dict(generation=n) for n in range(1, 101)]
        job.batches = [[] for _ in job.history]
        path = "/api/act-training"
        params = dict(generation=100, run_id=7, fresh=False, generations=900)
        with patch.object(training, "Thread") as worker:
            self.assertEqual(self.post(json.dumps(params | {"generations": 901}), path)[0], 400)
            worker.assert_not_called()
            self.assertEqual(self.post(json.dumps(params), path)[0], 201)
            worker.return_value.start.assert_called_once()
            self.assertEqual(job.target, 1000)
        job.history.extend(dict(generation=n) for n in range(101, 1001))
        job.batches.extend([[] for _ in range(900)])
        job.batches[100] = batch(20101)
        job.batches[-1] = batch(21000)
        job.live = None
        job.status = "completed"
        self.server.runs.worker = None
        for n in (101, 1000):
            status, result = self.request(f"/api/benchmarks?act_generation={n}")
            self.assertEqual(status, 200)
            self.assertEqual(result["act"]["limit"], 1000)
            self.assertEqual(result["act"]["detail"]["cases"], job.batches[n - 1])
        for value in ("1001", "01", "-2", "0", "1.5", "9" * 5000):
            self.assertEqual(self.request("/api/benchmarks?act_generation=" + value)[0], 400)
        self.assertEqual(self.request("/api/benchmarks?generation=101")[0], 400)
        self.assertEqual(self.post(json.dumps(params | {"generation": 1000, "generations": 1}), path)[0], 400)
        self.assertEqual(job.generation, 1000)

    def test_act_start_exclusion_cancel_and_resume(self):
        path = "/api/act-training"
        params = dict(generation=0, run_id=0, fresh=True, generations=2)
        self.assertEqual(self.post(json.dumps(params), path)[0], 404)
        self.restart((Path("fake"),))
        self.enterContext(patch.object(training.act_worker, "prepared", return_value=nullcontext()))

        def view(suffix=""):
            return self.request("/api/benchmarks" + suffix)[1]["act"]

        ready = Event()

        def pause(runtime, models, draw, progress, cancelled, *, seeds):
            if draw == 20001:
                return run(runtime, models, draw, progress, cancelled, seeds=seeds)
            progress(1, 50, batch(draw, seeds=seeds)[0])
            ready.set()
            cancelled.wait(10)
            raise InterruptedError

        with patch.object(training.act_worker, "run_population", pause):
            for bad in ({"fresh": 1}, {"generations": True}, {"generations": 1001}, {"seed": "foo"}):
                self.assertEqual(self.post(json.dumps(params | bad), path)[0], 400)
            self.assertEqual(self.post(json.dumps(params), path)[0], 201)
            self.assertTrue(ready.wait(10))
            live = view()
            self.assertEqual((live["generation"], live["done"]), (1, 1))
            self.assertEqual(live["upcoming"], live["seeds"])
            self.assertEqual(live["seeds"], list(training.seed_pair(live["run_id"], 2)))
            self.assertEqual(view("?act_generation=1")["upcoming"], live["seeds"])
            self.assertFalse(live["detail"]["complete"])
            self.assertEqual(len(view("?act_generation=1")["detail"]["cases"]), 50)
            self.assertEqual(self.post("{}", "/api/benchmarks")[0], 409)
            self.assertEqual(self.post('{"generation":0}', "/api/training")[0], 409)
            current = dict(generation=1, run_id=live["run_id"])
            self.assertEqual(self.post(json.dumps(current), path + "/cancel")[0], 201)
            self.wait_for_worker()
        self.assertEqual(view()["status"], "cancelled")
        self.restart((Path("fake"),))
        self.assertEqual(view()["history"], live["history"])
        with patch.object(training.act_worker, "run_population", run):
            self.assertEqual(self.post(json.dumps(params), path)[0], 409)
            self.assertEqual(self.post(json.dumps(current | dict(generations=1, fresh=False)), path)[0], 201)
            self.wait_for_worker()
        self.assertEqual(view()["generation"], 2)
        self.assertEqual(len(view()["history"]), 2)
        self.assertFalse((self.directory / "linked-training.bin").exists())
        with patch.object(training.act_worker, "run_population", return_value=[]), self.assertLogs(training.LOG):
            self.assertEqual(self.post(json.dumps(params | current | {"generation": 2}), path)[0], 201)
            self.wait_for_worker()
        self.assertEqual(view()["status"], "failed")
        self.assertEqual(view()["run_id"], current["run_id"])
        self.assertEqual(view()["generation"], 2)
