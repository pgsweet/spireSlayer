"""Practice is private to each parent and never supplies a scored campaign case."""

from contextlib import closing, nullcontext
from hashlib import sha256
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from threading import Event
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from src import act_training as training, act_worker as worker
from src.dashboard import Runs
from src.frozen_champion import load_champion
from src.training import act_policy, hybrid, reinforce
from tests import check_act_speed
from tests.test_act_speed import campaign_case
from tests.test_species_campaign import simulate


def parents():
    return [act_policy.policy(i, embeddings=True, shared_menu=True) for i in range(25)]


def practice(runtime, models, seed, draw, progress, cancelled):
    rows = []
    for i in range(len(models)):
        case = campaign_case(seed, draw, i, track=True)
        case["metrics"]["reward_fights"] = 1
        gradient = reinforce.Gradient()
        gradient.decisions = 1
        if draw % 2 == 0:
            gradient.values[0, -1] = 0.5
            gradient.values[1, -1] = -0.5
            if i:
                case.update(points=2, fitness=60)
                case["acts"][0]["kills"] = 2
        progress(i + 1, len(models), case)
        rows.append((case, gradient))
    return rows[::-1] if draw % 2 else rows


def score(runtime, models, draw, progress, cancelled, *, seeds):
    def report(i, total, case):
        case["metrics"]["reward_fights"] = 0
        progress(i, total, case)
    simulate(runtime, models, draw, report, cancelled, seeds=seeds)


def qualify(runtime, model, network, cancelled):
    return [campaign_case(s, training.qualification.DRAW, network, track=True)
            for s in worker.TRAINING_POOL]


def digest(model):
    return sha256(act_policy.pack(model)).digest()


class HybridTests(TestCase):
    def test_draws_are_disjoint_and_practice_uses_only_unscored_training_maps(self):
        draws = set()
        for n in range(1, training.LIMIT + 1):
            seeds = training.generation_seeds(8, n, True, archive=True)
            for retry in range(training.MAX_RETRIES + 1):
                seed, pair = hybrid.plan(8, n, seeds, retry)
                self.assertIn(seed, worker.TRAINING_POOL)
                self.assertNotIn(seed, seeds)
                self.assertEqual(seed, hybrid.plan(8, n, seeds, 0)[0])
                self.assertTrue(draws.isdisjoint(pair))
                self.assertEqual(len(set(pair)), 2)
                draws.update(pair)
        self.assertEqual(len(draws), training.LIMIT * 8)
        self.assertTrue(draws.isdisjoint(range(20000, 24001)))
        self.assertNotIn(training.qualification.DRAW, draws)
        for bad in (worker.TRAINING_POOL, worker.HOLDOUTS, (), ("bad",)):
            with self.assertRaises(ValueError):
                hybrid.plan(8, 1, bad, 0)

    def test_failed_second_draw_restarts_the_pair_and_never_changes_source(self):
        models = parents()
        before = list(map(digest, models))
        seeds = training.seed_pair(9, 1)
        calls, updates = [], []
        def run(runtime, parents, seed, draw, progress, cancelled):
            calls.append(draw)
            if len(calls) == 2:
                raise worker.TrialFailure(seed, draw, 4)
            return practice(runtime, parents, seed, draw, progress, cancelled)

        with patch.object(worker, "run_practice", run), self.assertLogs(hybrid.LOG, "WARNING"):
            children, summary = hybrid.learn(worker._Lanes(None, 1, campaign=True), models, 9, 1,
                                             seeds, Event(), updates.append)
        self.assertEqual(len(set(calls)), 4)
        self.assertEqual(summary["draws"], calls[2:])
        self.assertEqual((summary["retry"], summary["updated"]), (1, 24))
        self.assertEqual(updates[-1], dict(generation=1, done=50, total=50, retry=1))
        self.assertIn(dict(generation=1, done=0, total=50, retry=1), updates)
        self.assertEqual(before, list(map(digest, models)))
        self.assertEqual(before[0], digest(children[0]))
        self.assertFalse(np.shares_memory(models[0]._w2, children[0]._w2))
        self.assertGreater(children[1]._b2[0], models[1]._b2[0])

    def test_incomplete_or_invalid_pair_never_reaches_update(self):
        models = parents()
        def run(*args):
            rows = practice(*args)
            if args[3] % 2:
                corrupt(rows)
            return rows
        with patch.object(worker, "run_practice", run), patch.object(reinforce, "adapt") as adapt:
            for corrupt in (lambda rows: rows.pop(), lambda rows: rows.__setitem__(0, rows[1]),
                            lambda rows: rows[0][0].update(fitness=5000),
                            lambda rows: rows[0][0].update(seed=worker.HOLDOUTS[0]),
                            lambda rows: rows[0][1].values.fill(np.nan)):
                with self.assertRaises(ValueError):
                    hybrid.learn(None, models, 9, 1, training.seed_pair(9, 1), Event(), lambda _: None)
            adapt.assert_not_called()

    def test_cancelling_practice_before_first_save_restores_existing_job(self):
        folder = Path(self.enterContext(TemporaryDirectory()))
        job = training.ActTraining(Runs(folder), (None,))
        job.run_id = 37
        old = job.view()
        seen = []

        def cancel(runtime, models, seed, draw, progress, cancelled):
            progress(1, len(models), None)
            seen.append(job.view())
            cancelled.set()
            progress(2, len(models), None)
            self.fail("Expected the practice callback to stop")

        with (patch.object(worker, "prepared", return_value=nullcontext(None)),
              patch.object(worker, "run_practice", cancel),
              patch.object(worker, "run_population") as scoring):
            job.request(0, 37, generations=1, fresh=True, population_size=25,
                        embeddings=True, reward_curriculum=True, hybrid=True)
            job.runs.worker.join(30)
            scoring.assert_not_called()
        self.assertEqual(job.status, "cancelled")
        self.assertEqual(seen[0]["done"], 0)
        self.assertEqual(seen[0]["practice"]["done"], 1)
        self.assertEqual(seen[0]["detail"]["cases"], [])
        self.assertEqual(job.view(), dict(old, status="cancelled"))
        self.assertFalse(job.store.path.exists())

    def test_scoring_retry_keeps_the_same_learned_weights_without_more_practice(self):
        folder = Path(self.enterContext(TemporaryDirectory()))
        job = training.ActTraining(Runs(folder), (None,))
        runtime = worker._Lanes(None, 1, campaign=True)
        attempts = []

        def evaluate(runtime, models, draw, progress, cancelled, *, seeds):
            attempts.append((draw, seeds, list(map(digest, models))))
            if len(attempts) == 1:
                progress(1, len(models) * len(seeds), campaign_case(seeds[0], draw, 0, track=True))
                raise worker.TrialFailure(seeds[0], draw, 1)
            score(runtime, models, draw, progress, cancelled, seeds=seeds)

        with (patch.object(worker, "prepared", return_value=nullcontext(runtime)),
              patch.object(worker, "run_practice", side_effect=practice) as practice_calls,
              patch.object(worker, "run_population", evaluate),
              patch.object(training.qualification, "evaluate", qualify),
              self.assertLogs(training.LOG, "WARNING")):
            job.request(0, 0, generations=1, fresh=True, population_size=25,
                        embeddings=True, reward_curriculum=True, hybrid=True)
            job.runs.worker.join(40)
        self.assertEqual(job.status, "completed", job.error)
        self.assertEqual(practice_calls.call_count, 2)
        self.assertEqual([row[0] for row in attempts], [20001, 21001])
        self.assertEqual(attempts[0][1:], attempts[1][1:])
        restored = training.ActTraining(Runs(folder), (None,))
        self.assertEqual(restored.history[0]["retries"], 1)
        self.assertEqual(restored.history[0]["practice"]["retry"], 0)
        self.assertEqual({c["draw"] for c in restored.batches[0]}, {21001})

    def test_replaying_a_hybrid_snapshot_repeats_practice_from_the_original_weights(self):
        models = parents()
        before = list(map(digest, models))
        scored = []

        def panel(runtime, frozen, draw, progress, cancelled, *, seeds):
            scored.append(list(map(digest, frozen)))
            return [campaign_case(s, draw, i, track=True) for s in seeds for i in range(len(frozen))]

        with (patch.object(check_act_speed, "snapshot", return_value=(7, 1, models, True, True, (), True)),
              patch.object(worker, "prepared", return_value=nullcontext(None)),
              patch.object(worker, "run_practice", practice),
              patch.object(worker, "run_population", panel), patch("builtins.print")):
            check_act_speed.replay_next(None, None, 2, None)
        self.assertNotEqual(before, scored[0])
        self.assertEqual(scored[0], scored[1])
        self.assertEqual(before, list(map(digest, models)))

    def test_scoring_qualification_and_reload_use_adapted_parent_only(self):
        folder = Path(self.enterContext(TemporaryDirectory()))
        job = training.ActTraining(Runs(folder), (None,))
        self.enterContext(patch.object(worker, "prepared", return_value=nullcontext(None)))
        self.enterContext(patch.object(worker, "run_practice", practice))
        scored, qualified = [], []
        def evaluate(runtime, models, *args, **kwargs):
            scored.append(digest(models[24]))
            score(runtime, models, *args, **kwargs)
        def panel(runtime, model, network, cancelled):
            qualified.append(digest(model))
            return qualify(runtime, model, network, cancelled)
        self.enterContext(patch.object(worker, "run_population", evaluate))
        self.enterContext(patch.object(training.qualification, "evaluate", panel))
        for flags in [dict(embeddings=True, hybrid=True), dict(embeddings=True, reward_curriculum=True, hybrid=1)]:
            with self.assertRaises(ValueError):
                job.request(0, 0, generations=1, fresh=True, population_size=25, **flags)
        run = job.request(0, 0, generations=1, fresh=True, population_size=25, embeddings=True,
                          reward_curriculum=True, hybrid=True)
        job.runs.worker.join(40)
        self.assertEqual(job.status, "completed", job.error)
        self.assertEqual(scored, qualified)
        parent = act_policy.policy(run * 25 + 24, embeddings=True, shared_menu=True)
        self.assertNotEqual(digest(parent), scored[0])
        self.assertEqual(digest(load_champion(folder)[0]), scored[0])
        view = job.view()
        self.assertTrue(view["hybrid"])
        self.assertIsNone(view["practice"])
        self.assertEqual(view["metrics"]["reward_fights"], 0)
        self.assertEqual(view["done"], 50)
        self.assertEqual(view["history"][0]["practice"]["updated"], 24)
        self.assertEqual(view["history"][0]["fitness"], 120)
        self.assertEqual(check_act_speed.snapshot(folder, include_archive=True)[-2:], ((), True))
        job._publish_measurement(dict(generation=1))
        self.assertEqual(job.measurements[0]["trials"], 100)
        resumed = training.ActTraining(Runs(folder), (None,))
        self.assertEqual(view, resumed.view())
        before = list(map(digest, resumed.population))
        with patch.object(resumed.store, "save", side_effect=sqlite3.OperationalError):
            with self.assertRaises(training.CheckpointFailure):
                resumed._generation(None)
        self.assertEqual(resumed.generation, 1)
        self.assertEqual(before, list(map(digest, resumed.population)))
        self.assertEqual(resumed.request(1, run, generations=1), run)
        resumed.runs.worker.join(40)
        self.assertEqual(resumed.status, "completed", resumed.error)
        self.assertEqual(scored[1], scored[2])
        self.assertEqual(resumed.view(), training.ActTraining(Runs(folder), (None,)).view())
        with closing(sqlite3.connect(job.store.path)) as db, db:
            spec = json.loads(db.execute("SELECT spec FROM active").fetchone()[0])
            self.assertEqual(spec["schema"], 13)
            spec["schema"] = 12
            del spec["learning"]
            db.execute("UPDATE active SET spec=?", (training._json(spec),))
        with self.assertRaises(ValueError):
            job.store.load()
        with self.assertRaises(ValueError):
            check_act_speed.snapshot(folder, include_archive=True)
