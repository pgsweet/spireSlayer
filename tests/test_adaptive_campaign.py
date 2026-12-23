"""Isolated checks for changing campaign widths, saved experiment settings and frozen policies."""

from contextlib import closing
from hashlib import sha256
from itertools import product
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from src import act_training as training, act_worker as worker
from src.dashboard import Runs
from src.frozen_champion import load_champion
from src.training import act_genetics, act_policy
from tests.test_act_speed import campaign_case


def matrix(seeds, draw):
    return [campaign_case(seed, draw, i, track=True) for seed, i in product(seeds, range(training.SIZE))]


class AdaptiveCampaignTests(TestCase):
    def test_archive_schedule_balances_three_map_batches_and_preserves_legacy(self):
        batches = [training.generation_seeds(9, n, True, archive=True) for n in range(1, 1001)]
        self.assertEqual(list(map(len, batches)), [2]*100 + [3]*150 + [5]*150 + [10]*600)
        self.assertEqual(sum(map(len, batches[:500])) * 50, 120000)
        for n, seeds in enumerate(batches, 1):
            self.assertEqual(len(seeds), len(set(seeds)))
            self.assertTrue(set(seeds) <= set(worker.TRAINING_POOL))
            self.assertEqual(seeds, training.generation_seeds(9, n, True, archive=True))
        for start in range(100, 240, 20):
            self.assertCountEqual([s for batch in batches[start:start+20] for s in batch],
                                  list(worker.TRAINING_POOL) * 3)
        self.assertEqual(len(training.generation_seeds(9, 101, True)), 5)
        self.assertEqual(len(training.generation_seeds(9, 601, True, archive=True)), 10)
        self.assertEqual(training.generation_seeds(9, 601, False, archive=True), training.seed_pair(9, 601))

    def test_rotation_covers_all_maps_and_preserves_every_original_pair(self):
        count = 0
        start = 1
        for end, width in training.SCHEDULE:
            for first in range(start, end + 1, 20 // width):
                block = []
                for n in range(first, first + 20 // width):
                    seeds = training.generation_seeds(9, n, True)
                    self.assertEqual(len(seeds), width)
                    self.assertEqual(seeds, training.generation_seeds(9, n, True))
                    self.assertEqual(training.seed_pair(9, n), training.generation_seeds(9, n))
                    if n <= 100:
                        self.assertEqual(seeds, training.seed_pair(9, n))
                    block.extend(seeds)
                    count += width * training.SIZE
                self.assertCountEqual(block, worker.TRAINING_POOL)
                self.assertTrue(set(block).isdisjoint(worker.HOLDOUTS))
            start = end + 1
        self.assertEqual(count, 305000)

    def test_larger_matrices_do_not_inflate_records_or_depth(self):
        history = []
        for n, width in [(1, 2), (2, 5), (3, 10), (4, 20)]:
            seeds = worker.TRAINING_POOL[:width]
            cases = matrix(seeds, 20000 + n)
            scores, best = training.evaluate(9, n, cases, seeds=seeds)
            self.assertEqual(scores, [(0, 30 * width)] * training.SIZE)
            self.assertEqual((best["avg_row"], best["survival"]), (1, 0))
            self.assertEqual(act_genetics.comparable_score(best), (0, 600))
            history.append(best)
            self.assertEqual(act_genetics.schedule(history), (1.0, n - 1))
            for bad in (cases[:-1], [*cases[1:], cases[1]], [*cases[1:], dict(cases[0], draw=21000 + n)]):
                with self.assertRaises(ValueError):
                    training.evaluate(9, n, bad, seeds=seeds)
        history[0]["clears"], history[-1]["clears"] = 1, 9
        self.assertEqual(act_genetics.schedule(history), (1.0, 3))
        history[-1]["clears"] += 2
        self.assertEqual(act_genetics.schedule(history), (0.8, 0))

    def test_retry_at_boundary_reuses_population_and_discards_incomplete_matrix(self):
        folder = Path(self.enterContext(TemporaryDirectory()))
        job = training.ActTraining(Runs(folder), (None,))
        job.run_id, job.target, job.adaptive, job.live = 9, 101, True, []
        old = matrix(training.seed_pair(9, 100), 20100)
        job.batches = [old] * 100
        job.history = [dict(generation=n, cases=old[:1] + old[25:26], fitness=60, clears=0)
                       for n in range(1, 101)]
        attempts = []

        def simulate(lanes, parents, draw, progress, cancelled, *, seeds):
            attempts.append((id(parents), draw, seeds))
            for i, case in enumerate(matrix(seeds, draw), 1):
                progress(i, 125, case)
                if i == 4:
                    view = job.view(100)
                    self.assertEqual((len(view["seeds"]), view["done"], view["total"]), (2, 4, 125))
                    if len(attempts) == 1:
                        raise worker.TrialFailure(seeds[0], draw, 0)

        with patch.object(worker, "run_population", simulate), patch.object(job.store, "save") as write, \
                self.assertLogs(training.LOG):
            job._generation(worker._Lanes(None, 1, campaign=True))
        self.assertEqual(attempts, [(attempts[0][0], draw, training.generation_seeds(9, 101, True))
                                    for draw in (20101, 21101)])
        write.assert_called_once()
        self.assertEqual({c["draw"] for c in job.batches[-1]}, {21101})
        self.assertEqual(job.view()["metrics"]["trials"], 125)
        self.assertEqual(job.history[-1]["stagnation"], 100)
        self.assertEqual(job.history[-1]["retries"], 1)

    def test_versioned_reload_frozen_read_and_tamper_detection(self):
        for flags in product((True, False), repeat=2):
            spec = training.campaign_spec(*flags)
            self.assertEqual(training.campaign_options(training._json(spec)), flags)
            previous = dict(spec, host=training.PRE_COMPACT_CAMPAIGN)
            self.assertEqual(training.campaign_options(training._json(previous)), flags)
            with self.assertRaises(ValueError):
                training.campaign_options(training._json(dict(spec, host="other")))
        with self.assertRaises(ValueError):
            training.campaign_options(training._json(training.POOL_SPEC))
        folder = Path(self.enterContext(TemporaryDirectory()))
        job = training.ActTraining(Runs(folder), (None,))
        job.run_id = job.target = 1
        job.adaptive = job.embeddings = True

        def simulate(lanes, parents, draw, progress, cancelled, *, seeds):
            for i, c in enumerate(matrix(seeds, draw), 1):
                progress(i, 50, c)

        with patch.object(worker, "run_population", simulate):
            job._generation(None)
        restored = training.ActTraining(Runs(folder), (None,))
        self.assertEqual(restored.history, job.history)
        self.assertTrue(restored.adaptive and restored.embeddings)
        self.assertEqual(restored.view()["metrics"]["relics"], [dict(model_id="R", acts=50, clears=0)])
        champion, info = load_champion(folder)
        self.assertEqual(worker.pack_policy(champion), worker.pack_policy(restored.population[0]))
        self.assertEqual(act_policy.version(champion), act_policy.EMBEDDING_VERSION)
        self.assertEqual(info["cases"], restored.history[-1]["cases"])
        with closing(sqlite3.connect(job.store.path)) as db:
            # Same first 100 maps, but removing the schedule must still invalidate the digest-bound record.
            with db:
                db.execute("UPDATE active SET spec=?", (training._json(training.campaign_spec(False, True)),))
            with self.assertRaises(ValueError):
                load_champion(folder)
            with self.assertRaises(ValueError):
                job.store.load()
            old = worker.pack_policy(act_policy.policy(2))
            with db:
                db.execute("UPDATE active SET spec=?", (training._json(training.campaign_spec(True, True)),))
                db.execute("UPDATE population SET model=?,digest=? WHERE slot=24", (old, sha256(old).digest()))
            with self.assertRaises(ValueError):
                job.store.load()

    def test_transport_rejects_version_mismatch_before_play(self):
        data = worker.pack_policy(act_policy.policy(9, embeddings=True))
        for wrong in (act_policy.VERSION, True, 3.0, 4):
            with self.assertRaises(ValueError):
                worker._trial(self.fail, None, [training.SEEDS[0], 42, 1, wrong, sha256(data).hexdigest(), data])
