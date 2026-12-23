"""Campaign retention and rollback checks using disposable, synthetic results."""

from contextlib import closing
from hashlib import sha256
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from src import act_training as training, act_worker
from src.dashboard import Runs
from src.frozen_champion import WeightsEvicted, load_champion
from src.training import act_policy, champion_archive
from tests.test_species_campaign import simulate


class ArchiveTests(TestCase):
    def test_common_rates_and_duplicate_parents(self):
        def row(gen, identity, width, clears, score):
            return dict(generation=gen, _model_hash=identity, cases=[None] * width,
                        clears=clears, fitness=score)

        rows = [row(1, "a", 2, 1, 100), row(2, "b", 10, 3, 900),
                row(3, "a", 2, 0, 10), row(4, "c", 2, 1, 100)]
        self.assertEqual([r["generation"] for r in champion_archive.top(rows)], [4, 1, 2])
        self.assertEqual(champion_archive.top([]), [])

    def test_legacy_migration_evicts_only_surplus_weights_atomically(self):
        folder = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.object(act_worker, "run_population", simulate))
        job = training.ActTraining(Runs(folder), (None,))
        job.run_id, job.target, job.species_size = 17, 12, 25
        for n in range(1, 11):
            if n > 1:
                job.population[-1] = act_policy.policy(100 + n)
            job._generation(None)
        with closing(sqlite3.connect(job.store.path)) as db:
            def retained():
                return [n for n, in db.execute("SELECT gen FROM champions WHERE model IS NOT NULL ORDER BY gen")]

            # Same ten full parents in the pre-retention schema.
            old = dict(training.CAMPAIGN_SPEC, schema=8, networks=25, genetics="species-v1")
            with db:
                db.execute("UPDATE active SET spec=?", (training._json(old),))
            job = training.ActTraining(Runs(folder), (None,))
            job.target = 12
            self.assertEqual(retained(), list(range(1, 11)))
            job.population[-1] = act_policy.policy(111)
            with patch.object(training, "_packed_child", side_effect=ValueError("failed save")):
                with self.assertRaises(training.CheckpointFailure):
                    job._generation(None)
            self.assertEqual(retained(), list(range(1, 11)))
            self.assertEqual(job.store.load()[3], job.history)
            job._generation(None)
            self.assertEqual(retained(), list(range(2, 12)))
            self.assertFalse(job.history[0]["weights_saved"])
            self.assertNotIn("_model_hash", job.view()["history"][0])
            self.assertEqual(len(job.view(1)["detail"]["cases"]), 50)
            self.assertEqual(job.store.load()[3], job.history)
            raw, model, digest = db.execute("SELECT cases,model,digest FROM champions WHERE gen=1").fetchone()
            self.assertIsNone(model)
            self.assertEqual(champion_archive.verify(raw, model, digest), job.history[0]["_model_hash"])
            # An unchanged parent earns one slot even across multiple generations.
            job.population[-1] = job.population[0]
            job._generation(None)
            self.assertEqual(retained(), [*range(2, 11), 12])
            self.assertEqual(job.store.load()[3], job.history)
            with self.assertRaises(WeightsEvicted):
                load_champion(folder, 1)

            # A low-scoring latest champion can still be assessed via the
            # verified copy in population slot zero, without an eleventh blob.
            def lower(runtime, parents, draw, progress, cancelled, *, seeds):
                def fewer_kills(i, total, case):
                    case.update(points=1, fitness=30)
                    case["acts"][0]["kills"] = 1
                    progress(i, total, case)
                simulate(runtime, parents, draw, fewer_kills, cancelled, seeds=seeds)

            with patch.object(act_worker, "run_population", lower):
                job._generation(None)
            self.assertEqual(retained(), [*range(2, 11), 12])
            self.assertFalse(job.history[-1]["weights_saved"])
            latest, info = load_champion(folder, 13)
            self.assertEqual(info["generation"], 13)
            self.assertEqual(act_worker.pack_policy(latest), act_worker.pack_policy(job.population[0]))
            self.assertEqual(job.store.load()[3], job.history)
            with db:
                db.execute("UPDATE champions SET cases=cases || ' ' WHERE gen=1")
            with self.assertRaises(ValueError):
                job.store.load()
            with db:
                db.execute("UPDATE champions SET cases=? WHERE gen=1", (raw,))
                # A valid metadata receipt still cannot replace a retained policy.
                raw, model = db.execute("SELECT cases,model FROM champions WHERE gen=2").fetchone()
                policy_hash = sha256(model).digest()
                receipt = policy_hash + sha256(raw.encode() + policy_hash).digest()
                db.execute("UPDATE champions SET model=NULL,digest=? WHERE gen=2", (receipt,))
            with self.assertRaises(ValueError):
                job.store.load()
