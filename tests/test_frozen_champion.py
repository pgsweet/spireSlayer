"""Frozen selection from synthetic Act 1 checkpoint rows, without a population."""

from contextlib import closing
from hashlib import sha256
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from src import act_training as training, act_worker
from src.frozen_champion import load_champion
from src.training.act_reward import fitness
from tests.test_act_training import batch


class FrozenChampionTests(TestCase):
    def setUp(self):
        self.directory = Path(self.enterContext(TemporaryDirectory(prefix="act # ")))
        self.path = training.Checkpoints(self.directory).path
        self.db = self.enterContext(closing(sqlite3.connect(self.path)))
        self.db.execute("CREATE TABLE active (id INTEGER PRIMARY KEY, run INTEGER, gen INTEGER, spec TEXT)")
        self.db.execute("CREATE TABLE champions (run INTEGER, gen INTEGER, cases TEXT, model BLOB, "
                        "digest BLOB, PRIMARY KEY(run,gen))")

    def save(self, gen, cases, *, run=7, spec=training.SPEC, legacy=False):
        model = act_worker.pack_policy(training.act_policy.policy(run * 100 + gen))
        raw = training._json(cases if legacy else dict(cases=cases, diversity=0.25))
        digest = sha256(raw.encode() + model).digest()
        with self.db:
            self.db.execute("INSERT INTO champions VALUES (?,?,?,?,?)", (run, gen, raw, model, digest))
            self.db.execute("INSERT OR REPLACE INTO active VALUES (1,?,?,?)", (run, gen, training._json(spec)))
        return model

    def test_best_active_by_clears_fitness_then_latest_with_one_model_read(self):
        inactive = batch(20001)
        inactive[4].update(points=10)
        inactive[4]["fitness"] = fitness(inactive[4])
        self.save(1, inactive, run=8)
        for gen, points in enumerate((6, 6, 4), 1):
            cases = batch(20000 + gen, winner=5)
            cases[5].update(points=points)
            cases[5]["fitness"] = fitness(cases[5])
            model = self.save(gen, cases)
            if gen == 2:
                expected = model
        losses = batch(20004, winner=None)
        losses[0].update(points=150)
        losses[0]["fitness"] = fitness(losses[0])
        self.save(4, losses)

        model_reads = []
        connect = sqlite3.connect

        def observe(database, **kwargs):
            self.assertTrue(kwargs["uri"])
            self.assertIn("mode=ro", database)
            db = connect(database, **kwargs)

            def track(cursor, row):
                model_reads.extend(name for name, *_ in cursor.description if name == "model")
                return row

            db.row_factory = track
            return db

        before = sha256(self.path.read_bytes()).digest()
        with patch("sqlite3.connect", observe):
            policy, info = load_champion(self.directory)
        self.assertEqual(sha256(self.path.read_bytes()).digest(), before)
        self.assertEqual(model_reads, ["model"])
        self.assertEqual(act_worker.pack_policy(policy), expected)
        self.assertEqual((info["run_id"], info["generation"], info["network"]), (7, 2, 5))
        self.assertEqual((info["clears"], info["fitness"]), (1, 4110))

    def test_explicit_generation_preserves_seeded_tie_and_both_full_trials(self):
        cases = batch(20001, winner=None)
        for index, case in enumerate(cases):
            case.update(points=1, trace_sha256=f"{index:064x}")
            case["fitness"] = fitness(case)
        _, winner = training.evaluate(7, 1, cases)
        expected = self.save(1, cases[::-1])
        self.save(2, batch(20002))
        policy, info = load_champion(self.directory, 1)
        self.assertEqual(act_worker.pack_policy(policy), expected)
        self.assertEqual(info["network"], winner["network"])
        self.assertEqual(info["cases"], winner["cases"])

    def test_missing_database_is_not_created(self):
        empty = self.directory / "empty"
        empty.mkdir()
        with self.assertRaises(FileNotFoundError):
            load_champion(empty)
        self.assertEqual(list(empty.iterdir()), [])

    def test_only_committed_active_generations(self):
        self.save(2, batch(20002), run=8)
        self.save(1, batch(20001))
        for gen in (True, 0, -1, 1.0, "1", 2):
            with self.subTest(gen=gen), self.assertRaises(ValueError):
                load_champion(self.directory, gen)

    def test_missing_generation_invalidates_default_ranking(self):
        self.save(2, batch(20002))
        for gen in (None, 1):
            with self.subTest(gen=gen), self.assertRaises(ValueError):
                load_champion(self.directory, gen)

    def test_legacy_prefix_is_not_scored_as_fitness(self):
        legacy = batch(20001)
        for case in legacy:
            for key in ("fitness", "elites", "damage_bonus"):
                del case[key]
        self.save(1, legacy, spec=training.LEGACY_SPEC, legacy=True)
        with self.assertRaises(ValueError):
            load_champion(self.directory)
        self.save(2, batch(20002, winner=None), spec=training.SCHEMA_2_SPEC)
        _, best = load_champion(self.directory)
        self.assertEqual(best["generation"], 2)
        _, old = load_champion(self.directory, 1)
        self.assertIsNone(old["fitness"])
        self.assertEqual(old["cases"], [case for case in legacy if case["network"] == 4])

    def test_reject_unknown_spec_and_bad_digest_without_fallback(self):
        self.save(1, batch(20001))
        self.save(2, batch(20002), spec=dict(training.SPEC, host="unknown"))
        with self.assertRaises(ValueError):
            load_champion(self.directory)
        with self.db:
            self.db.execute("UPDATE active SET spec=?", (training._json(training.SPEC),))
            self.db.execute("UPDATE champions SET model=zeroblob(length(model)) WHERE gen=2")
        for gen in (None, 2):
            with self.subTest(gen=gen), self.assertRaises(ValueError):
                load_champion(self.directory, gen)

    def test_valid_digest_does_not_excuse_invalid_matrix(self):
        self.save(1, batch(20001)[:-1])
        with self.assertRaises(ValueError):
            load_champion(self.directory)
