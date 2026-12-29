"""Isolated V10 weighted replay persistence, transfer and compatibility checks."""

from contextlib import closing
from hashlib import sha256
import json
import sqlite3
from unittest import TestCase
from unittest.mock import patch

from src import ppo_archive, ppo_checkpoint as store
from src.training import act_policy, ppo
from tests import test_v10_checkpoint


class WeightedCheckpointTests(TestCase):
    setUp = test_v10_checkpoint.V10CheckpointTests.setUp
    save = test_v10_checkpoint.V10CheckpointTests.save
    counts = test_v10_checkpoint.V10CheckpointTests.counts
    assess = test_v10_checkpoint.V10CheckpointTests.assess
    spec = test_v10_checkpoint.V10CheckpointTests.spec

    def settings(self):
        return dict(v10=True, weighted=True, pairs=dict(self.counts(), better=2, worse=1, tied=1))

    def test_weighted_replay_is_pinned_through_archive_and_resume(self):
        state = ppo.upgrade_v10(self.old)
        settings = self.settings()
        history = [self.save(state, [], **settings)]
        spec = self.spec()
        self.assertEqual(spec["schema"], 17)
        self.assertEqual((spec["policy"], spec["learning"], spec["rate"]),
                         (act_policy.V10_VERSION, ppo.V10_VERSION, ppo.V10_RATE))
        self.assertEqual(spec["drift"], ppo.DRIFT)
        self.assertNotIn("exploration", spec)
        self.assertEqual(spec["pair_credit"], "health-conditional-v1")
        history.append(self.save(state, history, **settings))
        assessment = self.assess(state)
        for row in history:
            self.assertIs(row["v10"], True)
            self.assertIs(row["weighted"], True)
            self.assertEqual(row["pairs"], settings["pairs"])
            self.assertTrue({"slow", "v9"}.isdisjoint(row))
        expected = ppo.pack(state)
        state.actor.gauge_query.flat[0] += .1
        third = self.save(state, history, **settings)
        restored = ppo_archive.restore(self.checkpoint, self.folder / "copy", 2)
        _, learner, rows, checks = restored.load()
        self.assertEqual(ppo.pack(learner), expected)
        self.assertEqual((rows, checks), (history, [assessment]))
        self.assertEqual(self.save(state, rows, checkpoint=restored, **settings), third)
        self.assertEqual(restored.load()[2:], self.checkpoint.load()[2:])
        self.assertEqual(ppo.pack(restored.load()[1]), ppo.pack(state))

    def test_changed_objective_or_constants_are_refused_before_write(self):
        state = ppo.upgrade_v10(self.old)
        history = [self.save(state, [], **self.settings())]
        before = self.checkpoint.path.read_bytes()
        with self.assertRaisesRegex(ValueError, "Cannot change"):
            self.save(state, history, v10=True, pairs=self.counts())
        with patch.object(ppo, "DRIFT", ppo.DRIFT / 2):
            with self.assertRaisesRegex(ValueError, "Invalid PPO state"):
                self.checkpoint.load()
            with self.assertRaisesRegex(ValueError, "Stale PPO checkpoint"):
                self.save(state, history, **self.settings())
        self.assertEqual(self.checkpoint.path.read_bytes(), before)
        self.assertEqual(self.checkpoint.load()[2], history)

    def test_latest_v8_and_retained_or_latest_v10_warm_starts(self):
        for v10, earlier in ((False, False), (True, False), (True, True)):
            with self.subTest(v10=v10, earlier=earlier):
                self.checkpoint = store.Checkpoints(self.folder / f"parent-{v10}-{earlier}")
                self.checkpoint.path.parent.mkdir()
                state = ppo.upgrade_v10(self.old) if v10 else self.old
                options = dict(v10=True, pairs=self.counts()) if v10 else {}
                history = [self.save(state, [], **options)]
                self.assertNotIn("weighted", history[0])
                self.assertEqual(self.spec()["schema"], 16 if v10 else 13)
                if earlier:
                    history.append(self.save(state, history, **options))
                    self.assess(state)
                    state.actor.bias.flat[0] += 1
                    history.append(self.save(state, history, **options))
                run, n, actor = self.checkpoint.load_actor(update=2 if earlier else None)
                source = dict(run_id=run, update=n, actor_sha256=sha256(act_policy.pack(actor)).hexdigest())
                if earlier:
                    source["parent_update"] = 3
                learner = ppo.initialize(actor)
                if not v10:
                    learner = ppo.upgrade_v10(learner)
                before = self.checkpoint.path.read_bytes()
                with self.assertRaisesRegex(ValueError, "Cannot change"):
                    self.save(learner, history, **self.settings())
                with self.assertRaisesRegex(ValueError, "Stale PPO warm start"):
                    self.save(learner, [], run=18, source=dict(source, actor_sha256="0" * 64), **self.settings())
                self.assertEqual(self.checkpoint.path.read_bytes(), before)
                self.assertEqual(self.checkpoint.load()[2], history)
                first = self.save(learner, [], run=18, source=source, **self.settings())
                self.assertEqual(first["source"], source)
                self.assertEqual(self.checkpoint.load()[2], [first])

    def test_failed_first_weighted_replay_batch_rolls_back_learner_and_can_retry(self):
        state = ppo.upgrade_v10(self.old)
        row = self.save(state, [], v10=True, pairs=self.counts())
        source = dict(run_id=17, update=1, actor_sha256=sha256(act_policy.pack(state.actor)).hexdigest())
        with closing(sqlite3.connect(self.checkpoint.path)) as db, db:
            db.execute("CREATE TRIGGER reject_batch BEFORE INSERT ON batches "
                       "BEGIN SELECT RAISE(ABORT, 'failed first batch'); END")
        with self.assertRaisesRegex(sqlite3.IntegrityError, "failed first batch"):
            self.save(state, [], run=18, source=source, **self.settings())
        run, learner, history, _ = self.checkpoint.load()
        self.assertEqual((run, history), (17, [row]))
        self.assertEqual(ppo.pack(learner), ppo.pack(state))
        with closing(sqlite3.connect(self.checkpoint.path)) as db, db:
            db.execute("DROP TRIGGER reject_batch")
        self.save(state, [], run=18, source=source, **self.settings())
        self.assertEqual(self.checkpoint.load()[0], 18)

    def test_malformed_or_mixed_settings_never_create_a_learner(self):
        state = ppo.upgrade_v10(self.old)
        for changes in (dict(v10=False), dict(slow=True), dict(v9=True), dict(weighted=1),
                        dict(weighted=False), dict(pairs=self.counts()),
                        dict(pairs=dict(self.settings()["pairs"], tied=0))):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                self.save(state, [], **(self.settings() | changes))
            self.assertFalse(self.checkpoint.path.exists())
        with self.assertRaises(ValueError):
            self.save(self.old, [], weighted=True)
        self.assertFalse(self.checkpoint.path.exists())

    def test_corrupt_pair_breakdown_fails_even_with_recomputed_digest(self):
        self.save(ppo.upgrade_v10(self.old), [], **self.settings())
        with closing(sqlite3.connect(self.checkpoint.path)) as db, db:
            spec, raw, fp = db.execute(
                "SELECT spec,record,fingerprint FROM learners JOIN batches USING(run,n)").fetchone()
            record = json.loads(raw)
            record["pairs"]["better"] += 1
            modified = store._json(record)
            db.execute("UPDATE batches SET record=?, digest=?", (modified, store._digest(17, 1, spec, modified, fp)))
        with self.assertRaisesRegex(ValueError, "replay counts"):
            self.checkpoint.load()
