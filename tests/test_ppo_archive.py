"""Isolated full-state continuation checks. No native workers or saved runs."""

from contextlib import closing, redirect_stdout
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from src import act_worker, behavior_probe, ppo_archive, ppo_checkpoint as store
from src.training import act_policy, decision_stats, ppo
from tests.test_act_speed import campaign_case


class ArchiveTests(TestCase):
    def setUp(self):
        self.enterContext(patch.object(store, "INTERVAL", 2))
        self.enterContext(patch.object(store, "CAMPAIGN_INTERVAL", 2))
        self.folder = Path(self.enterContext(TemporaryDirectory()))
        self.source = store.Checkpoints(self.folder)
        self.output = self.folder / "continuation"
        self.state = ppo.upgrade_turn(ppo.initialize(act_policy.ActionPolicy(17)))

    def save(self, history, *, run=17, destination=None):
        n = len(history) + 1
        state = self.state
        state.step = n * 3
        for a in (state.critic, state.turn, *state.first, *state.second):
            a.flat[0] = n / 8
        pairs = store.schedule(run, n, 0, history=history, action=True, mixed=True)
        cases = [campaign_case(seed, draw, 0, track=True) for seed, draw in pairs]
        metrics = dict(policy_loss=0, value_loss=0, entropy=0, kl=0, decisions=len(cases), outcome_loss=0)
        return (destination or self.source).save(run, n, state, 0, cases, metrics, history=history,
                                                decisions=decision_stats.count([]), mixed=True, v9=True)

    def assessed(self):
        history = [self.save([])]
        history.append(self.save(history))
        first = [dict(generation=2, seed=s, outcome="invalid") for s in act_worker.HOLDOUTS]
        panel = [dict(seed=s, outcome="invalid") for s in act_worker.COMBAT_HOLDOUTS]
        rows = dict(probe=behavior_probe.measure(self.state.actor), results=dict(act1=first, campaign=panel))
        result = self.source.assess(17, 2, sha256(act_policy.pack(self.state.actor)).digest(), rows)
        return history, [result]

    def test_advancing_past_panel_keeps_the_complete_learner(self):
        history, panels = self.assessed()
        original = ppo.pack(self.state)
        third = self.save(history)
        self.assertEqual(ppo_archive.available(self.source), (17, [2, 3]))
        before = sha256(self.source.path.read_bytes()).digest()
        branch = ppo_archive.restore(self.source, self.output, 2)
        run, state, rows, reports = branch.load()
        self.assertEqual((run, rows, reports), (17, history, panels))
        self.assertEqual(ppo.pack(state), original)
        self.assertEqual(self.save(rows, destination=branch), third)
        self.assertEqual(ppo_archive.available(branch), (17, [2, 3]))
        self.assertEqual(sha256(self.source.path.read_bytes()).digest(), before)
        self.assertEqual(branch.load()[2], self.source.load()[2])

    def test_archive_is_per_run_and_preserves_only_the_selected_history(self):
        history, panels = self.assessed()
        self.save(history)
        self.save([], run=23)
        self.assertEqual(ppo_archive.available(self.source), (23, [1]))
        self.assertEqual(ppo_archive.available(self.source, 17), (17, [2, 3]))
        for run, n in ((None, 2), (17, 1), (23, 3), (17, True), (0, 1), (True, 2)):
            with self.subTest(run=run, n=n), self.assertRaises(ValueError):
                ppo_archive.restore(self.source, self.output, n, run_id=run)
            self.assertFalse(self.output.exists())
        branch = ppo_archive.restore(self.source, self.output, 2, run_id=17)
        self.assertEqual(branch.load()[2:], (history, panels))
        with self.assertRaises(ValueError):
            ppo_archive.available(branch, 23)

    def test_old_store_cli_can_export_current_pending_head_without_modifying_source(self):
        history = [self.save([])]
        history.append(self.save(history))
        with closing(sqlite3.connect(self.source.path)) as db, db:
            db.execute("DROP TABLE learner_archive")
        args = ["ppo_archive", "--history", str(self.folder)]
        with patch("sys.argv", args), redirect_stdout(StringIO()) as result:
            ppo_archive.main()
        self.assertEqual(json.loads(result.getvalue()), dict(run_id=17, updates=[2]))
        with patch("sys.argv", [*args, "--update", "2", "--output", str(self.output)]), redirect_stdout(StringIO()):
            ppo_archive.main()
        self.assertEqual(store.Checkpoints(self.output).load()[2:], (history, []))
        self.assertEqual(self.source.load()[2:], (history, []))
        with closing(sqlite3.connect(self.source.path)) as db:
            self.assertIsNone(db.execute("SELECT name FROM sqlite_schema WHERE name='learner_archive'").fetchone())

    def test_failed_batch_rolls_back_archive_and_learner_then_can_retry(self):
        history, panels = self.assessed()
        with closing(sqlite3.connect(self.source.path)) as db, db:
            db.execute("DROP TABLE learner_archive")
            db.execute("CREATE TRIGGER fail BEFORE INSERT ON batches BEGIN SELECT RAISE(ABORT,'test'); END")
        with self.assertRaisesRegex(sqlite3.IntegrityError, "test"):
            self.save(history)
        self.assertEqual(ppo_archive.available(self.source), (17, [2]))
        self.assertEqual(self.source.load()[2:], (history, panels))
        with closing(sqlite3.connect(self.source.path)) as db, db:
            db.execute("DROP TRIGGER fail")
        self.save(history)
        self.assertEqual(ppo_archive.available(self.source), (17, [2, 3]))

    def test_corrupt_learner_cannot_be_archived_or_replaced(self):
        history, _ = self.assessed()
        with closing(sqlite3.connect(self.source.path)) as db, db:
            db.execute("UPDATE learners SET digest=x'00'")
        with self.assertRaisesRegex(ValueError, "Invalid PPO state"):
            self.save(history)
        self.assertEqual(ppo_archive.available(self.source), (17, [2]))

    def test_corruption_prevents_publication_and_existing_directory_is_never_replaced(self):
        history, _ = self.assessed()
        self.save(history)
        self.output.mkdir()
        with self.assertRaisesRegex(ValueError, "new PPO directory"):
            ppo_archive.restore(self.source, self.output, 2)
        self.assertEqual(list(self.output.iterdir()), [])
        self.output.rmdir()
        with closing(sqlite3.connect(self.source.path)) as db, db:
            db.execute("UPDATE learner_archive SET state=(SELECT state FROM learners)")
        # Even though the actor is unchanged, these are the wrong optimizer moments.
        with self.assertRaisesRegex(ValueError, "Invalid PPO state"):
            ppo_archive.restore(self.source, self.output, 2)
        self.assertFalse(self.output.exists())
        self.assertEqual(self.source.load()[0], 17)
        with closing(sqlite3.connect(self.source.path)) as db, db:
            db.execute("UPDATE batches SET digest=x'00' WHERE n=1")
        with self.assertRaisesRegex(ValueError, "Invalid PPO history"):
            ppo_archive.restore(self.source, self.output, 3)
        self.assertFalse(self.output.exists())
