"""Isolated version, objective and parent checks for V10 and low-rate mixed V8."""

from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from src import act_worker, behavior_probe, ppo_archive, ppo_checkpoint as store
from src.training import act_policy, counterfactual as cf, decision_stats, ppo
from tests.test_act_speed import campaign_case


class V10CheckpointTests(TestCase):
    def setUp(self):
        self.enterContext(patch.object(store, "INTERVAL", 2))
        self.enterContext(patch.object(store, "CAMPAIGN_INTERVAL", 2))
        self.folder = Path(self.enterContext(TemporaryDirectory()))
        self.checkpoint = store.Checkpoints(self.folder)
        self.old = ppo.upgrade_turn(ppo.initialize(act_policy.ActionPolicy(17)))

    def counts(self):
        return dict(attempted=2 * cf.V10_PER_AREA, reached=5, verified=4,
                    rests=1, elites=1, bosses=1, late_deck=1, full_hp=1)

    def save(self, state, history, *, run=17, checkpoint=None, decisions=None, **settings):
        n = len(history) + 1
        slots = store.schedule(run, n, 0, history=history, action=True, mixed=True)
        cases = [campaign_case(seed, draw, 0, track=True) for seed, draw in slots]
        metrics = dict(policy_loss=0, value_loss=0, entropy=0, kl=0, decisions=len(slots), outcome_loss=0)
        return (checkpoint or self.checkpoint).save(
            run, n, state, 0, cases, metrics, history=history,
            decisions=decision_stats.count([]) if decisions is None else decisions,
            mixed=True, **settings)

    def test_quiet_context_survives_reload_alongside_earlier_diagnostics(self):
        from live.ppo_probe import _combat
        from tests.test_turn_evidence import DEFEND, labels

        state = ppo.upgrade_v10(self.old)
        options = dict(v10=True, pairs=self.counts())
        first = self.save(state, [], **options)
        before = self.checkpoint.path.read_bytes()
        choices = decision_stats.count([(_combat("Buff", False), DEFEND, 0)], [labels(0, 0)])
        bad = dict(choices, quiet_only_defend=1)
        with self.assertRaisesRegex(ValueError, "Inconsistent quiet"):
            self.save(state, [first], decisions=bad, **options)
        self.assertEqual(self.checkpoint.path.read_bytes(), before)
        second = self.save(state, [first], decisions=choices, **options)
        run, loaded, rows, _ = self.checkpoint.load()
        self.assertEqual((run, rows), (17, [first, second]))
        self.assertNotIn("quiet_only", rows[0]["behavior"])
        self.assertEqual(rows[1]["behavior"]["quiet_attack_defend"], 1)
        self.assertEqual(ppo.pack(loaded), ppo.pack(state))

    def assess(self, state):
        intro = [dict(generation=2, seed=s, outcome="invalid") for s in act_worker.HOLDOUTS]
        panel = [dict(seed=s, outcome="invalid") for s in act_worker.COMBAT_HOLDOUTS]
        data = dict(probe=behavior_probe.measure(state.actor), results=dict(act1=intro, campaign=panel))
        return self.checkpoint.assess(17, 2, sha256(act_policy.pack(state.actor)).digest(), data)

    def spec(self):
        with self.checkpoint._reader() as db:
            return json.loads(db.execute("SELECT spec FROM learners ORDER BY id DESC LIMIT 1").fetchone()[0])

    def test_low_rate_v8_is_a_fixed_objective_without_a_policy_change(self):
        first = self.save(self.old, [], slow=True)
        self.assertTrue(first["slow"])
        self.assertTrue(first["action"])
        self.assertTrue({"v9", "v10", "pairs"}.isdisjoint(first))
        spec = self.spec()
        self.assertEqual(spec["schema"], store.SLOW_SCHEMA)
        self.assertEqual(spec["rate"], ppo.PILOT_RATE)
        self.assertEqual(spec["policy"], act_policy.ACTION_VERSION)
        before = self.checkpoint.path.read_bytes()
        for settings in ({}, dict(v9=True), dict(v9=True, slow=True), dict(slow=1), dict(pairs={})):
            with self.subTest(settings=settings), self.assertRaises(ValueError):
                self.save(self.old, [first], **settings)
            self.assertEqual(self.checkpoint.path.read_bytes(), before)
        second = self.save(self.old, [first], slow=True)
        self.assertEqual(self.checkpoint.load()[2], [first, second])
        self.assess(self.old)
        self.assertIs(type(self.checkpoint.load_actor(update=2)[2]), act_policy.ActionPolicy)

    def test_v10_archive_retained_policy_counts_and_continuation(self):
        state = ppo.upgrade_v10(self.old)
        state.step = 5
        for weights in (*state.first, *state.second, state.critic, state.turn):
            weights.flat[0] = .25
        settings = dict(v10=True, pairs=self.counts())
        history = [self.save(state, [], **settings)]
        history.append(self.save(state, history, **settings))
        assessment = self.assess(state)
        self.assertTrue(assessment["campaign"]["mixed"])
        self.assertTrue(history[0]["v10"])
        self.assertTrue({"slow", "v9"}.isdisjoint(history[0]))
        self.assertEqual(history[0]["pairs"], self.counts())
        spec = self.spec()
        self.assertEqual((spec["policy"], spec["learning"], spec["rate"]),
                         (act_policy.V10_VERSION, ppo.V10_VERSION, ppo.V10_RATE))
        self.assertEqual((spec["replay"], spec["pairs_per_area"]), (cf.V10, cf.V10_PER_AREA))
        self.assertEqual(spec["pair_credit"], "health-balanced-v1")
        expected = ppo.pack(state)
        state.actor.bias.flat[0] += 1
        third = self.save(state, history, **settings)
        run, n, actor = self.checkpoint.load_actor(17, 2)
        self.assertEqual((run, n, type(actor)), (17, 2, act_policy.V10Policy))
        self.assertTrue(all(not p.flags.writeable for p in actor._parameters()))
        self.assertEqual(act_policy.pack(actor), act_policy.pack(ppo.unpack(expected).actor))
        restored = ppo_archive.restore(self.checkpoint, self.folder / "export", 2)
        self.assertEqual(ppo.pack(restored.load()[1]), expected)
        self.assertEqual(restored.load()[2:], (history, [assessment]))
        self.assertEqual(self.save(state, history, checkpoint=restored, **settings), third)
        self.assertEqual(ppo.pack(restored.load()[1]), ppo.pack(self.checkpoint.load()[1]))

    def test_v10_refuses_changed_settings_and_cannot_resume_as_v8(self):
        state = ppo.upgrade_v10(self.old)
        options = dict(v10=True, pairs=self.counts())
        first = self.save(state, [], **options)
        before = self.checkpoint.path.read_bytes()
        for module, field, replacement in ((ppo, "V10_RATE", ppo.V10_RATE * 2),
                                           (cf, "V10", "unknown"), (cf, "V10_PER_AREA", 5)):
            with self.subTest(setting=field), patch.object(module, field, replacement):
                with self.assertRaisesRegex(ValueError, "Invalid PPO state"):
                    self.checkpoint.load()
                with self.assertRaisesRegex(ValueError, "Stale PPO checkpoint"):
                    self.save(state, [first], v10=True, pairs=self.counts())
        with self.assertRaisesRegex(ValueError, "Cannot change"):
            self.save(self.old, [first], slow=True)
        self.assertEqual(self.checkpoint.path.read_bytes(), before)
        self.assertEqual(self.checkpoint.load()[2], [first])

    def test_stale_source_and_downgrade_rejected_with_no_side_effects(self):
        rows = [self.save(self.old, [])]
        rows.append(self.save(self.old, rows))
        self.assess(self.old)
        source = dict(run_id=17, update=2, parent_update=3,
                      actor_sha256=sha256(act_policy.pack(self.old.actor)).hexdigest())
        self.old.actor.bias.flat[0] += 1
        self.save(self.old, rows)
        _, _, frozen = self.checkpoint.load_actor(17, 2)
        slow = ppo.upgrade_turn(ppo.initialize(frozen))
        comparison = ppo_archive.restore(self.checkpoint, self.folder / "control", 3)
        self.save(slow, [], checkpoint=comparison, run=18, slow=True, source=source)
        self.assertEqual(comparison.load()[2][0]["source"], source)
        upgraded = ppo.upgrade_v10(slow)
        options = dict(run=18, v10=True, pairs=self.counts())
        with self.assertRaisesRegex(ValueError, "Stale"):
            self.save(upgraded, [], source=dict(source, actor_sha256="f" * 64), **options)
        self.save(upgraded, [], source=source, **options)
        self.assertEqual(self.checkpoint.load()[2][0]["source"], source)
        newer = dict(run_id=18, update=1, actor_sha256=sha256(act_policy.pack(upgraded.actor)).hexdigest())
        before = self.checkpoint.path.read_bytes()
        with self.assertRaises(ValueError):
            self.save(self.old, [], run=19, source=newer, slow=True)
        self.assertEqual(self.checkpoint.path.read_bytes(), before)
        self.save(upgraded, [], run=19, source=newer, v10=True, pairs=self.counts())
        self.assertEqual(self.checkpoint.load()[0], 19)

    def test_invalid_model_or_pair_evidence_rejected_before_save(self):
        new = ppo.upgrade_v10(self.old)
        for state, settings in ((self.old, dict(v10=True, pairs=self.counts())),
                                (new, {}), (new, dict(v10=True)), (new, dict(v10=True, slow=True)),
                                (new, dict(v10=True, pairs=dict(self.counts(), verified=999)))):
            with self.subTest(settings=settings), self.assertRaises(ValueError):
                self.save(state, [], **settings)
            self.assertFalse(self.checkpoint.path.exists())

    def test_reject_recomputed_digest_with_wrong_model_or_impossible_pair_counts(self):
        state = ppo.upgrade_v10(self.old)
        self.save(state, [], v10=True, pairs=self.counts())
        with closing(sqlite3.connect(self.checkpoint.path)) as db, db:
            spec, raw, fp = db.execute(
                "SELECT spec,record,fingerprint FROM learners JOIN batches USING(run,n)").fetchone()
            for changes in (dict(policy=act_policy.ACTION_VERSION), dict(pairs=None),
                            dict(pairs=dict(self.counts(), full_hp=9))):
                modified = store._json(dict(json.loads(raw), **changes))
                db.execute("UPDATE batches SET record=?,digest=?",
                           (modified, store._digest(17, 1, spec, modified, fp)))
                db.commit()
                with self.assertRaises(ValueError):
                    self.checkpoint.load()
