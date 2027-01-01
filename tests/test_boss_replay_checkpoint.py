"""Synthetic Boss replay checkpoint round trips. Never opens a live learner."""

from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from src import ppo_checkpoint as store
from src.training import act_policy, counterfactual, decision_stats, ppo
from tests.test_act_speed import campaign_case


class BossReplayCheckpointTests(TestCase):
    def setUp(self):
        self.db = store.Checkpoints(Path(self.enterContext(TemporaryDirectory())))
        self.state = ppo.initialize(act_policy.V10Policy(17))
        self.source = dict(run_id=11, update=1, actor_sha256=sha256(act_policy.pack(self.state.actor)).hexdigest())

    def save(self, run, history, *, state=None, **options):
        state = self.state if state is None else state
        n = len(history) + 1
        slots = store.schedule(run, n, 0, history=history, context=True, combat=True, action=True, mixed=True)
        cases = [campaign_case(seed, draw, 0, track=True) for seed, draw in slots]
        metrics = dict(policy_loss=0, value_loss=0, entropy=0, kl=0, decisions=len(cases), outcome_loss=0)
        if type(state.actor) is act_policy.V10Policy:
            options.setdefault("pairs", counterfactual.counts([], coverage=True))
            options["v10"] = True
        return self.db.save(run, n, state, 0, cases, metrics, history=history, mixed=True,
                            decisions=decision_stats.count([]), **options)

    def test_boss_replay_keeps_forecast_credit_but_pins_new_sampler_and_history(self):
        old = self.save(11, [], forecast=True)
        self.assertTrue(old["forecast"])
        self.assertNotIn("boss_replay", old)
        self.assertEqual(self.db.load()[2], [old])
        with self.assertRaisesRegex(ValueError, "Stale PPO warm start"):
            self.save(12, [], source=dict(self.source, actor_sha256="f" * 64), boss_replay=True)
        first = self.save(12, [], source=self.source, boss_replay=True)
        self.assertTrue(first["v10"] and first["boss_replay"])
        self.assertFalse({"forecast", "coverage", "tactical"} & first.keys())
        self.assertEqual(first["pairs"]["attempted"], 12)
        with self.db._reader() as db:
            parent, current = [json.loads(raw) for raw, in db.execute("SELECT spec FROM learners ORDER BY id")]
        self.assertEqual(parent["schema"], 21)
        self.assertEqual(current, dict(parent, schema=22, replay="ppo-boss-replay-v1",
                                       pairs_per_area=6, source=self.source))
        before = sha256(self.db.path.read_bytes()).digest()
        for change in (dict(forecast=True), dict(coverage=True), dict(boss_replay=True, forecast=True),
                       dict(boss_replay=True, pairs=counterfactual.counts([], tactical=True))):
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.save(12, [first], source=self.source, **change)
        self.assertEqual(sha256(self.db.path.read_bytes()).digest(), before)
        second = self.save(12, [first], source=self.source, boss_replay=True)
        run, state, history, assessments = self.db.load()
        self.assertEqual((run, history, assessments), (12, [first, second], []))
        self.assertTrue(ppo.pack(state) == ppo.pack(self.state))

    def test_boss_replay_requires_a_direct_v10_source(self):
        with self.assertRaisesRegex(ValueError, "active V10 source"):
            self.save(12, [], source=self.source, boss_replay=True)
        v8 = ppo.upgrade_turn(ppo.initialize(act_policy.ActionPolicy(1)))
        original = self.save(11, [], state=v8)
        source = dict(self.source, actor_sha256=sha256(act_policy.pack(v8.actor)).hexdigest())
        via = dict(self.source, update=store.INTERVAL, via_run_id=13, via_update=1)
        for candidate, error in ((None, "direct V10 source"), (source, "active V10 source"),
                                 (via, "direct V10 source")):
            with self.subTest(candidate=candidate), self.assertRaisesRegex(ValueError, error):
                self.save(12, [], source=candidate, boss_replay=True)
        self.assertEqual(self.db.load()[2], [original])

    def test_balanced_requires_direct_v10_and_pins_sampler_on_resume(self):
        with self.assertRaisesRegex(ValueError, "active V10 source"):
            self.save(13, [], source=self.source, balanced_replay=True)
        self.save(11, [], forecast=True)
        old = self.save(12, [], source=self.source, boss_replay=True)
        self.assertNotIn("balanced_replay", old)
        source = dict(self.source, run_id=12)
        with self.assertRaisesRegex(ValueError, "direct V10 source"):
            self.save(13, [], balanced_replay=True)
        first = self.save(13, [], source=source, balanced_replay=True)
        self.assertTrue(first["v10"] and first["balanced_replay"])
        self.assertFalse({"forecast", "coverage", "boss_replay"} & first.keys())
        with self.db._reader() as db:
            parent, current = [json.loads(raw) for raw, in db.execute(
                "SELECT spec FROM learners WHERE run>=12 ORDER BY id")]
        self.assertEqual(current, dict(parent, schema=23, replay="ppo-balanced-replay-v1", source=source))
        before = sha256(self.db.path.read_bytes()).digest()
        for flags in (dict(boss_replay=True), dict(boss_replay=True, balanced_replay=True),
                      dict(balanced_replay=True, pairs=counterfactual.counts([], tactical=True))):
            with self.subTest(flags=flags), self.assertRaises(ValueError):
                self.save(13, [first], source=source, **flags)
        self.assertEqual(sha256(self.db.path.read_bytes()).digest(), before)
        second = self.save(13, [first], source=source, balanced_replay=True)
        self.assertEqual(self.db.load()[2], [first, second])

    def test_changed_sampler_rejected_even_with_consistent_digests(self):
        self.save(11, [], forecast=True)
        self.save(12, [], source=self.source, boss_replay=True)
        with self.db._reader() as db:
            spec, payload, raw, fingerprint = db.execute(
                "SELECT spec,state,record,fingerprint FROM learners JOIN batches USING(run,n) WHERE run=12"
            ).fetchone()
        for change in (dict(replay=counterfactual.COVERAGE), dict(pairs_per_area=7), dict(forecast_weight=0)):
            altered = store._json(dict(json.loads(spec), **change))
            with closing(self.db._connect()) as db, db:
                db.execute("UPDATE learners SET spec=?,digest=? WHERE run=12",
                           (altered, store._digest(12, 1, altered, "", payload)))
                db.execute("UPDATE batches SET digest=? WHERE run=12",
                           (store._digest(12, 1, altered, raw, fingerprint),))
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.db.load()
