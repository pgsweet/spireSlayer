"""Mixed V8 checkpoints retain host, schedule and initialization provenance."""

from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from src import act_worker, behavior_probe, ppo_checkpoint as store
from src.training import act_policy, decision_stats, ppo
from tests.check_linked_build import RETURNING_HOSTS
from tests.test_act_speed import campaign_case


class MixedStoreTests(TestCase):
    def setUp(self):
        self.db = store.Checkpoints(Path(self.enterContext(TemporaryDirectory())))
        self.state = ppo.upgrade_turn(ppo.initialize(act_policy.ActionPolicy(17)))
        self.source = dict(run_id=12, update=1976, actor_sha256=sha256(act_policy.pack(self.state.actor)).hexdigest())

    def schedule(self, history, retry=0, mixed=True):
        return store.schedule(17, len(history) + 1, retry, history=history,
                              context=True, combat=True, action=True, mixed=mixed)

    def save(self, history, *, mixed=True, source=None, bonus=False, retry=0, v9=False):
        pairs = self.schedule(history, mixed=mixed)
        if retry:
            pairs[3] = self.schedule(history, retry, mixed)[3]
        cases = [campaign_case(seed, draw, 0, track=True) for seed, draw in pairs]
        metrics = dict(policy_loss=0, value_loss=0, entropy=0, kl=0, decisions=len(cases), outcome_loss=0)
        return self.db.save(17, len(history) + 1, self.state, retry, cases, metrics, history=history,
                            decisions=decision_stats.count([]), mixed=mixed, source=source, relic_bonus=bonus, v9=v9)

    def test_learning_objective_is_fixed_for_the_entire_run(self):
        first = self.save([], v9=True)
        with self.assertRaisesRegex(ValueError, "Cannot change"):
            self.save([first])
        self.assertEqual(self.db.load()[2], [first])
        second = self.save([first], v9=True)
        self.assertEqual(self.db.load()[2], [first, second])
        with closing(sqlite3.connect(self.db.path)) as db:
            spec = json.loads(db.execute("SELECT spec FROM learners").fetchone()[0])
        self.assertEqual(spec["schema"], 14)
        self.assertEqual(spec["menu_lambda"], ppo.MENU_LAMBDA)
        self.assertEqual(spec["rate"], ppo.V9_RATE)

    def test_uniform_draws_do_not_depend_on_previous_outcomes(self):
        a = [{"_late": {2: [], 3: []}}]
        b = [{"_late": {2: [], 3: list(act_worker.ACTION_POOL[:12])}}]
        pairs = []
        for retry in range(act_worker.PPO_RESERVES + 1):
            batch = self.schedule(a, retry)
            self.assertEqual(batch, self.schedule(b, retry))
            self.assertEqual(len(batch), 40)
            pairs.extend(batch)
        self.assertEqual(len(set(seed for seed, _ in pairs)), len(pairs))
        self.assertEqual(len(set(draw for _, draw in pairs)), len(pairs))
        self.assertLessEqual({seed for seed, _ in pairs}, set(act_worker.ACTION_POOL))
        self.assertNotEqual(self.schedule(b), self.schedule(b, mixed=False))
        for args in (dict(action=True), dict(history=[]), dict(history=[], action=1)):
            with self.assertRaises(ValueError):
                store.schedule(17, 1, 0, mixed=True, **args)

    def test_warm_origin_area_slots_and_last_reserve_survive_reload(self):
        first = self.save([], source=self.source, retry=act_worker.PPO_RESERVES)
        second = self.save([first], source=self.source)
        self.assertEqual(first["replacements"], act_worker.PPO_RESERVES)
        self.assertEqual(first["curriculum"], 0)
        self.assertTrue(first["mixed"])
        self.assertEqual(first["source"], self.source)
        self.assertEqual(set(first["areas"]), {"overgrowth", "underdocks"})
        for area in first["areas"].values():
            self.assertEqual(area, dict(games=20, valid=20, invalid=0, clears=0, act3=0, victories=0))
        run, state, history, panels = self.db.load()
        self.assertEqual((run, history, panels), (17, [first, second], []))
        self.assertEqual(ppo.pack(state), ppo.pack(self.state))
        with closing(sqlite3.connect(self.db.path)) as db:
            spec = json.loads(db.execute("SELECT spec FROM learners").fetchone()[0])
        self.assertEqual(spec["schema"], 13)
        self.assertEqual(spec["prior_runs"], 1)
        self.assertEqual(spec["area_hosts"], RETURNING_HOSTS)
        self.assertEqual(spec["slot_order"], ["overgrowth", "underdocks"])
        self.assertEqual(spec["revisits"], 0)

    def test_cannot_switch_environment_or_source_on_resume(self):
        row = self.save([], source=self.source)
        for changes in (dict(mixed=False), dict(source=None), dict(source=dict(self.source, update=2)),
                        dict(source=self.source, v9=True),
                        dict(source=self.source, bonus=True)):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                self.save([row], **changes)
        self.assertEqual(self.db.load()[2], [row])
        with closing(sqlite3.connect(self.db.path)) as db:
            self.assertEqual(db.execute("SELECT count(*) FROM batches").fetchone()[0], 1)

    def test_pre_recovery_history_loads_and_next_update_binds_corrected_hosts(self):
        first = self.save([])
        with closing(sqlite3.connect(self.db.path)) as db, db:
            spec, payload, raw, fp = db.execute(
                "SELECT spec,state,record,fingerprint FROM learners JOIN batches USING(run,n)").fetchone()
            record = json.loads(raw)
            self.assertEqual(record.pop("area_hosts"), RETURNING_HOSTS)
            raw = store._json(record)
            spec = store._json(dict(json.loads(spec), area_hosts=store.PRE_RECOVERY_HOSTS))
            db.execute("UPDATE learners SET spec=?,digest=?", (spec, store._digest(17, 1, spec, "", payload)))
            db.execute("UPDATE batches SET record=?,digest=?", (raw, store._digest(17, 1, spec, raw, fp)))
        self.assertEqual(self.db.load()[2], [first])
        second = self.save([first])
        self.assertEqual(self.db.load()[2], [first, second])
        with closing(sqlite3.connect(self.db.path)) as db:
            spec = json.loads(db.execute("SELECT spec FROM learners").fetchone()[0])
            self.assertEqual(spec["area_hosts"], RETURNING_HOSTS)

    def test_thorns_host_can_advance_but_cannot_collect_forecast(self):
        with patch.object(store, "RETURNING_HOSTS", store.THORNS_HOSTS):
            first = self.save([])
        self.assertEqual(self.db.load()[2], [first])
        second = self.save([first])
        self.assertEqual(self.db.load()[2], [first, second])
        with self.db._reader() as db:
            markers = [json.loads(raw)["area_hosts"] for raw, in db.execute("SELECT record FROM batches ORDER BY n")]
        self.assertEqual(markers, [store.THORNS_HOSTS, RETURNING_HOSTS])
        settings = dict(extended=True, attention=True, context=True, combat=True, action=True,
                        mixed=True, v10=True, area_hosts=store.THORNS_HOSTS)
        for variant in ("focused", "tactical", "coverage"):
            spec = json.loads(store._spec(**settings, **{variant: True}))
            self.assertEqual(spec["area_hosts"], store.THORNS_HOSTS)
        with self.assertRaisesRegex(ValueError, "Unknown mixed PPO host"):
            store._spec(**settings, forecast=True)
        settings["area_hosts"] = store.OPENING_HOSTS
        self.assertEqual(json.loads(store._spec(**settings, forecast=True))["area_hosts"], store.OPENING_HOSTS)

    def test_legacy_learner_cannot_be_relabelled(self):
        row = self.save([], mixed=False)
        with self.assertRaises(ValueError):
            self.save([row])
        self.assertEqual(self.db.load()[2], [row])

    def test_first_warm_save_rechecks_active_source_under_write_lock(self):
        pairs = store.schedule(12, 1, 0, history=[], context=True, combat=True, action=True)
        cases = [campaign_case(seed, draw, 0, track=True) for seed, draw in pairs]
        metrics = dict(policy_loss=0, value_loss=0, entropy=0, kl=0, decisions=len(cases), outcome_loss=0)
        self.db.save(12, 1, self.state, 0, cases, metrics, history=[], decisions=decision_stats.count([]))
        source = dict(self.source, update=1)
        for changes in (dict(run_id=13), dict(update=2), dict(actor_sha256="0" * 64)):
            with self.subTest(changes=changes), self.assertRaisesRegex(ValueError, "Stale"):
                self.save([], source=dict(source, **changes))
        self.assertEqual(self.db.load()[0], 12)
        self.save([], source=source)
        self.assertEqual(self.db.load()[0], 17)

    def test_mixed_history_rejects_changed_provenance_with_valid_checksum(self):
        self.save([], source=self.source)
        with closing(sqlite3.connect(self.db.path)) as db, db:
            spec, raw, fingerprint = db.execute(
                "SELECT spec,record,fingerprint FROM learners JOIN batches USING(run,n)").fetchone()
            record = json.loads(raw)
            record["source"]["update"] += 1
            raw = store._json(record)
            db.execute("UPDATE batches SET record=?,digest=?", (raw, store._digest(17, 1, spec, raw, fingerprint)))
        with self.assertRaisesRegex(ValueError, "mixed PPO history"):
            self.db.load()

    def test_bad_source_or_settings_rejected_before_first_save(self):
        for source in ({}, dict(self.source, extra=True), dict(self.source, run_id=17),
                       dict(self.source, update=True), dict(self.source, actor_sha256="x" * 64)):
            with self.subTest(source=source), self.assertRaises(ValueError):
                self.save([], source=source)
        with self.assertRaises(ValueError):
            self.save([], mixed=False, source=self.source)
        with self.assertRaises(ValueError):
            self.save([], bonus=True)
        self.assertFalse(self.db.path.exists())

    def test_area_panel_keeps_invalid_slots_and_pending_assessment(self):
        self.enterContext(patch.object(store, "INTERVAL", 1))
        self.enterContext(patch.object(store, "CAMPAIGN_INTERVAL", 1))
        row = self.save([])
        self.assertIsNone(row["source"])
        self.assertEqual(self.db.load()[3], [])
        first = [dict(generation=1, seed=s, outcome="invalid") for s in act_worker.HOLDOUTS]
        panel = [dict(seed=s, outcome="invalid") for s in act_worker.COMBAT_HOLDOUTS]
        panel[1] = campaign_case(panel[1]["seed"], store.CAMPAIGN_DRAW, 0, track=True)
        rows = dict(probe=behavior_probe.measure(self.state.actor), results=dict(act1=first, campaign=panel))
        fingerprint = sha256(act_policy.pack(self.state.actor)).digest()
        result = self.db.assess(17, 1, fingerprint, rows)
        self.assertEqual(self.db.load()[3], [result])
        self.assertNotIn("mixed", result)
        campaign = result["campaign"]
        self.assertTrue(campaign["mixed"])
        self.assertEqual(campaign["areas"]["overgrowth"]["invalid"], 50)
        self.assertEqual(campaign["areas"]["underdocks"]["invalid"], 49)
        self.assertEqual(campaign["areas"]["underdocks"]["valid"], 1)
        self.assertEqual(self.db.load_actor(17, 1)[:2], (17, 1))
