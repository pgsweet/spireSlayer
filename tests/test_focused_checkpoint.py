"""Persistence and validation for focused replay and independent campaign reports."""

from hashlib import sha256
from unittest import TestCase
from unittest.mock import patch

from src import act_worker, behavior_probe, ppo_archive, ppo_checkpoint as store
from src.training import act_policy, ppo
from tests import test_v10_checkpoint


class FocusedCheckpointTests(TestCase):
    setUp = test_v10_checkpoint.V10CheckpointTests.setUp
    save = test_v10_checkpoint.V10CheckpointTests.save
    counts = test_v10_checkpoint.V10CheckpointTests.counts
    spec = test_v10_checkpoint.V10CheckpointTests.spec

    def settings(self):
        return dict(v10=True, focused=True, pairs=dict(self.counts(), better=2, worse=1, tied=1))

    def test_focus_step_and_objective_are_pinned(self):
        state = ppo.upgrade_v10(self.old)
        first = self.save(state, [], **self.settings())
        spec = self.spec()
        self.assertEqual((spec["schema"], spec["policy"], spec["rate"], spec["focus_step"]),
                         (18, act_policy.V10_VERSION, ppo.V10_RATE, ppo.FOCUS_STEP))
        self.assertEqual(spec["pair_credit"], "health-balanced-v1")
        self.assertNotIn("drift", spec)
        self.assertTrue(first["focused"] and first["v10"])
        self.assertTrue({"weighted", "v9", "slow"}.isdisjoint(first))
        self.assertEqual(first["pairs"], self.settings()["pairs"])
        before = self.checkpoint.path.read_bytes()
        with patch.object(ppo, "FOCUS_STEP", ppo.FOCUS_STEP / 2):
            with self.assertRaisesRegex(ValueError, "Invalid PPO state"):
                self.checkpoint.load()
            with self.assertRaisesRegex(ValueError, "Stale PPO checkpoint"):
                self.save(state, [first], **self.settings())
        for flags in (dict(v10=True, pairs=self.counts()), dict(self.settings(), focused=False, weighted=True)):
            with self.assertRaisesRegex(ValueError, "Cannot change"):
                self.save(state, [first], **flags)
        self.assertEqual(self.checkpoint.path.read_bytes(), before)
        self.assertEqual(self.checkpoint.load()[2], [first])

    def test_invalid_focused_modes_and_counters_never_create_a_checkpoint(self):
        state = ppo.upgrade_v10(self.old)
        for flags in (dict(weighted=True), dict(slow=True), dict(v9=True), dict(focused=1),
                      dict(pairs=self.counts()), dict(pairs=dict(self.settings()["pairs"], tied=0))):
            with self.subTest(flags=flags), self.assertRaises(ValueError):
                self.save(state, [], **(self.settings() | flags))
        with self.assertRaises(ValueError):
            self.save(self.old, [], focused=True)
        self.assertFalse(self.checkpoint.path.exists())

    @staticmethod
    def data(state):
        intro = [dict(generation=2, seed=s, outcome="invalid") for s in act_worker.HOLDOUTS]
        panel = [dict(seed=s, outcome="invalid") for s in act_worker.COMBAT_HOLDOUTS]
        return dict(probe=behavior_probe.measure(state.actor),
                    results=dict(act1=intro, campaign=panel, generalization={"test": "panel"}))

    def test_generalization_survives_assessment_reload_and_archive(self):
        state = ppo.upgrade_v10(self.old)
        history = [self.save(state, [], **self.settings())]
        history.append(self.save(state, history, **self.settings()))
        fingerprint = sha256(act_policy.pack(state.actor)).digest()
        rows = self.data(state)
        before = self.checkpoint.path.read_bytes()
        with patch.object(store, "generalization_summary", side_effect=ValueError("bad panel")):
            with self.assertRaisesRegex(ValueError, "bad panel"):
                self.checkpoint.assess(17, 2, fingerprint, rows)
        self.assertEqual(self.checkpoint.path.read_bytes(), before)
        expected = dict(update=2, valid=99, invalid=1, clears=48, act3=13, boss3=2, victories=1)
        with patch.object(store, "generalization_summary", return_value=expected) as check:
            report = self.checkpoint.assess(17, 2, fingerprint, rows)
            check.assert_called_once_with(2, rows["results"]["generalization"])
            self.assertEqual(report["generalization"], expected)
            self.assertEqual(report["campaign"]["valid"], 0)
            self.assertEqual(self.checkpoint.load()[2:], (history, [report]))
            expected_state = ppo.pack(state)
            state.actor.gauge_query.flat[0] += .1
            third = self.save(state, history, **self.settings())
            restored = ppo_archive.restore(self.checkpoint, self.folder / "copy", 2)
            self.assertEqual(ppo.pack(restored.load()[1]), expected_state)
            self.assertEqual(restored.load()[2:], (history, [report]))
            self.assertEqual(self.save(state, history, checkpoint=restored, **self.settings()), third)
        with patch.object(store, "generalization_summary", side_effect=ValueError("bad panel")):
            with self.assertRaisesRegex(ValueError, "bad panel"):
                self.checkpoint.load()

    def test_rotating_panel_requires_a_full_mixed_v10_assessment(self):
        rows = self.data(self.old)
        for change in (dict(full=False), dict(mixed=False), dict(v10=False)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                store._assessment(2, rows, **(dict(full=True, mixed=True, action=True, v10=True) | change))

    def test_existing_targeted_run_can_add_rotating_checks_without_changing_spec(self):
        state = ppo.upgrade_v10(self.old)
        history = []
        for _ in range(2):
            history.append(self.save(state, history, v10=True, pairs=self.counts()))
        original = self.spec()
        self.assertEqual(original["schema"], 16)
        self.assertNotIn("focus_step", original)
        rows = self.data(state)
        fingerprint = sha256(act_policy.pack(state.actor)).digest()
        with patch.object(store, "generalization_summary", return_value={"update": 2}):
            report = self.checkpoint.assess(17, 2, fingerprint, rows)
            self.assertEqual(report["generalization"], {"update": 2})
            history.append(self.save(state, history, v10=True, pairs=self.counts()))
            self.assertEqual(self.checkpoint.load()[2:], (history, [report]))
        self.assertEqual(self.spec(), original)
