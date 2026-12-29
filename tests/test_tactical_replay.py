"""A new V10 objective must not modify the previous actor or replay contract."""

from contextlib import closing
from dataclasses import replace
from hashlib import sha256
from types import SimpleNamespace
from threading import Event
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from src import ppo_checkpoint as store
from src.training import act_policy, counterfactual as cf, ppo
from tests import test_focused_learning, test_v10_checkpoint


class SamplingTests(TestCase):
    def test_repeatable_sampling_includes_card_menus_and_more_final_bosses(self):
        plans = [cf.tactical_target(i) for i in range(1000)]
        self.assertEqual(plans, [cf.Intervention(i, cf.TACTICAL).target for i in range(1000)])
        self.assertEqual({p.act for p in plans if p.bucket == "cards"}, {0, 1, 2})
        self.assertTrue(any(p.bucket == "fight" for p in plans))
        self.assertGreater(sum(p.bucket == "Boss" and p.act == 2 for p in plans), 350)
        self.assertEqual(cf.V10_PER_AREA, 4)

    def test_only_remaining_card_offers_qualify_for_deck_pairs(self):
        actions = [dict(parameters=dict(reward_kind=k, reward_index=i))
                   for k, i in (("gold", 0), ("card", 1), ("CardReward", 1))]
        obs = dict(visible={}, decision=dict(legal_actions=actions + [dict(parameters={})]))
        self.assertFalse(cf._eligible("cards", obs, ()))
        obs["decision"]["legal_actions"].pop(0)
        self.assertTrue(cf._eligible("cards", obs, ()))
        obs["decision"]["legal_actions"].pop(0)
        self.assertFalse(cf._eligible("cards", obs, ()))

    def test_compare_two_verified_sequences_at_a_final_boss(self):
        stage = dict(route=[dict(point_type="Boss")])
        case = dict(seed="same", draw=12, acts=[{}, {}, stage], fitness=3200, clears=3, trace_sha256="a"*64)
        other = dict(case, fitness=2900, trace_sha256="b"*64)
        trace, digest = "c"*64, "d"*64
        obs = dict(visible=dict(floor=2, current_hp=14, max_hp=80),
                   run=dict(act_index=2), decision=dict(kind="combat_action"))
        frame = dict(observation=obs)
        path = [(frame, "a", 3200)]
        first = (1, 1, 1, .2, -1, -1, 0, 1, 0, 0, .5, 0, 1)
        second = (1, 1, 1, .1, -1, -1, 0, 1, .1, .2, .4, 0, 1)
        response = [other, [], trace, cf.binding(case, other, digest, trace, version=cf.TACTICAL)]

        def unpack(*args, outcomes):
            outcomes.append(second)
            return [(frame, "b", 2900)]

        self.enterContext(patch.object(cf, "tactical_target", return_value=cf.Target("combat_action", 2, 0, "Boss")))
        self.enterContext(patch("src.act_worker.validate_case"))
        self.enterContext(patch("src.training.rollout.unpack", side_effect=unpack))
        self.enterContext(patch("src.training.act_policy.encode_act", return_value=SimpleNamespace(slots=("a", "b"))))

        def verify():
            return cf.verify(case, digest, None, path, response, version=cf.TACTICAL, outcomes=[first])

        result = verify()
        self.assertEqual((result.other_outcomes, result.delta, result.details["turn_flip"]), (second, 300, True))
        # Both fights were won and an enemy died on both turns. Only the first
        # continuation finished before another player turn.
        second = (*second[:9], 0, *second[10:])
        self.assertFalse(verify().details["turn_flip"])
        second = (*second[:9], -1, *second[10:])
        with self.assertRaisesRegex(ValueError, "paired turn"):
            verify()
        response[-1] = cf.binding(case, other, digest, trace, version=cf.V10)
        with self.assertRaisesRegex(ValueError, "Mismatched counterfactual evidence"):
            verify()

    def test_counts_do_not_double_count_final_bosses_or_turn_outcomes(self):
        def path(kind, act, room=None, flip=False):
            details = dict(act=act, room=room, turn_flip=flip)
            return SimpleNamespace(contrast=cf.Contrast(0, 1, 0, kind, "a"*64, details),
                                   failed_alternative=False)
        rows = [path("combat_action", 3, "Boss", True), path("combat_action", 1, "Monster"),
                path("room_reward_choice", 1), path("room_reward_choice", 3)]
        counts = cf.counts(rows, tactical=True)
        self.assertEqual(counts, dict(attempted=12, verified=4, reached=4, rests=0, full_hp=0,
            bosses=1, elites=0, act3_bosses=1, combat=1, turn_flips=1, early_deck=1, late_deck=1,
            better=0, worse=0, tied=4))
        for changes in (dict(early_deck=2), dict(turn_flips=3), dict(act3_bosses=2), dict(attempted=8)):
            with self.assertRaises(ValueError):
                cf.validate_counts(counts | changes, tactical=True)


class TacticalLearningTests(TestCase):
    setUp = test_focused_learning.FocusedLearningTests.setUp
    path = test_focused_learning.FocusedLearningTests.path

    def test_turn_win_is_not_a_single_enemy_defeat_or_a_terminal_loss(self):
        rows = np.full((4, 13), -1., dtype=float)
        rows[:3, 0] = [1, 1, 0]
        rows[:3, 7] = [0, 1, 1]
        rows[:3, 9] = [0, .2, 0]
        ppo._turn_wins(rows)
        np.testing.assert_array_equal(rows[:, 7], [1, 0, 0, -1])

    def test_alternative_outcomes_train_predictions_without_an_extra_ppo_sample(self):
        path = self.path(0)
        before = ppo.pack(self.state)
        args = self.state, [path], 11, Event()
        with self.assertRaisesRegex(ValueError, "alternative outcomes"):
            ppo.update(*args, extended=True, tactical=True)
        path.contrast = replace(path.contrast, other_outcomes=tuple(path.outcomes[1]))
        first, report = ppo.update(*args, extended=True, tactical=True)
        path.contrast = replace(path.contrast, other_outcomes=(-1, 0, 0, 0, 0, 0, 0, *([-1]*6)))
        second, other = ppo.update(*args, extended=True, tactical=True)
        self.assertEqual(report, other)
        self.assertEqual(report["decisions"], 2)
        self.assertEqual(first.step, second.step)
        self.assertFalse(np.array_equal(first.critic, second.critic))
        self.assertEqual(ppo.pack(self.state), before)
        path.failed_alternative = True
        with self.assertRaises(ValueError):
            ppo.update(*args, extended=True, tactical=True)


class TacticalCheckpointTests(TestCase):
    setUp = test_v10_checkpoint.V10CheckpointTests.setUp
    save = test_v10_checkpoint.V10CheckpointTests.save
    spec = test_v10_checkpoint.V10CheckpointTests.spec

    def test_coverage_binds_prediction_settings_and_validates_previous_policy_on_save(self):
        state = ppo.upgrade_v10(self.old)
        options = dict(v10=True, focused=True, pairs=cf.counts([], weighted=True))
        first = self.save(state, [], **options)
        self.save(state, [first], **options)
        test_v10_checkpoint.V10CheckpointTests.assess(self, state)
        parent = dict(run_id=17, update=2, actor_sha256=sha256(act_policy.pack(state.actor)).hexdigest())
        self.save(state, [], run=18, source=parent, **options)
        source = dict(parent, via_run_id=18, via_update=1)
        settings = dict(v10=True, coverage=True, pairs=cf.counts([], coverage=True))
        before = self.checkpoint.path.read_bytes()
        for change in (dict(via_run_id=17), dict(via_update=2), dict(update=1), dict(actor_sha256="b"*64),
                       dict(via_update=True), dict(via_run_id=19), dict(via_run_id=11)):
            with self.assertRaises(ValueError):
                self.save(state, [], run=19, source=source | change, **settings)
        with self.assertRaises(ValueError):
            self.save(state, [], run=19, source=source, **options)
        self.assertEqual(self.checkpoint.path.read_bytes(), before)
        row = self.save(state, [], run=19, source=source, **settings)
        self.assertEqual(self.spec()["schema"], store.COVERAGE_SCHEMA)
        self.assertEqual(self.checkpoint.load()[2], [row])
        with patch.object(ppo, "PAIR_PREDICTION_STEP", .04), self.assertRaises(ValueError):
            self.checkpoint.load()
        with self.assertRaises(ValueError):
            self.save(state, [row], run=19, source=source, **options)
        with closing(self.checkpoint._connect()) as db, db:
            db.execute("UPDATE batches SET actor=? WHERE run=17 AND n=2", (b"broken",))
        self.assertIsNone(self.checkpoint.parent_policy(19, 1, source))
        self.assertEqual(self.checkpoint.load()[2], [row])

    def test_pre_trial_focused_history_can_advance_without_rewriting_the_first_record(self):
        state = ppo.upgrade_v10(self.old)
        settings = dict(v10=True, focused=True, pairs=cf.counts([], weighted=True))
        with patch.object(store, "RETURNING_HOSTS", store.PRE_TRIAL_HOSTS):
            first = self.save(state, [], **settings)
        self.assertEqual(self.spec()["area_hosts"], store.PRE_TRIAL_HOSTS)
        self.assertEqual(self.checkpoint.load()[2], [first])
        second = self.save(state, [first], **settings)
        self.assertEqual(self.spec()["area_hosts"], store.RETURNING_HOSTS)
        self.assertEqual(self.checkpoint.load()[2], [first, second])

    def test_abandonment_is_valid_and_separate_from_a_reserve(self):
        from tests.test_trial_confirmation import abandonment
        result = store._campaign_counts([abandonment(), dict(outcome="invalid")])
        self.assertEqual(result, dict(valid=1, invalid=1, abandoned=1, clears=1, act3=1, victories=0))

    def test_objective_lock_and_replay_budget(self):
        state = ppo.upgrade_v10(self.old)
        settings = dict(v10=True, tactical=True, pairs=cf.counts([], tactical=True))
        first = self.save(state, [], **settings)
        self.assertTrue(first["tactical"])
        spec = self.spec()
        self.assertEqual((spec["schema"], spec["replay"], spec["pairs_per_area"]), (19, cf.TACTICAL, 6))
        self.assertEqual(spec["menu_lambda"], ppo.MENU_LAMBDA)
        with patch.object(ppo, "PAIR_PREDICTION_STEP", .123):
            with self.assertRaises(ValueError):
                self.checkpoint.load()
        with self.assertRaises(ValueError):
            self.save(state, [first], v10=True, focused=True, pairs=cf.counts([], weighted=True))
        self.assertEqual(self.checkpoint.load()[2], [first])
