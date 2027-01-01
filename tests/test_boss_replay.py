"""Late boss replay sampling and verification on synthetic campaigns only."""

from collections import Counter
from hashlib import sha256
from unittest import TestCase

import numpy as np

from src import act_worker
from src.training import act_policy, counterfactual as cf, ppo, rollout
from tests.test_combat_targets import battle
from tests.test_ppo_evaluation import boss_case
from tests.test_ppo_rollout import v1_packet


DELAYED_DRAW = 6  # Act 2 cards in Coverage, thirteenth Act 3 boss decision in Boss replay.


class BossReplayTests(TestCase):
    def test_balanced_restores_only_late_card_draws_and_keeps_all_other_targets(self):
        self.assertEqual(cf.BALANCED_REPLAY_PER_AREA, 6)
        counts = Counter()
        for draw in range(2400):
            forecast = cf.coverage_target(draw)
            boss = cf.Intervention(draw, cf.BOSS_REPLAY).target
            balanced = cf.Intervention(draw, cf.BALANCED_REPLAY).target
            if balanced != boss:
                self.assertEqual(balanced, forecast)
                self.assertEqual((balanced.kind, balanced.bucket, balanced.skip), ("room_reward_choice", "cards", 0))
                self.assertIn(balanced.act, (1, 2))
                self.assertEqual((boss.kind, boss.bucket, boss.act), ("combat_action", "Boss", 2))
                self.assertGreaterEqual(boss.skip, 12)
            if forecast.bucket == "cards":
                counts[forecast.act] += 1
                counts["kept", forecast.act] += balanced == forecast
            counts["boss"] += balanced.bucket == "Boss"
        for act, fraction in enumerate((.25, .75, .75)):
            self.assertAlmostEqual(counts["kept", act] / counts[act], fraction, delta=.08)
        self.assertAlmostEqual(counts["boss"] / 2400, 4.5 / 12, delta=.03)

    def test_preassigned_mix_keeps_coverage_draws_except_three_quarters_of_cards(self):
        counts = Counter()
        cards, delayed = set(), set()
        for draw in range(2400):
            old = cf.coverage_target(draw)
            plan = cf.Intervention(draw, cf.BOSS_REPLAY).target
            if old != plan:
                self.assertEqual(old.bucket, "cards")
                self.assertEqual(plan, cf.Target("combat_action", 2, plan.skip, "Boss"))
                self.assertGreaterEqual(plan.skip, 12)
                delayed.add(plan.skip)
                counts["delayed"] += 1
            else:
                counts[plan.bucket] += 1
                if plan.bucket == "cards":
                    cards.add(plan.act)
        self.assertEqual(cards, {0, 1, 2})
        self.assertEqual(min(delayed), 12)
        self.assertGreater(max(delayed), 24)
        for group in ("Boss", "delayed"):
            self.assertAlmostEqual(counts[group] / 2400, 3 / 12, delta=.03)
        for group in ("cards", "fight", "hp_1_4", "hp_5_8", "hp_9_12"):
            self.assertAlmostEqual(counts[group] / 2400, 1 / 12, delta=.02)
        self.assertAlmostEqual((counts["injured"] + counts["full"]) / 2400, 1 / 12, delta=.02)

    def test_delay_counts_only_act_three_boss_choices_and_never_backfills(self):
        draw = DELAYED_DRAW
        self.assertEqual(cf.coverage_target(draw), cf.Target("room_reward_choice", 1, 0, "cards"))
        fork = cf.Intervention(draw, cf.BOSS_REPLAY)
        self.assertEqual(fork.target, cf.Target("combat_action", 2, 12, "Boss"))
        obs = dict(visible=dict(floor=2), run=dict(act_index=2), decision=dict(kind="combat_action"))
        boss = [dict(point_type="Boss")]
        self.assertFalse(fork.matches(0, 1, "combat_action", obs, boss))
        self.assertFalse(fork.matches(1, 2, "combat_action", obs, [dict(point_type="Monster")]))
        self.assertFalse(fork.matches(2, 2, "rest_choice", obs, boss))
        for index in range(3, 15):
            self.assertFalse(fork.matches(index, 2, "combat_action", obs, boss))
        self.assertTrue(fork.matches(15, 2, "combat_action", obs, boss))
        self.assertFalse(fork.matches(16, 2, "combat_action", obs, boss))
        case = dict(draw=draw, acts=[{}, {}, dict(route=boss)])
        short = [(dict(observation=obs), "end", 0)] * 12
        self.assertIsNone(cf.verify(case, "", None, short, [], version=cf.BOSS_REPLAY))
        with self.assertRaisesRegex(ValueError, "Unexpected counterfactual result"):
            cf.verify(case, "", None, short, None, version=cf.BOSS_REPLAY)

    def test_packed_replays_use_forecast_evidence_and_bind_sampler_version(self):
        draw = DELAYED_DRAW
        actor = act_policy.V10Policy(31)
        digest = sha256(act_policy.pack(actor)).hexdigest()
        critic = ppo.initialize(actor).critic
        case = boss_case(act_worker.ACTION_POOL[0], draw, win=False)
        other = boss_case(case["seed"], draw, win=True)
        other["trace_sha256"] = other["acts"][-1]["trace_sha256"] = "b" * 64
        frame = battle(1)
        floor = len(case["route"]) + 1
        frame["observation"]["visible"]["floor"] = floor
        frame["observation"]["run"].update(act_index=2, act_floor=floor)
        obs = rollout._observation(frame["observation"], 2, context=True)
        slots = act_policy.encode_act(frame, act_index=2, campaign=True, model=actor).slots
        slot = cf.alternative(draw, slots, "end")

        def packet(result, last_action, *, first_action="end"):
            won = result["outcome"] == "victory"
            rows = [[obs, "end", 0, won, [int(won), result["hp"], 0], None] for _ in range(13)]
            rows[0][1] = first_action
            rows[-1][1:3] = last_action, result["fitness"]
            fights = [[len(rows) if i == 2 else 0, i, len(stage["route"]), stage["hp"], result["max_hp"]]
                      for i, stage in enumerate(result["acts"])]
            return v1_packet(result, digest, dict(fights=fights, rows=rows))

        trace = "c" * 64
        paired = [other, packet(other, slots[slot]), trace,
                  cf.binding(case, other, digest, trace, version=cf.BOSS_REPLAY)]

        control = packet(case, "end")

        def prepare(version=cf.BOSS_REPLAY):
            return ppo.prepare(case, digest, control, actor, critic, paired=paired, pair_version=version)

        path = prepare()
        self.assertEqual(len(path), 13)
        # Only the contrast carries the alternative. Training inputs, rewards
        # and control outcome labels must match the original unpaired rollout.
        baseline = ppo.prepare(case, digest, control, actor, critic)
        self.assertEqual((path.rewards, path.outcomes), (baseline.rewards, baseline.outcomes))
        for sample, expected in zip(path.samples, baseline.samples, strict=True):
            self.assertEqual((sample.action, sample.refs), (expected.action, expected.refs))
            for key in ("cols", "values", "mask"):
                np.testing.assert_array_equal(getattr(sample, key), getattr(expected, key))
        self.assertEqual((path.contrast.index, path.contrast.other), (12, slot))
        self.assertEqual((path.outcomes[12][0], path.contrast.other_outcomes[0]), (0, 1))
        counts = cf.counts([path], coverage=True)
        self.assertEqual(counts["attempted"], 2 * cf.BOSS_REPLAY_PER_AREA)
        for key in ("reached", "verified", "act3_bosses", "turn_flips", "hp_swings", "fight_flips"):
            self.assertEqual(counts[key], 1, key)
        paired[1] = packet(other, slots[slot], first_action=slots[slot])
        with self.assertRaisesRegex(ValueError, "Mismatched counterfactual history"):
            prepare()
        paired[1] = packet(other, slots[slot])
        # The same draw reaches the same boss decision under both samplers.
        # Require identical outcome evidence but reject cross-protocol packets.
        with self.assertRaisesRegex(ValueError, "Mismatched counterfactual evidence"):
            prepare(cf.BALANCED_REPLAY)
        paired[-1] = cf.binding(case, other, digest, trace, version=cf.BALANCED_REPLAY)
        self.assertEqual(prepare(cf.BALANCED_REPLAY).contrast, path.contrast)
        with self.assertRaisesRegex(ValueError, "Mismatched counterfactual evidence"):
            prepare()
        paired[-1] = cf.binding(case, other, digest, trace, version=cf.COVERAGE)
        with self.assertRaisesRegex(ValueError, "Mismatched counterfactual evidence"):
            prepare()
