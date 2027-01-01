"""PPO performance accounting with a deterministic wall clock."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from src import ppo_profile as profile


class PerformanceTests(TestCase):
    def setUp(self):
        self.seconds = 0
        self.enterContext(patch.object(profile, "perf_counter", side_effect=lambda: self.seconds))
        self.folder = Path(self.enterContext(TemporaryDirectory()))
        self.job = profile.Profile(self.folder, 10, 25, 100, interval=25, campaign_interval=100, extended=True)

    def update(self, index, seconds):
        with self.job.measure("update", index):
            profile.record("games", 40)
            profile.record("decisions", 1000)
            profile.record("rollout", 4)
            profile.record("worker_capacity", 48)
            profile.record("worker_busy", 36)
            profile.record("attempts", 41)
            profile.record("replay_wait", .5)
            profile.record("replay", 23)
            with profile.timed("learning"):
                self.seconds += 2
            self.seconds += seconds - 2

    def test_time_accounting_cold_warm_and_interrupted_update(self):
        self.assertIsNone(self.job.view()["eta_s"])
        with self.job.measure("setup", 25):
            self.seconds += 5
        self.update(26, 14)
        self.update(27, 10)
        with self.assertRaises(InterruptedError), self.job.measure("update", 28):
            self.seconds += 3
            self.assertEqual(self.job.view()["eta_s"], 73 * 10 - 3)
            profile.record("games", 99)
            raise InterruptedError
        self.job.finish("cancelled")
        self.seconds += 10
        view = self.job.view()
        self.assertEqual(view["updates"], 2)
        self.assertEqual(view["elapsed_s"], 32)
        self.assertIsNone(view["eta_s"])
        self.assertEqual(view["p95_s"], 14)
        self.assertEqual(view["latest_s"], 10)
        self.assertEqual(view["mean_s"], 12)
        self.assertEqual(view["first_s"], 14)
        self.assertEqual(view["warm_mean_s"], 10)
        self.assertEqual(view["games_per_min"], 200)
        self.assertEqual(view["decisions_per_s"], 2000 / 24)
        self.assertEqual(view["detail"]["worker_pct"], 75)
        self.assertEqual(view["detail"]["trial_mean"], 36 / 41)
        self.assertEqual(view["phases"], dict(rollout=4, replay_wait=.5, learning=2, save=0, other=5.5))
        events = [json.loads(line) for line in self.job.log.read_text().splitlines()]
        self.assertFalse(events[-2]["complete"])
        self.assertEqual(events[-1]["summary"], view)

    def test_resumed_evaluation_does_not_cancel_future_evaluation_budget(self):
        with self.job.measure("evaluation", 25):
            with profile.timed("act1"):
                self.seconds += 7
        self.update(26, 10)
        self.assertTrue(self.job.view()["eta_partial"])
        self.assertEqual(self.job.view()["eta_s"], 74 * 10 + 2 * 7)
        for n in range(27, 51):
            self.update(n, 10)
        with self.job.measure("evaluation", 50):
            self.seconds += 2
            self.assertEqual(self.job.view()["evaluation_s"], 9)
            self.assertEqual(self.job.view()["eta_s"], 50 * 10 + 2 * 7 - 2)
        self.assertEqual(self.job.view()["eta_s"], 50 * 10 + 4.5)
        self.assertEqual(self.job.view()["evaluation_s"], 9)
        self.assertEqual(self.job.view()["evaluation_parts"], {"act1": 7})

    def test_log_error_does_not_prevent_completion(self):
        self.job.log.mkdir()
        with self.assertLogs("src.ppo_profile", "WARNING"):
            self.update(26, 10)
        self.job.finish("completed")
        self.assertEqual(self.job.view()["updates"], 1)

    def test_native_delays_are_counted_only_on_their_own_actions(self):
        with profile.collect() as timing:
            for kind, ticks in (("choice", 100000), ("choice", 99999), ("end_turn", 400000)):
                stages = [0] * len(profile.NATIVE_STAGES)
                stages[profile.NATIVE_STAGES.index("native_" + kind)] = ticks
                profile.record_rpc([ticks, 0, *stages], 0)
        self.assertEqual(timing["choice_calls"], 2)
        self.assertEqual(timing["slow_choices"], 1)
        self.assertEqual(timing["turn_calls"], 1)
        self.assertEqual(timing["slow_turns"], 1)
        self.assertAlmostEqual(timing["slow_choice_s"], .01)
        self.assertAlmostEqual(timing["slow_turn_s"], .04)
        row = dict(timing, simulation=1, inference=.5, encoding=.2, packet=.1)
        self.assertIsNotNone(profile.worker_metrics(row))
        for corrupt in (dict(slow_choices=3), dict(turn_calls=.5), dict(slow_turn_s=1), dict(slow_turns=0)):
            self.assertIsNone(profile.worker_metrics(row | corrupt))

    def test_paired_times_are_separate_and_cannot_inject_parent_counters(self):
        first = dict(simulation=1, inference=.5, encoding=.2, packet=.1)
        second = dict(first, simulation=2)
        combined = profile.pair_metrics([first, second], played=True)
        self.assertEqual(combined["simulation"], 3)
        self.assertEqual(combined["pair_base_simulation"], 1)
        self.assertEqual(combined["pair_alt_simulation"], 2)
        self.assertEqual(combined["pair_alt_games"], 1)
        single = profile.pair_metrics([first], played=False)
        self.assertEqual(single["pair_alt_games"], 0)
        self.assertEqual(single["simulation"], 1)
        for bad in (None, [], [first], [first, second, second], [first, dict(second, save=1)]):
            self.assertIsNone(profile.pair_metrics(bad, played=True))
        self.assertIsNone(profile.pair_metrics([first, second], played=False))

    def test_only_bounded_worker_data_and_local_counters_are_used(self):
        row = dict(simulation=1, inference=.5, encoding=.2, packet=.1)
        self.assertEqual(profile.worker_metrics(row), row)
        detailed = dict(row, native=.5, serialize=.25, decode=.125)
        self.assertEqual(profile.worker_metrics(detailed), dict(detailed, transport=.125))
        stages = dict.fromkeys(profile.NATIVE_STAGES, 0.0)
        stages.update(native_play=.25, native_end_turn=.125)
        full = dict(detailed, **stages)
        self.assertEqual(profile.worker_metrics(full), dict(full, transport=.125, native_other=.125))
        self.assertIsNone(profile.worker_metrics(dict(full, native_hash=.25)))
        self.assertIsNone(profile.worker_metrics(dict(full, native_hash=False)))
        self.assertIsNone(profile.worker_metrics(dict(detailed, native_play=.1)))
        self.assertNotIn("transport", detailed)
        self.assertIsNone(profile.worker_metrics(dict(row, native=.1)))
        self.assertIsNone(profile.worker_metrics(dict(detailed, decode=True)))
        self.assertIsNone(profile.worker_metrics(dict(detailed, native=.9)))
        for bad in [None, [], {}, dict(row, save=1), *(dict(row, simulation=x)
                    for x in (-1, True, "0", float("inf"), float("nan"), 86401))]:
            self.assertIsNone(profile.worker_metrics(bad))
        with profile.collect() as parent:
            profile.record("trial_max", 5)
            with profile.collect() as child:
                profile.record("trial_max", 9)
            profile.record("trial_max", 2)
        self.assertEqual(parent, {"trial_max": 5})
        self.assertEqual(child, {"trial_max": 9})
        self.assertFalse(profile.active())
