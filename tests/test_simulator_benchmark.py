"""Frozen collection gates. No native process or checkpoint required."""

from contextlib import nullcontext, redirect_stdout
from io import StringIO
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from src import act_worker, ppo_profile
from src.training import act_policy
from tests import benchmark_simulator as benchmark


class SimulatorBenchmarkTests(TestCase):
    def setUp(self):
        self.state = SimpleNamespace(actor=act_policy.ActionPolicy(12), critic=None)
        self.panels = [[[(seed, i)], [(seed, i + 10)]] for i, seed in enumerate(("a", "b", "c"))]
        self.enterContext(redirect_stdout(StringIO()))
        self.enterContext(patch.object(act_worker, "prepared", return_value=nullcontext(object())))
        self.enterContext(patch.object(act_worker, "run_rollouts", side_effect=self.collect))
        self.trace = "1" * 64
        self.missing = False

    def collect(self, lanes, model, pairs, report, stop, *, reserves, critic):
        seed, draw = pairs[0]
        ppo_profile.record("rollout", [40, 3, 5][draw])
        ppo_profile.record("replay_wait", 1)
        ppo_profile.record("attempts", 2 if draw == 1 else 1)
        if self.missing:
            return []
        if draw == 1:
            seed, draw = reserves[0][0]
        return [(dict(seed=seed, draw=draw, steps=50, trace_sha256=self.trace), None)]

    def test_cold_cost_and_reserves_are_separate_from_warm_throughput(self):
        report = benchmark.measure(None, self.state, self.panels)
        self.assertEqual(report["cold_s"], 41)
        self.assertEqual(report["warm_mean_s"], 5)
        self.assertEqual(report["warm_steps_s"], 10)
        self.assertEqual(report["retries"], 1)
        self.assertEqual(benchmark.measure(None, self.state, self.panels,
                                           expected=report["digest"])["digest"], report["digest"])
        self.trace = "2" * 64
        with self.assertRaisesRegex(ValueError, "trace mismatch"):
            benchmark.measure(None, self.state, self.panels, expected=report["digest"])

    def test_incomplete_collection_must_not_report_a_speedup(self):
        self.missing = True
        with self.assertRaisesRegex(ValueError, "Incomplete campaign panel"):
            benchmark.measure(None, self.state, self.panels)
