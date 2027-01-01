"""Worker sweep and replay process checks without starting a simulator."""
from contextlib import nullcontext, redirect_stdout
from io import StringIO
import json
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

from threadpoolctl import threadpool_info

from src import act_worker
from src.training import act_policy
from tests import benchmark_cpu as cpu


class EncoderTests(TestCase):
    def test_replay_blas_limit_is_local_to_the_spawned_process(self):
        before = threadpool_info()
        with act_worker._Lanes(None, 1, campaign=True) as lanes:
            report = lanes.replay_pool(b"actor").submit(threadpool_info).result(timeout=30)
        self.assertEqual(threadpool_info(), before)
        blas = [item for item in report if item["user_api"] == "blas"]
        if any(item["user_api"] == "blas" for item in before):
            self.assertTrue(blas)
        for item in blas:
            self.assertEqual(item["num_threads"], 1, item["internal_api"])

    def test_sweep_override_is_local_and_pool_reuse_respects_lane_count(self):
        for workers, override, expected in [(16, 6, 6), (16, None, 4), (2, None, 2)]:
            with (self.subTest(workers=workers, override=override),
                  patch.object(act_worker, "ProcessPoolExecutor") as create,
                  act_worker._Lanes(None, workers, campaign=True) as lanes):
                if override is not None:
                    lanes.replay_workers = override
                pool = lanes.replay_pool(b"first")
                self.assertIs(pool, lanes.replay_pool(b"later"))
                self.assertEqual(bytes(lanes.buffer), b"later")
                create.assert_called_once()
                self.assertEqual(create.call_args.kwargs["max_workers"], expected)

    def test_resize_joins_previous_pool_and_starts_every_new_encoder(self):
        lanes = Mock()
        old = lanes.encoders
        lanes.replay_pool.return_value.map.return_value = iter(())
        cpu._encoders(lanes, b"frozen", 6)
        old.shutdown.assert_called_once_with(wait=True)
        self.assertIsNone(lanes.encoders)
        self.assertEqual(lanes.replay_workers, 6)
        lanes.replay_pool.assert_called_once_with(b"frozen")
        self.assertEqual(len(lanes.replay_pool.return_value.map.call_args.args[1]), 6)


class PoolComparisonTests(TestCase):
    def setUp(self):
        self.state = SimpleNamespace(actor=act_policy.ActionPolicy(18))
        self.log = self.enterContext(redirect_stdout(StringIO()))
        self.enterContext(patch.object(act_worker, "CAMPAIGN_WORKERS", 16))
        self.enterContext(patch.object(act_worker, "_read_lease", return_value=nullcontext()))
        self.prepare = self.enterContext(patch.object(act_worker.bridge, "prepared", return_value=nullcontext()))
        self.enterContext(patch.object(cpu, "Resources")).return_value.view.return_value = {}
        self.enterContext(patch.object(cpu, "_encoders", side_effect=self.configure))
        self.enterContext(patch.object(cpu, "collect_panel", side_effect=self.panel))
        self.mismatch = False

    def configure(self, lanes, payload, size):
        lanes.replay_workers = size

    def panel(self, lanes, state, panel, digest):
        digest.update(bytes([panel, int(self.mismatch and lanes.replay_workers == 3)]))
        return dict(seconds=panel, worker_capacity=20, worker_busy=15)

    def test_equal_panels_exclude_cold_cost_even_with_rotated_pools(self):
        cpu.compare(None, self.state, [90, 4, 6], [16, 8], [4, 3])
        rows = [json.loads(line) for line in self.log.getvalue().splitlines()]
        warm = [r for r in rows if "warm" in r]
        self.assertEqual([(r["workers"], r["encoders"]) for r in warm], [(16, 4), (16, 3), (8, 3), (8, 4)])
        self.assertEqual([r["cold"]["seconds"] for r in rows if "cold" in r], [90, 90])
        self.assertEqual(len({r["digest"] for r in warm}), 1)
        self.assertTrue(all(r["warm_s"] == 5 and r["occupancy"] == .75 for r in warm))
        self.assertEqual(act_worker._Lanes.replay_workers, 4)

    def test_changed_trace_or_incorrect_reference_aborts_sweep(self):
        self.mismatch = True
        with self.assertRaisesRegex(ValueError, "trace mismatch"):
            cpu.compare(None, self.state, [1, 2], [8], [4, 3])
        with self.assertRaisesRegex(ValueError, "trace mismatch"):
            cpu.compare(None, self.state, [1, 2], [8], [4], expected="wrong")

    def test_out_of_range_counts_rejected_before_native_setup(self):
        for workers, encoders in (([17], [4]), ([8], [9]), ([8], [0]), ([], [4])):
            with self.assertRaisesRegex(ValueError, "worker counts"):
                cpu.compare(None, self.state, [1, 2], workers, encoders)
        self.prepare.assert_not_called()
