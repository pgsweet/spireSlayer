"""Offline checks for repeated pilot RPCs and cached map data."""

import json
from copy import deepcopy
from hashlib import sha256
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from src import ppo_profile
from src.training import act_map, act_policy
from src.training.act_one import _same_json
from tests.check_act_pilot import BUILD, play
from tests.check_divine_battle import run_worker
from tests.test_act_map import frame_for
from tests.test_act_policy import boss_trace, with_neow


class TransportTests(TestCase):
    def test_campaign_host_stage_ticks_are_exclusive_and_reset_between_replies(self):
        with TemporaryDirectory() as scratch, patch("tests.check_divine_battle.subprocess.Popen") as launch, \
                patch.dict("os.environ", SPIRE_PPO_TIMING="1"):
            worker = launch.return_value.__enter__.return_value
            worker.stdin = StringIO()
            times = [[1000, 200, *range(1, 21)], [300, 20, *([0] * 20)],
                     [2, 1, *([1] * 20)], [1000, 200, *([True] * 20)], [1, 1]]
            worker.stdout = StringIO("".join(json.dumps(dict(
                rpc=dict(id=str(i), ok=True, result={"closed": i == 5}), timing=ticks)) + "\n"
                for i, ticks in enumerate(times, 1)))
            worker.poll.return_value = worker.returncode = 0

            def diagnostic(call, wait):
                with ppo_profile.collect() as metrics:
                    for _ in range(4):
                        self.assertEqual(call("run_step"), {"closed": False})
                self.assertAlmostEqual(metrics["native_play"], 3e-7)
                self.assertAlmostEqual(metrics["native_end_turn"], 4e-7)
                self.assertAlmostEqual(metrics["native_hash"], 12e-7)
                self.assertAlmostEqual(metrics["native_capture"], 13e-7)
                self.assertAlmostEqual(metrics["native_construct"], 14e-7)
                self.assertAlmostEqual(metrics["native_event"], 16e-7)
                self.assertAlmostEqual(metrics["native_potion"], 20e-7)
                self.assertAlmostEqual(metrics["native"], 1300e-7)

            run_worker("engine", "dll", "project", diagnostic, scratch=Path(scratch), act=True, pooled=True)

    def test_separate_host_durations_do_not_enter_game_result_or_leak_between_calls(self):
        with TemporaryDirectory() as scratch, patch("tests.check_divine_battle.subprocess.Popen") as launch, \
                patch.dict("os.environ", SPIRE_PPO_TIMING="1"):
            worker = launch.return_value.__enter__.return_value
            worker.stdin = StringIO()
            worker.stdout = StringIO('{"rpc":{"id":"1","ok":true,"result":{"a":1}},"timing":[1000,200]}\n'
                                     '{"rpc":{"id":"2","ok":true,"result":{"b":2}},"timing":[2000,300]}\n'
                                     '{"rpc":{"id":"3","ok":true,"result":{"closed":true}},"timing":[1,1]}\n')
            worker.poll.return_value = worker.returncode = 0

            def diagnostic(call, wait):
                with ppo_profile.collect() as metrics:
                    self.assertEqual(call("hello"), {"a": 1})
                    self.assertEqual(call("run_step"), {"b": 2})
                self.assertAlmostEqual(metrics["native"], .0003)
                self.assertAlmostEqual(metrics["serialize"], .00005)
                self.assertIn("decode", metrics)
                self.assertGreaterEqual(metrics["decode"], 0)

            run_worker("engine", "dll", "project", diagnostic, scratch=Path(scratch), act=True, pooled=True)
            self.assertEqual(launch.call_args.kwargs["env"]["SPIRE_RPC_TIMING"], "1")

    def test_idle_assessment_pool_keeps_timeout_active_only_during_native_work(self):
        with TemporaryDirectory() as scratch, patch("tests.check_divine_battle.subprocess.Popen") as launch, \
                patch("tests.check_divine_battle.Timer") as timer:
            worker = launch.return_value.__enter__.return_value
            worker.stdin = StringIO()
            worker.stdout = StringIO('{"id":"1","ok":true,"result":{}}\n'
                                     '{"id":"2","ok":true,"result":{"closed":true}}\n')
            worker.poll.return_value = worker.returncode = 0
            timer.return_value.start.side_effect = lambda: active.append(True)
            timer.return_value.cancel.side_effect = lambda: active.append(False)
            active = []

            def diagnostic(call, wait):
                self.assertTrue(active[-1])
                call("hello")
                with wait():
                    self.assertFalse(active[-1])
                self.assertTrue(active[-1])

            run_worker("engine", "dll", "project", diagnostic, scratch=Path(scratch), act=True, pooled=True)
            self.assertFalse(active[-1])
            timer.assert_called_with(30, worker.kill)

    def test_reused_encoder_preserves_original_trace_bytes(self):
        for loss in (False, True):
            frames = with_neow(boss_trace(loss=loss))
            frames[0]["state_hash"] = 'test"雪'
            steps = iter(frames)

            def call(method, params=None):
                if method == "hello":
                    return dict(supported_subset="Ironclad A0 Act 1 pilot v2", game_build=BUILD,
                                server="sts2-native-sim-godot", protocol_version=1,
                                observation_schema_version=2, certifying=False,
                                methods=["hello", "run_reset", "run_step", "close"])
                return next(steps)

            reference = sha256()
            for frame in frames:
                action = frame["transition"].get("action_id")
                reference.update(json.dumps([action, frame["state_hash"], frame.get("enemy_outcomes")],
                                            sort_keys=True, allow_nan=False).encode())
            with patch("tests.check_act_pilot.verify_decision"):
                result = play(call, act_policy.policy(0), "test", 42)
            self.assertEqual(result["trace_sha256"], reference.hexdigest())

    def test_graph_cache_reuses_layout_but_not_history_or_legal_actions(self):
        act_map._graph.cache_clear()
        first, slots = act_map.encode_map(frame_for())
        original = first.copy()
        first.fill(-1)
        other, choices = act_map.encode_map(frame_for(0))
        restored, _ = act_map.encode_map(frame_for())
        self.assertEqual(act_map._graph.cache_info().hits, 2)
        self.assertNotEqual(slots, choices)
        self.assertFalse(np.array_equal(original, other))
        np.testing.assert_array_equal(restored, original)
        bad = frame_for()
        bad["legal_actions"].pop()
        with self.assertRaises(ValueError):
            act_map.encode_map(bad)

    def test_map_cache_validates_every_coordinate_before_lookup(self):
        frame = frame_for()
        original, _ = act_map.encode_map(frame)
        for invalid in (False, 0.0):
            for key in ("coord", "children"):
                bad = deepcopy(frame)
                point = bad["observation"]["map"]["points"][0]
                child = point["coord"] if key == "coord" else point["children"][0]
                child["col"] = invalid
                with self.assertRaises(ValueError):
                    act_map.encode_map(bad)
        frame["observation"]["map"]["points"][2]["point_type"] = "Elite"
        changed, _ = act_map.encode_map(frame)
        self.assertFalse(np.array_equal(original, changed))

    def test_nested_json_still_rejects_equal_but_differently_typed_values(self):
        original = [{"cost": 1, "name": "x", "choices": [0, False]}]
        self.assertTrue(_same_json(original, [{"name": "x", "choices": [0, False], "cost": 1}]))
        for values in ([False, False], [0, 0], [0.0, False], [0], [0, False, None]):
            self.assertFalse(_same_json(original, [dict(original[0], choices=values)]))
        self.assertFalse(_same_json(original, [dict(original[0], bad=True)]))
        self.assertFalse(_same_json(original, [dict(name="x", choices=[0, False], coins=1)]))
        self.assertFalse(_same_json({3: "x"}, {3: "x"}))
        with self.assertRaises(ValueError):
            _same_json([float("nan")], [float("nan")])

    def test_repeated_rpc_rejects_duplicate_fields_in_nested_results(self):
        with TemporaryDirectory() as scratch, patch("tests.check_divine_battle.subprocess.Popen") as launch:
            worker = launch.return_value.__enter__.return_value
            worker.stdin = StringIO()
            worker.stdout = StringIO('engine log\n{"id":"1","ok":true,"result":{"a":1}}\n'
                                     '{"id":"2","ok":true,"result":{"a":1,"a":2}}\n')
            worker.poll.return_value = 0

            def diagnostic(call):
                self.assertEqual(call("hello"), {"a": 1})
                call("run_step", {"action_id": '雪"\\'})

            with self.assertRaisesRegex(ValueError, "Duplicate JSON field"):
                run_worker("engine", "dll", "project", diagnostic, scratch=Path(scratch), act=True)
            self.assertEqual([json.loads(line) for line in worker.stdin.getvalue().splitlines()], [
                dict(id="1", method="hello", params={}),
                dict(id="2", method="run_step", params={"action_id": '雪"\\'}),
            ])
