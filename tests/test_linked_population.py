"""Shared-scenario checks with synthetic worker replies only."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from itertools import product
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier, Event, get_ident
import unittest
from unittest.mock import Mock, patch

import numpy as np

from tests.check_linked import check as single
from tests.check_linked_population import SEEDS, check, evaluate
from tests.linked_diagnostic import _draws
from tests.test_two_fights import trace


def simulated(*, seed, draw_seed, network, phased, card=None, reference=None):
    frames = trace(skip=network == 0, loss=network == 2)
    for frame in frames:
        frame["observation"]["run"]["seed"] = seed
        for action in frame["legal_actions"]:
            if action["kind"] == "play_card":
                action["parameters"]["target_id"] = 1
    if network == 1:
        frames = frames[:3]
        end = frames[-1]
        end["terminated"] = end["observation"]["terminal"] = True
        end["observation"]["decision"]["kind"] = "terminal"
        end["legal_actions"].clear()
        end["scoring_features"]["current_hp"] = 0
        end["observation"]["combat"]["creatures"][0].update(hp=0, alive=False)
    return frames


class PopulationTests(unittest.TestCase):
    def test_cli_reuses_one_build_and_bounds_submissions(self):
        submitted = completed = 0

        class Pool(ThreadPoolExecutor):
            def submit(self, *args, **kwargs):
                nonlocal submitted
                submitted += 1
                if submitted - completed > 2:
                    raise AssertionError("Submitted more than two outstanding cases")
                return super().submit(*args, **kwargs)

        def progress(index, total, case):
            nonlocal completed
            completed = index

        with (patch("tests.check_linked_population.ThreadPoolExecutor", Pool),
              patch("tests.check_linked_population._progress", progress),
              patch("tests.check_linked_population.linked_workers",
                    return_value=nullcontext(simulated)) as build):
            check(None, networks=[0, 1], draws=list(range(16)), workers=2)
        build.assert_called_once_with(None)
        self.assertEqual((submitted, completed), (64, 64))

    def test_parallel_completion_progress_and_stable_report(self):
        networks = [0, 1, 2, 3]
        caller = get_ident()
        started = Barrier(4, timeout=5)
        release = Event()
        seen = []

        def execute(**kwargs):
            if kwargs["seed"] == SEEDS[0] and "reference" not in kwargs:
                started.wait()
                if kwargs["network"] != 3:
                    self.assertTrue(release.wait(5))
            return simulated(**kwargs)

        def progress(index, total, case):
            release.set()
            self.assertEqual(get_ident(), caller)
            self.assertEqual((index, total), (len(seen) + 1, 8))
            seen.append((case["seed"], case["network"]))

        report = evaluate(execute, networks=networks, draws=[42], workers=4,
                          repeat=True, progress=progress)
        self.assertEqual(seen[0], (SEEDS[0], 3))
        self.assertCountEqual(seen, product(SEEDS, networks))
        self.assertEqual(report, evaluate(simulated, networks=networks, draws=[42], repeat=True))

    def test_cancel_stops_refill_and_suppresses_late_progress(self):
        cancelled = Event()
        started = Barrier(2, timeout=5)
        calls, updates = [], []

        def execute(**kwargs):
            calls.append(kwargs["network"])
            started.wait()
            if kwargs["network"] == 0:
                self.assertTrue(cancelled.wait(5))
            return simulated(**kwargs)

        def progress(index, total, case):
            updates.append(index)
            cancelled.set()

        for _ in range(2):  # Second call starts already cancelled.
            with self.assertRaises(InterruptedError):
                evaluate(execute, networks=[0, 1, 2], draws=[0], workers=2,
                         progress=progress, cancelled=cancelled.is_set)
        self.assertCountEqual(calls, [0, 1])
        self.assertEqual(updates, [1])

    def test_cancel_during_case_prevents_replay(self):
        cancelled = Event()

        def stop(**kwargs):
            cancelled.set()
            return simulated(**kwargs)

        execute = Mock(side_effect=stop)
        with self.assertRaises(InterruptedError):
            evaluate(execute, networks=[0, 1], draws=[42], repeat=True, cancelled=cancelled.is_set)
        execute.assert_called_once()

    def test_parallel_failures_stop_submission_and_keep_case_context(self):
        started = Barrier(2, timeout=5)

        def fail(**kwargs):
            started.wait()
            raise TimeoutError(str(kwargs["network"]))

        execute = Mock(side_effect=fail)
        with self.assertRaises(TimeoutError) as error:
            evaluate(execute, networks=[0, 1, 2], draws=[42], workers=2)
        self.assertIn(f"SPIRETEST1, draw 42, network {error.exception} after 0/6 trials",
                      error.exception.__notes__[0])
        self.assertEqual(execute.call_count, 2)

    def test_dashboard_schedule_only_and_worker_bounds(self):
        draws = [0, 1, 42, 73]
        with patch("tests.check_linked_population.linked_workers") as build:
            with self.assertRaises(ValueError):
                check(None, networks=list(range(25)), draws=draws, repeat=False)
            build.assert_not_called()
        execute = Mock(side_effect=simulated)
        for workers in (0, -1, 5, True, 2.0):
            with self.subTest(workers=workers), self.assertRaises(ValueError):
                evaluate(execute, networks=[0, 1], draws=[0], workers=workers)
        for networks, seeds in ((list(range(1, 26)), draws), (list(range(25)), [0, 1, 42, 74])):
            with self.assertRaises(ValueError):
                evaluate(execute, networks=networks, draws=seeds, workers=4)
        execute.assert_not_called()
        report = evaluate(execute, networks=range(25), draws=draws, workers=4)
        self.assertEqual(execute.call_count, 200)
        self.assertFalse(report["repeat"])
        self.assertEqual([(c["seed"], c["draw_seed"], c["network"]) for c in report["cases"]],
                         list(product(SEEDS, draws, range(25))))

    def test_phase_draws_ignore_earlier_fight_length_and_preserve_legacy_stream(self):
        a, b, c = _draws(42, phased=True)
        x, y, z = _draws(42, phased=True)
        self.assertNotEqual(a.random(), np.random.default_rng(42).random())
        a.random(80)
        x.random(2)
        np.testing.assert_array_equal(b.random(3), y.random(3))
        self.assertNotEqual(c.random(), b.random())
        z.random()
        np.testing.assert_array_equal(c.random(5), z.random(5))
        legacy = [rng.random() for rng in _draws(42, phased=False)]
        np.testing.assert_array_equal(legacy, np.random.default_rng(42).random(3))

    def test_cartesian_product_and_replay_without_double_credit(self):
        execute = Mock(side_effect=simulated)
        report = evaluate(execute, networks=[0, 1, 2], draws=[0, 42], repeat=True)
        self.assertEqual(execute.call_count, 24)
        expected = list(product(SEEDS, (0, 42), (0, 1, 2)))
        for i, (seed, draw, network) in enumerate(expected):
            original, replay = execute.call_args_list[2 * i:2 * i + 2]
            self.assertEqual(original.kwargs, dict(seed=seed, draw_seed=draw, network=network,
                                                   card=None, phased=True))
            self.assertEqual(replay.kwargs, dict(original.kwargs, reference=simulated(**original.kwargs)))
        self.assertEqual(report["trials"], 12)
        self.assertEqual(set(report["opening_sha256"]), set(SEEDS))
        self.assertEqual(len(set(report["opening_sha256"].values())), len(SEEDS))
        self.assertEqual(len(report["cases"]), 12)
        self.assertEqual([c["enemy_points"] for c in report["candidates"]], [12, 4, 8])
        self.assertEqual(report["enemy_points"], 24)
        self.assertEqual(report["tied_candidates"], 0)
        for key in ("first_losses", "second_losses", "both_won", "card_takes", "card_skips"):
            self.assertEqual(report[key], 4)
        self.assertEqual([s["distinct_scores"] for s in report["scenarios"]], [3] * 4)

    def test_equal_points_remain_tied_despite_reward_choices(self):
        report = evaluate(simulated, networks=[0, 3, 2], draws=[42])
        self.assertEqual(report["distinct_totals"], 2)
        self.assertEqual(report["tied_candidates"], 2)
        self.assertEqual(report["card_skips"], 2)
        self.assertEqual(report["card_takes"], 4)

    def test_reject_bad_schedule_before_build(self):
        with patch("tests.check_linked_population.linked_workers") as build:
            for networks, draws in (([], [0]), ([1], [0]), ([1, 1], [0]), ([0, False], [0]),
                                    ([1, 2], []), ([1, 2], [2, 2]), ([1, 2], [-1]),
                                    ([1, 2], [2**32]), ([1, 2], list(range(17)))):
                with self.subTest(networks=networks, draws=draws), self.assertRaises(ValueError):
                    check(None, networks=networks, draws=draws, repeat=False)
            build.assert_not_called()

    def test_opening_must_match_across_draws_and_networks_even_without_replay(self):
        for index, key in ((0, "state_hash"), (1, "observation"), (1, "scoring_features")):
            def changed(**kwargs):
                frames = simulated(**kwargs)
                if kwargs["draw_seed"] or kwargs["network"] == 2:
                    if key == "state_hash":
                        frames[index][key] = "other"
                    else:
                        frames[index][key]["extra"] = 1
                return frames

            for networks in ([0, 2], [0, 3]):
                with self.subTest(index=index, key=key, networks=networks), self.assertRaisesRegex(
                        ValueError, "Opening diverged"):
                    evaluate(changed, networks=networks, draws=[0, 1])

    def test_failed_replay_preserves_last_complete_report_and_stops(self):
        def diverge(**kwargs):
            frames = simulated(**kwargs)
            if kwargs["network"] == 2 and "reference" in kwargs:
                frames[-1]["state_hash"] = "diverged"
            return frames

        with TemporaryDirectory() as directory:
            output = Path(directory) / "report.json"
            with patch("tests.check_linked_population._progress"), patch(
                    "tests.check_linked_population.linked_workers", return_value=nullcontext(simulated)):
                report = check(None, networks=[0, 2], draws=[0], repeat=False, output=output)
            self.assertEqual(json.loads(output.read_text()), report)
            execute = Mock(side_effect=diverge)
            with patch("tests.check_linked_population._progress"), patch(
                    "tests.check_linked_population.linked_workers", return_value=nullcontext(execute)):
                with self.assertRaisesRegex(ValueError, "diverged"):
                    check(None, networks=[0, 2], draws=[0], repeat=True, output=output)
            self.assertEqual(execute.call_count, 4)
            self.assertEqual(json.loads(output.read_text()), report)
            self.assertEqual(list(Path(directory).iterdir()), [output])

    def test_unavailable_worker_is_not_a_loss_or_retry(self):
        execute = Mock(side_effect=TimeoutError)
        with self.assertRaises(TimeoutError) as error:
            evaluate(execute, networks=[1, 2], draws=[0])
        self.assertIn("SPIRETEST1, draw 0, network 1 after 0/4 trials", error.exception.__notes__[0])
        execute.assert_called_once()

    def test_complete_trace_for_wrong_seed_is_invalid(self):
        def wrong_seed(**kwargs):
            return simulated(**(kwargs | {"seed": SEEDS[1]}))

        with self.assertRaisesRegex(ValueError, "Wrong game seed"):
            evaluate(wrong_seed, networks=[0, 1], draws=[42])

    def test_single_command_still_returns_the_same_case(self):
        with patch("tests.check_linked.linked_workers", return_value=nullcontext(simulated)):
            result = single(None, seed=SEEDS[0], network=0, card=None, draw_seed=42, repeat=True,
                            phased=True)
        self.assertEqual(result, evaluate(simulated, networks=[0, 1], draws=[42], repeat=True)["cases"][0])
