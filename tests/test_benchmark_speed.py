"""Fast offline checks of benchmark timing evidence and worker boundaries."""

from contextlib import contextmanager
from copy import deepcopy
from itertools import product
from threading import Event
import unittest

from src.benchmark import config
from src.benchmark_worker import _batch
from tests.check_benchmark_speed import compare


def completed():
    spec = config()
    cases = [
        dict(network=n, seed=s, draw_seed=d, steps=43, targeted_plays=13, card_taken="TREMBLE",
             enemy_points=4, first_won=True, second_won=True, hp=[50, 30])
        for n, s, d in product(spec["networks"], spec["seeds"], spec["draws"])
    ]
    return dict(id=1, config=spec, status="completed", started=10, elapsed=100,
                cases=cases, opening_sha256={s: "a" * 64 for s in spec["seeds"]})


class SpeedTests(unittest.TestCase):
    def test_timing_requires_exact_results_independent_of_order(self):
        original = completed()
        fast = deepcopy(original)
        fast["elapsed"] = 10
        fast["cases"].reverse()
        self.assertEqual(compare(original, fast), 10)
        for field, value in (("hp", [51, 30]), ("enemy_points", 3), ("steps", 45),
                             ("card_taken", None), ("targeted_plays", 14)):
            changed = deepcopy(fast)
            changed["cases"][0][field] = value
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "Changed result"):
                compare(original, changed)
        for values in (dict(elapsed=0), dict(cases=fast["cases"][:-1]),
                       dict(cases=fast["cases"][:1] * 200), dict(status="interrupted"),
                       dict(opening_sha256={s: "b" * 64 for s in fast["opening_sha256"]})):
            with self.assertRaises(ValueError):
                compare(original, fast | values)

    def test_each_host_serves_fifty_distinct_cases_and_closes(self):
        lanes, reports, closed = [], [], []

        @contextmanager
        def launch():
            calls = []
            lanes.append(calls)

            def run(key):
                calls.append(key)
                s, d, n = key
                return dict(seed=s, draw_seed=d, network=n), s
            yield run
            closed.append(len(calls))

        spec = config()
        schedule = list(product(spec["seeds"], spec["draws"], spec["networks"]))
        _batch(schedule, 4, launch, lambda i, total, case: reports.append(i), Event())
        self.assertEqual(closed, [50] * 4)
        self.assertCountEqual([key for calls in lanes for key in calls], schedule)
        self.assertEqual(reports, list(range(1, 201)))

    def test_reject_wrong_cell_divergent_opening_cancel_and_shutdown_failure(self):
        for failure, error in (("wrong", ValueError), ("diverged", ValueError),
                               ("cancel", InterruptedError), ("shutdown", RuntimeError)):
            stop = Event()

            @contextmanager
            def launch():
                def run(key):
                    s, d, n = key
                    if failure == "cancel":
                        stop.set()
                    return dict(seed=s, draw_seed=d, network=99 if failure == "wrong" else n), (
                        str(n) if failure == "diverged" else "same")
                yield run
                if failure == "shutdown":
                    raise RuntimeError("shutdown")

            with self.subTest(failure=failure), self.assertRaises(error):
                _batch([("test", 0, 1), ("test", 0, 2)], 1, launch, lambda *a: None, stop)
