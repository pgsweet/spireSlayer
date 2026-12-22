"""Deterministic regression tests for the optimized Act path without native dependencies."""

from contextlib import closing, contextmanager
from copy import deepcopy
from hashlib import sha256
from io import BytesIO
from itertools import product
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from threading import Event
from unittest import TestCase
from unittest.mock import patch

from src import act_training as training, act_worker as worker
from tests import check_act_speed as speed
from tests.test_act_training import batch
from tests.test_act_worker import result


class SpeedTests(TestCase):
    def test_snapshot_reads_frozen_weights_and_rejects_bad_or_missing_slots(self):
        directory = Path(self.enterContext(TemporaryDirectory()))
        path = training.Checkpoints(directory).path
        weights = [bytes([i]) for i in range(training.SIZE)]
        with closing(sqlite3.connect(path)) as db:
            db.execute("CREATE TABLE active (id,run,gen,spec)")
            db.execute("CREATE TABLE population (slot,model,digest)")
            db.execute("INSERT INTO active VALUES(1,7,357,?)", (training._json(training.CAMPAIGN_SPEC),))
            db.executemany("INSERT INTO population VALUES(?,?,?)",
                           [(i, data, sha256(data).digest()) for i, data in enumerate(weights)])
            db.commit()
            self.enterContext(patch.object(worker, "unpack_policy", side_effect=bytes))
            before = path.read_bytes()
            self.assertEqual(speed.snapshot(directory), (7, 358, weights))
            self.assertEqual(path.read_bytes(), before)
            with db:
                db.execute("UPDATE population SET model=X'FF' WHERE slot=24")
            with self.assertRaisesRegex(ValueError, "Invalid population"):
                speed.snapshot(directory)
            with db:
                db.execute("DELETE FROM population WHERE slot=24")
            with self.assertRaisesRegex(ValueError, "Incomplete population"):
                speed.snapshot(directory)

    def test_preflight_covers_every_map_and_draw_after_a_failed_batch(self):
        parents = [object()] * worker.NETWORKS
        calls = []

        def simulate(runtime, models, draw, progress, cancelled, *, seeds):
            self.assertIs(models, parents)
            calls.append((seeds, draw))
            if len(calls) == 1:
                raise worker.TrialFailure(seeds[0], draw, 3)
            return [dict(steps=1, seed=s, network=i, draw=draw)
                    for s, i in product(seeds, range(training.SIZE))]

        with patch.object(worker, "run_population", simulate), patch("builtins.print") as output:
            with self.assertRaisesRegex(RuntimeError, "1 incomplete batch"):
                speed.preflight(object(), 7, 358, parents)
        self.assertEqual(calls[0], (training.seed_pair(7, 358), 20358))
        self.assertCountEqual([(s, d) for seeds, d in calls for s in seeds],
                              product(worker.TRAINING_POOL, (20358, 21358, 22358, 23358)))
        self.assertIn("network #03", str(output.call_args_list))
        self.assertIn("1950 trials and 1950 steps", str(output.call_args_list))

    def test_preflight_rejects_invalid_results_without_retry(self):
        with patch.object(worker, "run_population", side_effect=ValueError("bad trace")) as run:
            with self.assertRaisesRegex(ValueError, "bad trace"):
                speed.preflight(object(), 7, 1000, [])
        run.assert_called_once()
        duplicate = dict(steps=1, seed=training.seed_pair(7, 1000)[0], network=0, draw=21000)
        with patch.object(worker, "run_population", return_value=[duplicate] * training.TOTAL):
            with self.assertRaisesRegex(ValueError, "Incomplete preflight"):
                speed.preflight(object(), 7, 1000, [])

    def test_grouped_rollover_parks_full_lane_and_preserves_all_trials(self):
        seeds = training.seed_pair(7, 1)
        self.enterContext(patch.object(worker.bridge, "verify_sources"))
        self.enterContext(patch.object(worker.bridge, "_host_digest", return_value="pin"))
        self.enterContext(patch.object(worker, "pack_policy", return_value=b"test"))
        with worker._Lanes(("root", "build", "pin"), 2, campaign=True) as lanes:
            calls = []
            def send(index, request):
                seed, draw, network, _, digest, _ = request
                calls.append(index)
                lanes.lanes[index]["count"] += 1
                case = result(seed, draw, network)
                stage = {k: case[k] for k in ("opening", "boss", "steps", "route", "hp",
                                              "elites", "damage_bonus", "trace_sha256", "fights")}
                case.update(clears=0, acts=[dict(stage, ancient="NEOW", act=1, kills=1, cleared=False)])
                return [case, digest]

            def batch_run():
                return worker.run_population(lanes, [None] * 25, 20001, lambda *_: None,
                                             Event(), seeds=seeds)

            lanes.lanes[1]["count"] = worker.LANE_LIMIT - 1
            with patch.object(lanes, "send", send), patch.object(lanes, "recycle", wraps=lanes.recycle) as recycle:
                first = batch_run()
                self.assertEqual(calls.count(1), 1)
                recycle.assert_not_called()
                second = batch_run()
                self.assertEqual(sorted(c.args[0] for c in recycle.call_args_list), [0, 1])
                expected = speed.campaign_digest(7, 1, first)
                self.assertEqual(speed.campaign_digest(7, 1, second[::-1]), expected)
                second[0]["trace_sha256"] = second[0]["acts"][0]["trace_sha256"] = "b" * 64
                self.assertNotEqual(speed.campaign_digest(7, 1, second), expected)
                with self.assertRaises(ValueError):
                    speed.campaign_digest(7, 1, second[:-1])

    def test_comparison_rejects_result_or_trace_changes_and_incomplete_work(self):
        rows = batch(20001)
        speed.compare(rows, rows[::-1])
        for changes in (dict(trace_sha256="b" * 64), dict(relics=["DIFFERENT"]),
                        dict(fitness=300), dict(steps=30)):
            other = deepcopy(rows)
            other[0].update(changes)
            with self.assertRaises(ValueError):
                speed.compare(rows, other)
        for other in (rows[:-1], rows[:-1] + [rows[0]]):
            with self.assertRaises(ValueError):
                speed.compare(rows, other)

    def test_binary_transport_has_exact_boundaries(self):
        header = [worker.SEEDS[0], 7, 1, worker.act.VERSION, "a" * 64]
        payload = b"\n" * worker.POLICY_BYTES
        encoded = json.dumps(header).encode() + b"\n" + payload
        stream = BytesIO(encoded * 2)
        for _ in range(2):
            self.assertEqual(worker.read_request(stream), [*header, payload])
        self.assertIsNone(worker.read_request(stream))
        for invalid in (encoded[:-1], b" " * 512 + encoded, b"{}\n"):
            with self.assertRaises(ValueError):
                worker.read_request(BytesIO(invalid))

    def test_reuse_rollover_and_cancellation(self):
        counts, closed = [], []

        @contextmanager
        def launch(root, directory, *, act, pooled, campaign):
            self.assertFalse(campaign)
            self.assertTrue(act and pooled)
            index = len(counts)
            counts.append(0)

            def send(message):
                seed, draw, network, _, digest, data = message
                self.assertIsInstance(data, bytes)
                counts[index] += 1
                return [result(seed, draw, network), digest]

            yield send
            closed.append(index)

        self.enterContext(patch.object(worker.bridge, "_lane", launch))
        self.enterContext(patch.object(worker.bridge, "verify_sources"))
        self.enterContext(patch.object(worker.bridge, "_host_digest", return_value="pin"))
        self.enterContext(patch.object(worker, "pack_policy", return_value=b"test"))
        stop = Event()
        with worker._Lanes(("root", "build", "pin"), 1) as runtime:
            for draw in (1, 2):
                cases = worker.run_population(runtime, [None] * 25, draw, lambda *_: None, stop)
                self.assertEqual(len({(c["network"], c["seed"]) for c in cases}), 50)
            self.assertEqual(counts, [64, 36])
            self.assertEqual(closed, [0])
            with self.assertRaises(InterruptedError):
                worker.run_population(runtime, [None] * 25, 3, lambda *_: stop.set(), stop)
        self.assertEqual(counts, [64, 37])
        self.assertEqual(closed, [0, 1])
