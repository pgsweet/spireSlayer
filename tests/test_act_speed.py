"""Deterministic regression tests for the optimized Act path without native dependencies."""

from contextlib import closing, contextmanager
from copy import deepcopy
from hashlib import sha256
from io import BytesIO
from itertools import product
import json
import os
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from threading import Event
from unittest import TestCase, skipUnless
from unittest.mock import patch

from src import act_training as training, act_worker as worker
from src.training.campaign_metrics import Metrics
from tests import check_act_speed as speed
from tests.test_act_training import batch
from tests.test_act_worker import result


def campaign_case(seed, draw, network, *, track=False):
    case = result(seed, draw, network)
    stage = {k: case[k] for k in ("opening", "boss", "steps", "route", "hp",
                                  "elites", "damage_bonus", "trace_sha256", "fights")}
    case.update(clears=0, acts=[dict(stage, ancient="NEOW", act=1, kills=1, cleared=False)])
    if track:
        case["metrics"] = dict(Metrics().summary(), floors=[[1]], held=[["R"]])
    return case


class SpeedTests(TestCase):
    def test_generation_498_long_act_uses_campaign_budget(self):
        case = campaign_case("SPIRETRAIN06", 20498, 0, track=True)
        for steps in (1650, 4800):
            case["steps"] = case["acts"][0]["steps"] = steps
            worker.validate_case(case)
        case["steps"] = case["acts"][0]["steps"] = 4801
        with self.assertRaisesRegex(ValueError, "step budget"):
            worker.validate_case(case)

    def test_pilot_and_assessment_keep_the_single_act_limit(self):
        for holdout, seed in ((False, "SPIRETRAIN06"), (True, worker.HOLDOUTS[0])):
            case = result(seed, 20498, 0)
            case["steps"] = 1600
            worker.validate_case(case, holdout=holdout)
            case["steps"] += 1
            with self.assertRaisesRegex(ValueError, "step budget"):
                worker.validate_case(case, holdout=holdout)

    def test_campaign_limit_is_shared_across_acts(self):
        from src.campaign import training_case
        case = campaign_case("SPIRETRAIN06", 20498, 0)
        second = case["acts"][0]
        second.update(act=2, ancient="OTHER", steps=4800)
        route = [dict(row=i, col=3, point_type="Boss" if i == 16 else "Monster") for i in range(1, 17)]
        first = dict(second, act=1, ancient="NEOW", cleared=True, hp=10, steps=3100, route=route)
        case.update(acts=[first, second], steps=4800)
        worker.validate_case(training_case(case))
        case["steps"] = second["steps"] = 4801
        with self.assertRaisesRegex(ValueError, "step budget"):
            worker.validate_case(training_case(case))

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
            self.assertEqual(speed.snapshot(directory), (7, 358, weights, False))
            self.assertEqual(path.read_bytes(), before)
            model = training.act_policy.policy(1, embeddings=True)
            for adaptive in (False, True):
                with db:
                    spec = training._json(training.campaign_spec(adaptive, True))
                    db.execute("UPDATE active SET spec=?", (spec,))
                before = path.read_bytes()
                with self.assertRaisesRegex(ValueError, "policy"):
                    speed.snapshot(directory)
                with patch.object(worker, "unpack_policy", return_value=model):
                    self.assertEqual(speed.snapshot(directory), (7, 358, [model] * training.SIZE, adaptive))
                self.assertEqual(path.read_bytes(), before)
            with db:
                db.execute("UPDATE active SET spec=?", (training._json(training.SPEC),))
            with self.assertRaisesRegex(ValueError, "campaign"):
                speed.snapshot(directory)
            with db:
                db.execute("UPDATE active SET spec=?", (training._json(training.campaign_spec(True, False)),))
            self.assertEqual(speed.snapshot(directory), (7, 358, weights, True))
            with db:
                db.execute("UPDATE population SET model=X'FF' WHERE slot=24")
            with self.assertRaisesRegex(ValueError, "Invalid population"):
                speed.snapshot(directory)
            with db:
                db.execute("DELETE FROM population WHERE slot=24")
            with self.assertRaisesRegex(ValueError, "Incomplete population"):
                speed.snapshot(directory)

    def test_archive_preflight_handles_partial_block_and_stage_boundaries(self):
        for n in (101, 249, 250, 251, 400, 401):
            calls = []

            def simulate(runtime, models, draw, progress, cancelled, *, seeds):
                calls.append((seeds, draw))
                return [dict(steps=1, seed=s, network=0, draw=draw) for s in seeds]

            with patch.object(worker, "run_population", simulate), patch("builtins.print"):
                speed.preflight(object(), 7, n, [object()], adaptive=True, archive=True)
            self.assertEqual(calls[0][0], training.generation_seeds(7, n, True, archive=True))
            self.assertCountEqual([s for seeds, d in calls if d == 20000+n for s in seeds], worker.TRAINING_POOL)

    def test_curriculum_preflight_and_digest_use_the_actual_reward_pair(self):
        exposure = tuple(range(20))
        pair = training.curriculum.reward_pair(7, 11, exposure)
        calls = []

        def simulate(runtime, models, draw, progress, cancelled, *, seeds):
            calls.append((seeds, draw))
            return [dict(steps=1, seed=s, network=0, draw=draw) for s in seeds]

        with patch.object(worker, "run_population", simulate), patch("builtins.print"):
            speed.preflight(object(), 7, 11, [object()], archive=True, exposure=exposure)
        self.assertEqual(calls[0], (pair, 20011))
        self.assertCountEqual([s for seeds, draw in calls if draw == 20011 for s in seeds], worker.TRAINING_POOL)
        cases = [campaign_case(s, 20011, i, track=True) for s, i in product(pair, range(25))]
        self.assertEqual(len(speed.campaign_digest(7, 11, cases, archive=True, exposure=exposure)), 64)
        with self.assertRaises(ValueError):
            speed.campaign_digest(7, 11, cases, archive=True)

    def test_adaptive_preflight_keeps_upcoming_batch_and_covers_each_map_once_per_draw(self):
        for n, width in [(100, 2), (101, 5), (300, 5), (301, 10), (600, 10), (601, 20), (1000, 20)]:
            calls = []

            def simulate(runtime, models, draw, progress, cancelled, *, seeds):
                self.assertEqual(len(seeds), width)
                calls.append((seeds, draw))
                return [dict(steps=1, seed=s, network=i, draw=draw)
                        for s, i in product(seeds, range(training.SIZE))]

            with self.subTest(generation=n), patch.object(worker, "run_population", simulate), \
                    patch("builtins.print") as output:
                speed.preflight(object(), 7, n, [object()] * training.SIZE, adaptive=True)
                self.assertEqual(calls[0], (training.generation_seeds(7, n, True), 20000 + n))
                draws = [20000 + n + 1000 * i for i in range(4)]
                self.assertCountEqual([(s, d) for seeds, d in calls for s in seeds],
                                      product(worker.TRAINING_POOL, draws))
                self.assertIn("2000 trials and 2000 steps", str(output.call_args_list))

    def test_replay_next_checks_adaptive_digest_across_lane_recycling(self):
        seeds = training.generation_seeds(7, 601, True)
        rows = [campaign_case(s, 20601, i, track=True) for s, i in product(seeds, range(training.SIZE))]
        expected = sha256(json.dumps(sorted(rows, key=lambda c: (c["seed"], c["network"])),
                                     sort_keys=True, allow_nan=False).encode()).hexdigest()
        counts = []

        @contextmanager
        def launch(root, directory, *, act, pooled, campaign):
            self.assertTrue(act and pooled and campaign)
            trials = 0

            def send(request):
                nonlocal trials
                trials += 1
                seed, draw, network, version, digest, _ = request
                self.assertEqual(version, training.act_policy.EMBEDDING_VERSION)
                return [campaign_case(seed, draw, network, track=True), digest]

            yield send
            counts.append(trials)

        parents = [training.act_policy.policy(1, embeddings=True)] * training.SIZE
        self.enterContext(patch.object(speed, "snapshot", return_value=(7, 601, parents, True, False, None, False)))
        lanes = worker._Lanes(("root", "build", "pin"), 2, campaign=True)
        self.enterContext(patch.object(worker, "prepared", return_value=lanes))
        self.enterContext(patch.object(worker.bridge, "_lane", launch))
        self.enterContext(patch.object(worker.bridge, "verify_sources"))
        self.enterContext(patch.object(worker.bridge, "_host_digest", return_value="pin"))
        self.enterContext(patch.object(worker, "pack_policy", return_value=worker.pack_policy(parents[0])))
        self.enterContext(patch("builtins.print"))
        speed.replay_next("root", "snapshot", 2, expected)
        self.assertEqual(sum(counts), 1000)
        self.assertEqual(max(counts), worker.LANE_LIMIT)
        rows[0]["metrics"]["elite_offered"] = 1
        self.assertNotEqual(speed.campaign_digest(7, 601, rows, adaptive=True), expected)
        with self.assertRaises(ValueError):
            speed.campaign_digest(7, 601, rows[:-1], adaptive=True)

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
        with patch.object(training, "generation_seeds", return_value=training.SEEDS), \
                patch.object(worker, "run_population") as run:
            with self.assertRaisesRegex(ValueError, "preflight map schedule"):
                speed.preflight(object(), 7, 1000, [])
            run.assert_not_called()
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
                return [campaign_case(seed, draw, network), digest]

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
        messages = []
        for version, size in [(worker.act.VERSION, worker.POLICY_BYTES),
                              (worker.act.EMBEDDING_VERSION, worker.act.EMBEDDING_BYTES)]:
            header = [worker.SEEDS[0], 7, 1, version, "a" * 64]
            payload = b"\n" * size
            encoded = json.dumps(header).encode() + b"\n" + payload
            messages.append((encoded, [*header, payload]))
            with self.assertRaises(ValueError):
                worker.read_request(BytesIO(encoded[:-1]))
        stream = BytesIO(b"".join(encoded for encoded, _ in messages) * 2)
        for _ in range(2):
            for _, request in messages:
                received = worker.read_request(stream)
                self.assertEqual(len(received[-1]), len(request[-1]))
                self.assertEqual(received, request)
        self.assertIsNone(worker.read_request(stream))
        for invalid in (b" " * 512 + encoded, b"{}\n"):
            with self.assertRaises(ValueError):
                worker.read_request(BytesIO(invalid))

    def test_population_reuses_only_the_same_immutable_actor_on_one_pipe(self):
        data = b"weights"
        self.enterContext(patch.object(worker, "_payload_size", return_value=len(data)))
        first = [worker.SEEDS[0], 31, 7, worker.act.VERSION, sha256(data).hexdigest(), data]
        second = [worker.SEEDS[1], *first[1:]]
        wire = BytesIO()
        cached = worker.write_request(wire, first, population=True)
        start = wire.tell()
        worker.write_request(wire, second, cached, population=True)
        self.assertEqual(wire.getvalue()[start:], json.dumps([*second[:-1], "reuse"]).encode() + b"\n")
        wire.seek(0)
        previous = worker.read_request(wire)
        self.assertEqual(previous, first)
        request = worker.read_request(wire, previous=previous)
        self.assertEqual(request, second)
        self.assertIs(request[-1], previous[-1])
        self.assertIsNone(worker.read_request(wire))
        for stale in (None, [*first[:-1], b"short"], [*first[:-1], bytearray(data)],
                      [*first[:4], "wrong", data], [*first[:3], worker.act.EMBEDDING_VERSION, *first[4:]],
                      [*first[:2], 8, *first[3:]], [first[0], 32, *first[2:]]):
            wire.seek(start)
            with self.assertRaises(ValueError):
                worker.read_request(wire, previous=stale)
        wire.seek(start)
        with self.assertRaises(ValueError):
            worker.read_request(wire, previous=previous, allow_practice=True)
        for changed in ([*second[:-1], memoryview(data).tobytes()], [*second[:2], 8, *second[3:]]):
            stream = BytesIO()
            worker.write_request(stream, changed, cached, population=True)
            self.assertTrue(stream.getvalue().endswith(data))
        wire.seek(start)
        corrupt = worker.read_request(wire, previous=[*first[:-1], bytes(len(data))])
        with self.assertRaisesRegex(ValueError, "weight digest"):
            worker._trial(self.fail, self.fail, corrupt)

    def test_population_favors_same_lane_without_waiting_for_the_last_actor(self):
        self.enterContext(patch.object(worker.bridge, "verify_sources"))
        self.enterContext(patch.object(worker.bridge, "_host_digest", return_value="pin"))
        self.enterContext(patch.object(worker, "pack_policy", side_effect=lambda slot: bytes([slot])))
        with worker._Lanes(("root", "build", "pin"), 2) as runtime:
            seen = [[], []]
            released = Event()

            def send(index, request):
                seed, draw, network, _, digest, payload = request
                seen[index].append((network, seed))
                self.assertEqual(payload, bytes([network]))
                if network == 0 and seed == worker.SEEDS[0]:
                    self.assertTrue(released.wait(5), "A free lane must take the last pending map")
                elif network == 0:
                    released.set()
                return [result(seed, draw, network), digest]

            with patch.object(runtime, "send", send):
                cases = worker.run_population(runtime, list(range(worker.NETWORKS)), 42, lambda *_: None, Event())
            self.assertCountEqual(((c["network"], c["seed"]) for c in cases),
                                  product(range(worker.NETWORKS), worker.SEEDS))
            self.assertEqual(sorted(map(len, seen)), [1, 2 * worker.NETWORKS - 1])
            busy = max(seen, key=len)
            self.assertEqual(busy[-1], (0, worker.SEEDS[1]))
            for first, second in zip(busy[:-1:2], busy[1::2], strict=True):
                self.assertEqual(first[0], second[0])
                self.assertNotEqual(first[1], second[1])

    def test_repeat_prioritizes_long_games_only_from_the_last_completed_panel(self):
        self.enterContext(patch.object(worker.bridge, "verify_sources"))
        self.enterContext(patch.object(worker.bridge, "_host_digest", return_value="pin"))
        self.enterContext(patch.object(worker, "pack_policy", return_value=b"data"))
        first, second = worker.SEEDS
        seen = []
        stop = Event()

        def send(index, request):
            seed, draw, network, _, digest, _ = request
            seen.append((seed, network))
            case = result(seed, draw, network)
            if draw == 1:
                case["steps"] = {(second, 24): 110, (first, 10): 100}.get((seed, network), 10)
            return [case, digest]

        with (worker._Lanes(("root", "build", "pin"), 1) as runtime,
              patch.object(runtime, "send", send)):
            def run(draw, seeds=worker.SEEDS, progress=lambda *_: None):
                seen.clear()
                worker.run_population(runtime, [None] * worker.NETWORKS, draw, progress, stop, seeds=seeds)

            run(1)
            self.assertEqual(seen[0], (first, 0))
            with self.assertRaises(InterruptedError):
                run(2, progress=lambda *_: stop.set())
            stop.clear()
            run(3)
            self.assertEqual(seen[:2], [(second, 24), (first, 10)])
            self.assertCountEqual(seen, product(worker.SEEDS, range(worker.NETWORKS)))
            run(1)
            other = next(seed for seed in worker.TRAINING_POOL if seed not in worker.SEEDS)
            run(4, (other, second))
            self.assertEqual(seen[0], (other, 0))

    @skipUnless(os.name == "nt", "Windows simulator pipe")
    def test_request_pipe_transmits_large_payload_and_closes_on_failure(self):
        from concurrent.futures import ThreadPoolExecutor
        payload = bytes(range(256)) * 4096
        with self.assertRaisesRegex(RuntimeError, "aborted"):
            with (ThreadPoolExecutor(max_workers=1) as pool,
                  worker.bridge._request_pipe(True) as (reader, writer)):
                pending = pool.submit(reader.read, len(payload))
                writer.write(payload)
                writer.flush()
                self.assertEqual(pending.result(timeout=5), payload)
                raise RuntimeError("aborted")
        self.assertTrue(reader.closed and writer.closed)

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
