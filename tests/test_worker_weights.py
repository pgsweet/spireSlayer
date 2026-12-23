"""Offline linked-weight wire checks. No subprocesses, game files or simulator."""

import base64
from contextlib import contextmanager
from hashlib import sha256
from io import StringIO
from itertools import product
import json
from pathlib import Path
from threading import Event, get_ident
import unittest
from unittest.mock import Mock, patch

import numpy as np

from src import benchmark_worker as bridge
from src.training.linked_policy import ACTIONS, END_TURN, INPUTS, OFFER, SKIP, VERSION, LinkedDecision
from src.training.policy import NeuralPolicy
from tests.linked_diagnostic import SEEDS, collect
from tests.test_linked_diagnostic import worker
from tests.test_linked_population import simulated
from tests.test_two_fights import trace


def policy(seed=0):
    return NeuralPolicy(INPUTS, ACTIONS, seed=seed)


class WeightTests(unittest.TestCase):
    def test_nonpooled_worker_dispatches_linked_request_without_loading_act_trial(self):
        request = [SEEDS[0], 42, 3]
        output = StringIO()
        with (patch.object(bridge, "_restrict"), patch.object(bridge, "verify_sources"),
              patch.object(bridge, "runtime_paths", return_value=("engine", "dll")),
              patch.object(bridge, "run_worker", side_effect=lambda *a, **kw: a[3](None)),
              patch.object(bridge, "_trial", return_value=["case", "opening"]) as linked,
              patch("sys.stdin", StringIO(json.dumps(request) + "\n")), patch("sys.stdout", output)):
            bridge._child(Path("root"), Path("build"), Path("scratch"))
        self.assertEqual(linked.call_args.args[1], request)
        self.assertEqual(json.loads(output.getvalue()), ["case", "opening"])

    def test_canonical_bytes_and_independent_round_trip(self):
        original = policy(17)
        original._b1[1] = -0.0
        original._b2[5] = 0.75
        data = bridge.pack_policy(original)
        self.assertIs(type(data), bytes)
        self.assertEqual(len(data), 8 * (32 * INPUTS + 32 + ACTIONS * 32 + ACTIONS))
        self.assertEqual(data, b"".join(a.astype("<f8").tobytes(order="C") for a in
                                       (original._w1, original._b1, original._w2, original._b2)))
        restored = bridge.unpack_policy(data)
        self.assertEqual(bridge.pack_policy(restored), data)
        restored._b2[5] += 1
        self.assertEqual(bridge.pack_policy(original), data)
        self.assertNotEqual(bridge.pack_policy(restored), data)

    def test_reject_invalid_layout_and_nonfinite_data(self):
        for bad in (None, NeuralPolicy(INPUTS, ACTIONS, hidden_size=31, seed=1),
                    NeuralPolicy(INPUTS + 1, ACTIONS, seed=1), NeuralPolicy(INPUTS, ACTIONS - 1, seed=1)):
            with self.assertRaises(ValueError):
                bridge.pack_policy(bad)
        for invalid in (np.zeros(32, dtype=np.float32), np.zeros((32, 1)), np.ma.zeros(32),
                        np.full(32, np.nan), np.full(32, np.inf)):
            bad = policy()
            bad._b1 = invalid
            with self.assertRaises(ValueError):
                bridge.pack_policy(bad)
        data = bridge.pack_policy(policy())
        for bad in (bytearray(data), data[:-1], data + b"x", np.float64(np.nan).tobytes() + data[8:],
                    data[:-8] + np.float64(-np.inf).tobytes()):
            with self.assertRaises(ValueError):
                bridge.unpack_policy(bad)

    def test_child_uses_transmitted_weights_in_both_fights_and_card_choice(self):
        # The slot stays fixed while the supplied biases choose opposite rewards.
        for skip in (False, True):
            model = policy(17)
            for array in model._parameters():
                array.fill(0)
            model._b2[[1, SKIP if skip else OFFER + 1]] = 1000
            data = bridge.pack_policy(model)
            request = [SEEDS[0], 73, 4, VERSION, sha256(data).hexdigest(),
                       base64.b64encode(data).decode("ascii")]
            frames = trace(skip=skip)
            for index in (1, 7):
                frames[index]["legal_actions"][0]["parameters"]["target_id"] = 1

            def decision(frame):
                slots = [None] * ACTIONS
                if frame is frames[4]:
                    slots[OFFER + 1], slots[SKIP] = [a["action_id"] for a in frame["legal_actions"][1:3]]
                else:
                    slots[1], slots[END_TURN] = "card", "end_turn"
                return LinkedDecision(np.zeros(INPUTS), tuple(slots))

            def execute(**options):
                with patch("tests.linked_diagnostic.NeuralPolicy.__init__", side_effect=AssertionError):
                    return collect(worker(frames, []), **options)

            with patch("tests.linked_diagnostic.encode_linked", side_effect=decision) as encode:
                case, opening, digest = bridge._trial(execute, request)
            self.assertEqual(encode.call_count, 3)
            self.assertEqual((case["network"], case["card_taken"]), (4, None if skip else "Y"))
            self.assertEqual(case.get("card_upgrades"), None if skip else 0)
            self.assertEqual(digest, request[4])
            self.assertEqual(len(opening), 64)

    def test_invalid_child_requests_stop_before_execution(self):
        data = bridge.pack_policy(policy())
        request = [SEEDS[0], 0, 1, VERSION, sha256(data).hexdigest(), base64.b64encode(data).decode()]
        execute = Mock()
        for index, value in ((0, "other"), (1, True), (1, 2**32), (2, -1), (2, 25),
                             (3, VERSION + 1), (4, "0" * 64), (5, "!" * len(request[5]))):
            bad = request.copy()
            bad[index] = value
            with self.subTest(index=index), self.assertRaises(ValueError):
                bridge._trial(execute, bad)
        execute.assert_not_called()

    def test_child_reports_actual_weight_hash_and_preserves_frozen_protocol(self):
        key = [SEEDS[0], 42, 2]
        execute = Mock(side_effect=simulated)
        frozen, opening = bridge._trial(execute, key)
        execute.assert_called_once_with(seed=SEEDS[0], draw_seed=42, network=2, card=None, phased=True)
        data = bridge.pack_policy(policy(2))
        digest = sha256(data).hexdigest()

        def changed(*, policy, **options):
            policy._b1[0] += 1
            return simulated(network=2, **options)

        case, same_opening, actual = bridge._trial(
            changed, [*key, VERSION, digest, base64.b64encode(data).decode()])
        self.assertEqual((case, same_opening), (frozen, opening))
        self.assertNotEqual(actual, digest)

    def test_no_mixed_policy_modes_or_invalid_weights_before_reset(self):
        call = Mock()
        bad = policy()
        bad._w1[0, 0] = np.nan
        for options in (dict(policy=policy(), network=0), dict(policy=policy(), card=0),
                        dict(policy=bad), dict(policy=object())):
            with self.assertRaises(ValueError):
                collect(call, **options)
        call.assert_not_called()


class PopulationTests(unittest.TestCase):
    def setUp(self):
        self.models = [policy(i) for i in range(25)]
        self.draws = [2**32 - 1, 13, 0, 8]
        self.runtime = ("root", "build", "digest")
        self.cancel = Event()
        for name in ("verify_sources", "verified_runtime", "_host_digest", "_lane"):
            setattr(self, name, self.enterContext(patch.object(bridge, name)))
        self._host_digest.return_value = "digest"

    def test_fixed_batch_checks_each_digest_before_serialized_progress(self):
        hashes = [sha256(bridge.pack_policy(model)).hexdigest() for model in self.models]
        counts, cases = [], []
        caller = get_ident()

        @contextmanager
        def lane(root, directory):
            count = 0

            def exchange(message):
                nonlocal count
                seed, draw, slot, version, digest, payload = json.loads(json.dumps(message))
                self.assertEqual(version, VERSION)
                self.assertEqual(digest, hashes[slot])
                self.assertEqual(sha256(base64.b64decode(payload)).hexdigest(), digest)
                count += 1
                return [dict(seed=seed, draw_seed=draw, network=slot), sha256(seed.encode()).hexdigest(), digest]
            yield exchange
            counts.append(count)

        def progress(i, total, case):
            self.assertEqual((get_ident(), i, total), (caller, len(cases) + 1, 200))
            cases.append((case["seed"], case["draw_seed"], case["network"]))
            if i == 1:
                self.models[-1]._b1.fill(100)  # Batch must already be snapshotted.

        self._lane.side_effect = lane
        result = bridge.run_population(self.runtime, self.models, self.draws, progress, self.cancel)
        self.assertEqual(counts, [50] * 4)
        self.assertCountEqual(cases, product(SEEDS, self.draws, range(25)))
        self.assertEqual(result, {seed: sha256(seed.encode()).hexdigest() for seed in SEEDS})
        self.verify_sources.assert_called_once_with("build")
        self.verified_runtime.assert_called_once_with("root")

    def test_invalid_batch_and_changed_host_never_launch(self):
        for draws in ([1, 1, 2, 3], [0, 1, 2], [0, 1, 2, True], [0, 1, 2, -1],
                      [0, 1, 2, 2**32], tuple(self.draws)):
            with self.assertRaises(ValueError):
                bridge.run_population(self.runtime, self.models, draws, Mock(), self.cancel)
        for models in (self.models[:-1], self.models + [policy()], self.models[:-1] + [None]):
            with self.assertRaises(ValueError):
                bridge.run_population(self.runtime, models, self.draws, Mock(), self.cancel)
        with self.assertRaises(ValueError):
            bridge.run_isolated(self.runtime, dict(workers=4, networks=list(range(25)), draws=self.draws),
                                Mock(), self.cancel)
        self.cancel.set()
        with self.assertRaises(InterruptedError):
            bridge.run_population(self.runtime, self.models, self.draws, Mock(), self.cancel)
        self.cancel.clear()
        self._host_digest.return_value = "changed"
        with self.assertRaisesRegex(ValueError, "host changed"):
            bridge.run_population(self.runtime, self.models, self.draws, Mock(), self.cancel)
        self._lane.assert_not_called()

    def test_wrong_digest_never_reaches_progress(self):
        @contextmanager
        def lane(root, directory):
            def wrong(message):
                seed, draw, network = message[:3]
                return [dict(seed=seed, draw_seed=draw, network=network), "a" * 64, "0" * 64]
            yield wrong

        self._lane.side_effect = lane
        progress = Mock()
        with self.assertRaisesRegex(ValueError, "digest"):
            bridge.run_population(self.runtime, self.models, self.draws, progress, self.cancel)
        progress.assert_not_called()
