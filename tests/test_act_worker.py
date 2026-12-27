"""Offline Act 1 wire and pilot checks. Never launch a simulator."""

import base64
from contextlib import contextmanager
from hashlib import sha256
from io import StringIO
from itertools import product
import json
from pathlib import Path
from threading import Barrier, Event, get_ident
import unittest
from unittest.mock import Mock, patch

import numpy as np

from src import act_worker as worker, benchmark_worker as bridge
from src.training import act_policy as act
from tests.check_act_pilot import BUILD, pilot_request
from tests.linked_diagnostic import SEEDS
from tests.test_act_map import point
from tests.test_act_policy import boss_trace, with_neow
from tests.test_worker_weights import policy as linked_policy


def request(model):
    data = b"".join(p.astype("<f8").tobytes() for p in model._parameters())
    return [SEEDS[0], 42, 3, act.VERSION, sha256(data).hexdigest(), base64.b64encode(data).decode()]


def attempt(frames, message):
    frames = with_neow(frames)
    for frame in frames:
        frame["observation"]["run"]["seed"] = SEEDS[0]
    steps = iter(frames)

    def call(method, params=None):
        if method == "hello":
            return dict(supported_subset="Ironclad A0 Act 1 pilot v2", game_build=BUILD,
                        server="sts2-native-sim-godot", protocol_version=1,
                        observation_schema_version=2, certifying=False,
                        methods=["hello", "run_reset", "run_step", "close"])
        return next(steps)

    with patch("tests.check_act_pilot.verify_decision"):
        return pilot_request(call, message)


class PilotTests(unittest.TestCase):
    def test_terminal_inventory_and_confirmed_points(self):
        message = request(act.policy(91))
        for loss in (True, False):
            frames = boss_trace(loss=loss)
            end = frames[-1]
            hp = 0 if loss else 32
            deck = [dict(model_id="BASH", upgrades=i) for i in (1, 0)]
            end["observation"]["visible"].update(current_hp=hp, deck=deck, relics=["R"])
            end["observation"]["combat"]["creatures"][0].update(hp=hp, max_hp=80)
            end["scoring_features"].update(schema_version=3, ascension=0, current_hp=hp, max_hp=80,
                                           deck=[dict(c, enchantment=None) for c in deck], relics=["R"])
            case, digest = attempt(frames, message)
            # A one-room synthetic boss trace is not a complete training route.
            with self.assertRaisesRegex(ValueError, "route step"):
                worker.validate_case(case)
            self.assertEqual(digest, message[4])
            self.assertRegex(case.pop("trace_sha256"), "^[0-9a-f]{64}$")
            self.assertEqual(case, dict(network=3, seed=SEEDS[0], draw=42,
                                        outcome="death" if loss else "boss_clear", boss="A",
                                        opening="TEST", fights=1, points=0 if loss else 2, steps=4,
                                        fitness=300 if loss else 2460, elites=0, damage_bonus=0,
                                        route=[dict(row=1, col=3, point_type="Boss")],
                                        hp=hp, max_hp=80, deck=deck, relics=["R"]))

    def test_noncombat_death_requires_matching_terminal_inventory(self):
        message = request(act.policy(0))
        start, _, end = boss_trace(loss=True)
        start["observation"]["map"]["points"] = [point(3, 1, "Unknown", 3), point(3, 2, "Boss")]
        start["legal_actions"][0]["parameters"]["point_type"] = "Unknown"
        end["transition"] = dict(kind="choose_map", action_id="choose_map:3:1", history_length=1)
        end.pop("enemy_outcomes")
        end["observation"].pop("combat")
        end["observation"]["decision"]["kind"] = "run_terminal"
        deck = [dict(model_id="X", upgrades=2)]
        end["observation"]["run"].update(deck=deck, relics=[])
        state = end["scoring_features"]
        state.update(schema_version=3, ascension=0, max_hp=76, deck=deck, relics=[])
        case, _ = attempt([start, end], message)
        with self.assertRaisesRegex(ValueError, "Act route"):
            worker.validate_case(case)
        self.assertEqual((case["hp"], case["max_hp"], case["deck"], case["fights"]), (0, 76, deck, 0))
        for change in (dict(max_hp=True), dict(schema_version=2), dict(relics=["wrong"]),
                       dict(deck=[dict(model_id="X", upgrades=1)])):
            with patch.dict(state, change), self.assertRaises(ValueError):
                attempt([start, end], message)

    def test_cli_and_training_requests_are_distinct(self):
        message = request(act.policy(13))
        call = Mock()
        with patch("tests.check_act_pilot.play") as play:
            pilot_request(call, [SEEDS[0], 42, 3, None, True])
            self.assertEqual(play.call_args.kwargs, {"verbose": True})
            self.assertEqual(worker.pack_policy(play.call_args.args[1]), worker.pack_policy(act.policy(3)))

            def mutate(call, model, seed, draw, *, network):
                self.assertEqual(worker.pack_policy(model), base64.b64decode(message[5]))
                model._b1[0] += 1
                return {}

            play.side_effect = mutate
            _, actual = pilot_request(call, message)
            self.assertNotEqual(actual, message[4])
        for index, bad in ((0, "unknown"), (1, True), (1, -1), (2, 25), (3, True),
                           (3, act.VERSION + 1), (4, "a" * 64), (5, "short")):
            invalid = message.copy()
            invalid[index] = bad
            with self.assertRaises(ValueError):
                pilot_request(call, invalid)
        call.assert_not_called()

    def test_act_codec_is_independent_and_strict(self):
        model = act.policy(17)
        model._b2[5] = -0.0
        data = worker.pack_policy(model)
        self.assertEqual(len(data), worker.POLICY_BYTES)
        self.assertEqual(data, base64.b64decode(request(model)[5]))
        restored = worker.unpack_policy(data)
        self.assertEqual(worker.pack_policy(restored), data)
        restored._b2[5] += 1
        self.assertNotEqual(worker.pack_policy(restored), data)
        self.assertEqual(worker.pack_policy(model), data)
        for bad in (data[:-1], bytearray(data), bridge.pack_policy(linked_policy()),
                    np.array([np.nan], dtype="<f8").tobytes() + data[8:]):
            with self.assertRaises(ValueError):
                worker.unpack_policy(bad)
        for bad in (np.zeros(48, np.float32), np.full(48, np.inf), np.zeros(47)):
            model._b1 = bad
            with self.assertRaises(ValueError):
                worker.pack_policy(model)
        with self.assertRaises(ValueError):
            worker.pack_policy(linked_policy())

    def test_child_reads_one_full_act_request_and_rejects_truncation(self):
        message = request(act.policy(7))
        line = json.dumps(message) + "\n"
        for name in ("_restrict", "verify_sources", "run_worker", "runtime_paths"):
            self.enterContext(patch.object(bridge, name))
        bridge.runtime_paths.return_value = ("engine", "dll")
        bridge.run_worker.side_effect = lambda *args, **kwargs: args[3](None)
        with patch("tests.check_act_pilot.pilot_request", return_value={}) as receive:
            with patch("sys.stdin", StringIO(line * 2)), patch("sys.stdout", StringIO()) as output:
                bridge._child("root", Path("build"), "scratch", act=True)
                self.assertEqual(output.getvalue(), "{}\n")
            with patch("sys.stdin", StringIO(line[:-1])), self.assertRaisesRegex(ValueError, "length"):
                bridge._child("root", Path("build"), "scratch", act=True)
            receive.assert_called_once_with(None, message)


def result(seed, draw, network):
    return dict(network=network, seed=seed, draw=draw, outcome="death", boss="BOSS", opening="TEST",
                fights=1, points=1, steps=7, route=[dict(row=1, col=4, point_type="Monster")],
                fitness=30, elites=0, damage_bonus=0,
                hp=0, max_hp=80, deck=[dict(model_id="X", upgrades=0)], relics=["R"],
                trace_sha256="a" * 64)


class PopulationTests(unittest.TestCase):
    def setUp(self):
        self.runtime = ("root", "directory", "digest")
        self.cancelled = Event()
        self.models = [act.policy(0)] * 25
        for name in ("verify_sources", "verified_runtime", "_host_digest", "_lane"):
            setattr(self, name, self.enterContext(patch.object(bridge, name)))
        self._host_digest.return_value = "digest"

    def test_four_lanes_fresh_processes_and_serialized_common_trials(self):
        self.models = [act.policy(i) for i in range(25)]
        hashes = [sha256(worker.pack_policy(model)).hexdigest() for model in self.models]
        caller, barrier = get_ident(), Barrier(4, timeout=10)
        seen, closed = [], set()

        @contextmanager
        def lane(root, directory, *, act):
            self.assertEqual((root, directory, act), ("root", "directory", True))
            messages = []

            def send(message):
                messages.append(message)
                seed, draw, network, version, digest, payload = message
                if seed == SEEDS[0] and network < 4:
                    barrier.wait()
                self.assertEqual(version, worker.act.VERSION)
                self.assertEqual(digest, hashes[network])
                self.assertEqual(sha256(base64.b64decode(payload, validate=True)).hexdigest(), digest)
                return [result(seed, draw, network), digest]

            yield send
            message, = messages
            closed.add(tuple(message[:3]))

        def progress(i, total, case):
            self.assertEqual((get_ident(), i, total), (caller, len(seen) + 1, 50))
            key = case["seed"], case["draw"], case["network"]
            self.assertIn(key, closed)
            seen.append(key)
            if i == 1:
                self.models[-1]._b1.fill(7)

        self._lane.side_effect = lane
        cases = worker.run_population(self.runtime, self.models, 2**32 - 1, progress, self.cancelled)
        self.assertEqual(cases, [result(*key) for key in seen])
        self.assertCountEqual(seen, product(SEEDS, [2**32 - 1], range(25)))
        self.assertEqual(self._lane.call_count, 50)
        self.verify_sources.assert_called_once_with("directory", act=True, campaign=False, returning_player=False)
        self.verified_runtime.assert_called_once_with("root")

    def test_invalid_inputs_host_and_early_cancel_never_launch(self):
        for pair in ((SEEDS[0], SEEDS[0]), (SEEDS[1], worker.HOLDOUTS[0]), SEEDS[:1]):
            with self.assertRaises(ValueError):
                worker.run_population(self.runtime, self.models, 1, Mock(), self.cancelled, seeds=pair)
        self._lane.assert_not_called()
        for draw in (True, -1, 2**32, 1.0):
            with self.assertRaises(ValueError):
                worker.run_population(self.runtime, self.models, draw, Mock(), self.cancelled)
        for models in (self.models[:-1], tuple(self.models), [None] + self.models[1:]):
            with self.assertRaises(ValueError):
                worker.run_population(self.runtime, models, 0, Mock(), self.cancelled)
        self._host_digest.return_value = "changed"
        with self.assertRaisesRegex(ValueError, "host changed"):
            worker.run_population(self.runtime, self.models, 0, Mock(), self.cancelled)
        self.cancelled.set()
        with self.assertRaises(InterruptedError):
            worker.run_population(self.runtime, self.models, 0, Mock(), self.cancelled)
        self._lane.assert_not_called()

    @patch.object(worker, "pack_policy", return_value=b"mock")
    def test_invalid_reply_shutdown_and_cancellation_stop_batch(self, pack):
        @contextmanager
        def lane(root, directory, *, act):
            def send(message):
                case = result(*message[:3])
                if failure == "identity":
                    case["draw"] += 1
                if failure == "incomplete":
                    del case["deck"]
                return [case, "wrong" if failure == "digest" else message[4]]

            yield send
            if failure == "shutdown":
                raise RuntimeError("failed shutdown")

        self._lane.side_effect = lane
        progress = Mock()
        for failure in ("identity", "digest", "incomplete", "shutdown"):
            with self.subTest(failure=failure), self.assertRaises(RuntimeError if failure == "shutdown" else ValueError):
                worker.run_population(self.runtime, self.models, 0, progress, self.cancelled)
            progress.assert_not_called()
        failure = "shutdown"
        with self.assertRaises(worker.TrialFailure) as caught:
            worker.run_population(self.runtime, self.models, 20014, progress, self.cancelled)
        self.assertIn(caught.exception.seed, SEEDS)
        self.assertEqual(caught.exception.draw, 20014)
        self.assertIn(caught.exception.network, range(25))
        self.assertIsInstance(caught.exception.__cause__, RuntimeError)
        failure = None
        progress.side_effect = lambda *args: self.cancelled.set()
        self._lane.reset_mock()
        with self.assertRaises(InterruptedError):
            worker.run_population(self.runtime, self.models, 0, progress, self.cancelled)
        progress.assert_called_once()
        self.assertLessEqual(self._lane.call_count, 4)

    def test_invalid_case_evidence(self):
        valid = result(SEEDS[0], 0, 0)
        route = [dict(row=i, col=4, point_type="Monster") for i in range(1, 16)]
        route.append(dict(row=16, col=2, point_type="Boss"))
        clear = dict(valid, outcome="boss_clear", route=route, hp=1, steps=190, fights=16, fitness=3930)
        worker.validate_case(clear)
        worker.validate_case(dict(valid, damage_bonus=50, fitness=80))
        for key in ("fitness", "elites", "damage_bonus"):
            incomplete = valid.copy()
            del incomplete[key]
            with self.assertRaises(ValueError):
                worker.validate_case(incomplete)
        for change in (dict(fitness=31), dict(points=2), dict(damage_bonus=50),
                       dict(elites=1, fitness=180), dict(damage_bonus=101, fitness=131)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                worker.validate_case(dict(valid, **change))
        with self.assertRaises(ValueError):
            worker.validate_case(dict(clear, points=0))
        for change in (dict(hp=1), dict(points=True), dict(steps=0), dict(trace_sha256="short"),
                       dict(network=False), dict(outcome="boss_clear", hp=1), dict(hold=True),
                       dict(relics=[""]), dict(deck=[dict(model_id="X", upgrades=False)]),
                       dict(route=[dict(row=2, col=1, point_type="Monster")])):
            with self.subTest(change=change), self.assertRaises(ValueError):
                worker.validate_case(dict(valid, **change))
