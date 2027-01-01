"""Practice uses one complete pooled campaign per request, with no worker updates."""

import base64
from contextlib import contextmanager, nullcontext
from hashlib import sha256
from io import BytesIO, StringIO
import json
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np

from src import act_worker as worker, benchmark_worker as bridge, campaign
from src.training import act_policy as act
from src.training.reinforce import Gradient
from tests.check_act_pilot import BUILD
from tests.test_act_speed import campaign_case
from tests.test_campaign import campaign as frames
from tests.test_room_choices import action


class PracticeTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = act.policy(41, embeddings=True, shared_menu=True)
        cls.weights = act.pack(cls.model)
        cls.header = [worker.TRAINING_POOL[0], 901, 0, act.MENU_VERSION, sha256(cls.weights).hexdigest()]

    def test_request_tag_is_only_for_campaign_pools_and_v4(self):
        def stream(*header):
            return BytesIO(json.dumps(header).encode() + b"\n" + self.weights)

        header = [*self.header, "practice-v1"]
        with self.assertRaises(ValueError):
            worker.read_request(stream(*header))
        self.assertEqual(worker.read_request(stream(*header), allow_practice=True), [*header, self.weights])
        self.assertEqual(worker.read_request(stream(*self.header), allow_practice=True),
                         [*self.header, self.weights])
        for invalid in ([*header, True], [*self.header, "practice"], [*self.header, 1],
                        [*header[:3], 3, *header[4:]], [worker.HOLDOUTS[0], *header[1:]]):
            with self.assertRaises(ValueError):
                worker.read_request(stream(*invalid), allow_practice=True)
        with self.assertRaises(ValueError):
            campaign.frozen_request(self.fail, [*header, self.weights])

    def test_practice_rejects_other_modes_models_and_draws_before_launch(self):
        models = [self.model] * 25
        active = self.enterContext(worker._Lanes(("root", "build", "pin"), 1, campaign=True))
        pilot = self.enterContext(worker._Lanes(active.runtime, 1))
        launch = self.enterContext(patch.object(bridge, "_lane"))
        for lanes, pop, seed, draw in [
            (active.runtime, models, self.header[0], 1), (pilot, models, self.header[0], 1),
            (active, models, worker.HOLDOUTS[0], 1), (active, models[:-1], self.header[0], 1),
            (active, [act.policy(2, embeddings=True), *models[1:]], self.header[0], 1),
            (active, models, self.header[0], True), (active, models, self.header[0], 2**32),
        ]:
            with self.assertRaises(ValueError):
                worker.run_practice(lanes, pop, seed, draw, self.fail, Event())
        stopped = Event()
        stopped.set()
        with self.assertRaises(InterruptedError):
            worker.run_practice(active, models, self.header[0], 3, self.fail, stopped)
        launch.assert_not_called()

    def test_practice_then_evaluation_in_one_worker_preserves_trace_and_weights(self):
        # One genuine two-option opening per synthetic loss. All other actions are forced.
        resets = []

        def call(method, params=None):
            if method == "hello":
                return dict(supported_subset="Ironclad A0 frozen campaign v1", game_build=BUILD,
                            server="sts2-native-sim-godot", protocol_version=1,
                            observation_schema_version=2, certifying=False,
                            methods=["hello", "run_reset", "run_step", "close"])
            if method == "run_reset":
                session = frames(loss=0, event_fight=True)
                for f in session:
                    f["observation"]["run"]["seed"] = params["seed"]
                option = dict(option_index=1, text_key="NEOW.pages.INITIAL.options.OTHER", is_proceed=False)
                session[0]["observation"]["event"]["options"].append(dict(option, chosen=False, locked=False))
                session[0]["legal_actions"].append(action("choose_event:1:" + option["text_key"],
                                                          "choose_event", **option))
                resets.append(iter(session))
            frame = next(resets[-1])
            if frame["transition"]["kind"] == "choose_event" and frame["transition"]["history_length"] == 1:
                frame["transition"]["action_id"] = params["action_id"]
            return frame

        for name in ("_restrict", "verify_sources"):
            self.enterContext(patch.object(bridge, name))
        self.enterContext(patch.object(bridge, "runtime_paths", return_value=("engine", "dll")))
        self.enterContext(patch.object(bridge, "run_worker", side_effect=lambda *args, **kw: args[3](call, nullcontext)))
        self.enterContext(patch("tests.check_act_pilot.verify_decision"))
        headers = [[*self.header, worker.PRACTICE], self.header]
        stream = BytesIO(b"".join(json.dumps(h).encode() + b"\n" + self.weights for h in headers))
        with patch("sys.stdin", SimpleNamespace(buffer=stream)), patch("sys.stdout", StringIO()) as output:
            bridge._child("root", Path("build"), "scratch", act=True, pooled=True, campaign=True)
        practice, evaluation = map(json.loads, output.getvalue().splitlines())
        self.assertEqual(len(resets), 2)
        self.assertEqual(practice[:2], evaluation)
        self.assertEqual(practice[1], self.header[4])
        worker.validate_case(practice[0])
        gradient = worker._unpack_gradient(*practice)
        self.assertEqual(gradient.decisions, 1)
        self.assertTrue(gradient.values[act.MENU].any())
        self.assertTrue(gradient.values.flags.owndata)
        self.assertEqual(act.pack(self.model), self.weights)

    def test_parent_pipe_reads_large_practice_result_then_ordinary_result(self):
        case = campaign_case(*self.header[:3], track=True)
        response = [case, self.header[4]]
        extended = [*response, worker.pack_gradient(*response, Gradient())]
        encoded = json.dumps(extended).encode() + b"\n"
        self.assertGreater(len(encoded), 65536)
        reader, writer = BytesIO(), BytesIO()
        child = Mock(stdin=None, stdout=BytesIO(encoded + json.dumps(response).encode() + b"\n" + encoded),
                     returncode=0)
        self.enterContext(patch.object(bridge, "TemporaryDirectory", return_value=nullcontext("scratch")))
        channel = self.enterContext(patch.object(bridge, "_request_pipe", return_value=nullcontext((reader, writer))))
        self.enterContext(patch.object(bridge.subprocess, "run"))
        launch = self.enterContext(patch.object(bridge.subprocess, "Popen", return_value=nullcontext(child)))
        self.enterContext(patch.object(bridge.subprocess, "CREATE_NO_WINDOW", 0, create=True))
        self.enterContext(patch.dict(bridge.os.environ, SystemRoot="system"))
        request = [*self.header, worker.PRACTICE, self.weights]
        ordinary = [*self.header, self.weights]
        with bridge._lane(Path("root"), Path("build"), act=True, pooled=True, campaign=True) as send:
            channel.assert_called_once_with(True)
            self.assertIs(launch.call_args.kwargs["stdin"], reader)
            self.assertTrue(reader.closed)
            self.assertEqual(send(request), extended)
            self.assertEqual(send(ordinary), response)
            pipe = BytesIO(writer.getvalue())
            self.assertEqual(worker.read_request(pipe, allow_practice=True), request)
            self.assertEqual(worker.read_request(pipe), ordinary)
            self.assertIsNone(worker.read_request(pipe))
            with self.assertRaises(RuntimeError):
                send(ordinary)  # The ordinary result still has its original 64 KiB limit.
        self.assertTrue(writer.closed)
        child.wait.assert_called_once_with(timeout=40)

    def test_corrupt_or_swapped_gradients_fail_closed(self):
        case = campaign_case(*self.header[:3], track=True)
        digest = self.header[4]
        gradient = Gradient(decisions=2)
        gradient.values[2, 3] = 0.625
        count, encoded, checksum = payload = worker.pack_gradient(case, digest, gradient)
        restored = worker._unpack_gradient(case, digest, payload)
        np.testing.assert_array_equal(restored.values, gradient.values)
        for bad in (None, payload[:-1], [True, encoded, checksum], [count + 1, encoded, checksum],
                    [count, encoded[:-4], checksum], [count, "!" + encoded[1:], checksum],
                    [count, "B" + encoded[1:], checksum], [count, encoded, "0" * 64]):
            with self.assertRaises(ValueError):
                worker._unpack_gradient(case, digest, bad)
        for change in (dict(network=1), dict(draw=88), dict(trace_sha256="b" * 64)):
            with self.assertRaises(ValueError):
                worker._unpack_gradient(dict(case, **change), digest, payload)
        with self.assertRaises(ValueError):
            worker._unpack_gradient(case, "0" * 64, payload)
        # Even a well-formed checksum cannot justify an invalid derivative or extra decisions.
        for decisions, value in [(count, np.nan), (count, 5), (case["steps"] + 1, 0)]:
            gradient.values[0, 0] = value
            data = gradient.values.astype("<f8").tobytes()
            body = [decisions, base64.b64encode(data).decode(), worker._gradient_digest(case, digest, decisions, data)]
            with self.assertRaises(ValueError):
                worker._unpack_gradient(case, digest, body)

    def test_practice_reuses_lanes_and_validates_before_progress(self):
        self.enterContext(patch.object(bridge, "verify_sources"))
        self.enterContext(patch.object(bridge, "_host_digest", return_value="pin"))
        self.enterContext(patch.object(worker, "pack_policy", return_value=self.weights))
        counts = []
        gradient = Gradient(decisions=1)
        gradient.values[1, -1] = 0.5

        def reply(request):
            seed, draw, slot, version, digest, tag, weights = request
            self.assertEqual((tag, version, digest), (worker.PRACTICE, 4, self.header[4]))
            self.assertIs(weights, self.weights)
            case = campaign_case(seed, draw, slot, track=True)
            return [case, digest, worker.pack_gradient(case, digest, gradient)]

        @contextmanager
        def launch(root, directory, *, act, pooled, campaign):
            self.assertTrue(act and pooled and campaign)
            counts.append(0)

            def send(request):
                counts[-1] += 1
                return respond(request)
            yield send

        self.enterContext(patch.object(bridge, "_lane", launch))
        lanes = self.enterContext(worker._Lanes(("root", "build", "pin"), 1, campaign=True))
        cancelled = Event()

        def run(size, progress):
            return worker.run_practice(lanes, [self.model] * size, self.header[0], 901, progress, cancelled)

        respond = reply
        completed = []
        results = run(100, lambda i, n, case: completed.append((i, n, case["network"])))
        self.assertEqual(counts, [64, 36])
        self.assertEqual(completed, [(slot + 1, 100, slot) for slot in range(100)])
        self.assertEqual([case["network"] for case, _ in results], list(range(100)))
        self.assertTrue(all(g.values[1, -1] == 0.5 for _, g in results))
        progress = Mock()
        for respond in (lambda req: reply(req)[:2], lambda req: [reply(req)[0], "bad", reply(req)[2]],
                        lambda req: [*reply(req)[:2], []],
                        lambda req: [dict(reply(req)[0], outcome="victory"), *reply(req)[1:]]):
            with self.assertRaises(ValueError):
                run(25, progress)
        progress.assert_not_called()
        respond = reply
        with self.assertRaises(InterruptedError):
            run(25, lambda *_: cancelled.set())
        self.assertEqual(counts[-1], 41)
