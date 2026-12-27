"""Frozen PPO rollout checks. No simulator, worker process or dashboard files."""

import base64
from contextlib import contextmanager
from hashlib import sha256
from io import BytesIO
import json
from threading import Event
from unittest import TestCase
from unittest.mock import Mock, patch
import zlib

import numpy as np

from src import act_worker as worker, benchmark_worker as bridge, campaign, ppo_profile
from src.training import act_policy as act, act_reward, ppo, rollout
from tests.check_act_pilot import BUILD
from tests.test_act_map import frame_for
from tests.test_act_policy import card_prompt, visible
from tests.test_act_speed import campaign_case
from tests.test_campaign import campaign as frames
from tests.test_linked_policy import combat_frame
from tests.test_room_choices import action, rewards


def v1_packet(case, digest, rows):
    """Original whole-list encoding, including the digest for malformed test rows."""
    raw = json.dumps(rows, separators=(",", ":"), allow_nan=False).encode()
    metadata = json.dumps(["ppo-rollout-v1", case, digest], sort_keys=True, allow_nan=False).encode()
    return [len(raw), base64.b64encode(zlib.compress(raw, level=1)).decode(), sha256(metadata + raw).hexdigest()]


class RolloutTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = act.policy(41, embeddings=True, shared_menu=True)
        cls.weights = act.pack(cls.model)
        cls.header = [worker.TRAINING_POOL[0], 901, 0, act.MENU_VERSION, sha256(cls.weights).hexdigest()]

    def test_extension_is_pooled_campaign_only(self):
        def stream(header):
            return BytesIO(json.dumps(header).encode() + b"\n" + self.weights)

        header = [*self.header, rollout.VERSION]
        with self.assertRaises(ValueError):
            worker.read_request(stream(header))
        self.assertEqual(worker.read_request(stream(header), allow_practice=True), [*header, self.weights])
        for bad in ([*header[:2], 1, *header[3:]], [*header[:2], False, *header[3:]],
                    [worker.HOLDOUTS[0], *header[1:]],
                    [*header[:3], 3, *header[4:]]):
            with self.assertRaises(ValueError):
                worker.read_request(stream(bad), allow_practice=True)

    def test_weight_transfer_reuse_is_local_to_one_lane_and_checked_before_play(self):
        first = [*self.header, rollout.VERSION, self.weights]
        second = [first[0], 902, *first[2:]]
        stream = BytesIO()
        cached = worker.write_request(stream, first)
        end = stream.tell()
        self.assertGreater(end, len(self.weights))
        worker.write_request(stream, second, cached)
        self.assertLess(stream.tell() - end, 512)
        stream.seek(0)
        previous = worker.read_request(stream, allow_practice=True)
        self.assertEqual(previous, first)
        self.assertEqual(worker.read_request(stream, allow_practice=True, previous=previous), second)
        self.assertEqual(stream.read(), b"")
        for stale in (None, [*first[:4], "wrong", *first[5:]], [*first[:-1], b"short"]):
            stream.seek(end)
            with self.assertRaises(ValueError):
                worker.read_request(stream, allow_practice=True, previous=stale)
        stream.seek(end)
        with self.assertRaises(ValueError):
            worker.read_request(stream, previous=first)
        stream.seek(end)
        different = [*first[:-1], bytes(len(self.weights))]
        worker.write_request(stream, different, cached)
        self.assertGreater(stream.tell() - end, len(self.weights))
        stream.seek(end)
        request = worker.read_request(stream, allow_practice=True, previous=first)
        with self.assertRaisesRegex(ValueError, "digest"):
            campaign.training_request(self.fail, request)

    def test_rejected_schedules_cannot_touch_the_worker(self):
        lanes = self.enterContext(worker._Lanes(("root", "build", "pin"), 2, campaign=True))
        seed, draw = self.header[:2]
        launch = self.enterContext(patch.object(bridge, "_lane"))
        for invalid in ([], [(seed, True)], [(worker.HOLDOUTS[0], draw)], [(seed, 2**32)],
                        [(seed, draw), (worker.TRAINING_POOL[1], draw)], [(seed, i) for i in range(101)],
                        [(seed,)], [(seed, draw, 0)]):
            with self.assertRaises(ValueError):
                worker.run_rollouts(lanes, self.model, invalid, self.fail, Event())
        with self.assertRaises(ValueError):
            worker.run_rollouts(lanes, act.policy(1), [(seed, draw)], self.fail, Event())
        stopped = Event()
        stopped.set()
        with self.assertRaises(InterruptedError):
            worker.run_rollouts(lanes, self.model, [(seed, draw)], self.fail, stopped)
        launch.assert_not_called()

    def test_prepared_replay_matches_raw_update_and_refuses_stale_critic_or_actor(self):
        record = rollout.Recorder()
        for frame in (visible(combat_frame()), visible(frame_for()), visible(rewards()), card_prompt()):
            record.record(frame, frame["legal_actions"][0]["action_id"], 0)
        case = dict(steps=4, fitness=360, acts=[{}])
        packet = record.pack(case, self.header[4])
        state = ppo.initialize(self.model)
        state.critic[:] = np.linspace(-0.5, 0.5, len(state.critic))
        raw = rollout.unpack(case, self.header[4], packet, self.model)
        actor = ppo._frozen(self.weights, self.header[4])
        ready = ppo.prepare(case, self.header[4], packet, actor, state.critic)
        for extended, bonus in ((False, False), (True, False), (True, True)):
            def learn(path):
                return ppo.update(state, [path], 51, Event(), extended=extended, relic_bonus=bonus)
            a, x = learn(raw)
            b, y = learn(ready)
            self.assertEqual(x, y)
            self.assertEqual(ppo.pack(a), ppo.pack(b))
        state.critic[0] += 1
        with self.assertRaisesRegex(ValueError, "Stale"):
            learn(ready)
        state.critic[:] = ready.critic
        state.actor._b1[0] += 1
        with self.assertRaisesRegex(ValueError, "Stale"):
            learn(ready)
        with self.assertRaises(ValueError):
            ppo._frozen(self.weights, "0" * 64)
        bad = rollout.Recorder()
        bad.record(card_prompt(), "not-offered", 0)
        with self.assertRaises(ValueError):
            ppo.prepare(case, self.header[4], bad.pack(case, self.header[4]), actor, state.critic)

    def test_forced_rewards_flow_to_previous_choice_and_total_exactly(self):
        record = rollout.Recorder()
        frame = card_prompt()
        key = frame["legal_actions"][0]["action_id"]
        record.record(frame, key, 0)
        route = [dict(point_type="Elite")]
        record.progress(route, 3, 1)
        record.progress(route, 3, 1)
        record.record(frame, key, 0)
        route.append(dict(point_type="Boss"))
        record.progress(route, 3, 1)
        record.record(frame, key, 0)
        record.progress(route, 4, 1, cleared=True)
        record.record(frame, key, 1)
        record.progress([dict(point_type="Monster")], 2, 0)
        total = act_reward.fitness(dict(route=route, points=4, elites=1, damage_bonus=0, outcome="boss_clear"))
        total += act_reward.fitness(dict(route=route[:1] * 2, points=2, elites=0, damage_bonus=42, outcome="death"))
        case = dict(steps=17, fitness=total, acts=[{}, {}])
        envelope = record.pack(case, self.header[4])
        result = rollout.unpack(case, self.header[4], envelope, self.model)
        self.assertEqual([r for _, _, r in result], [340, 300, 2130, 202])
        self.assertEqual(sum(r for _, _, r in result), total)

    def test_replay_preserves_encoding_but_omits_unobserved_data(self):
        combat = visible(combat_frame())
        del combat["observation"]["run"]["act_index"]
        nested = card_prompt()
        nested["observation"]["combat"] = combat["observation"]["combat"]
        for frame in (combat, nested, visible(frame_for()), visible(rewards()), card_prompt()):
            obs = frame["observation"]
            obs["run"]["seed"] = "SECRET"
            obs["visible"]["rng"] = "SECRET"
            frame["scoring_features"] = dict(kills=123)
            frame["transition"] = dict(history_length=0)
            before = act.encode_act(frame, campaign=True, model=self.model)
            key = next(x for x in before.slots if x)
            record = rollout.Recorder()
            record.record(frame, key, 0)
            # A post-action inventory change must not alter the pre-action sample.
            obs["visible"]["deck"][0]["model_id"] = "SECRET"
            case = campaign_case(*self.header[:3], track=True)
            packet = record.pack(case, self.header[4])
            (projected, choice, total), = rollout.unpack(case, self.header[4], packet, self.model)
            self.assertEqual((choice, total), (key, case["fitness"]))
            self.assertNotIn("SECRET", str(projected))
            self.assertNotIn("Draw", str(projected))
            self.assertNotIn("scoring_features", projected)
            self.assertNotIn("transition", projected)
            index = projected["observation"]["run"]["act_index"]
            after = act.encode_act(projected, act_index=index, campaign=True, model=self.model)
            self.assertEqual(before.slots, after.slots)
            np.testing.assert_array_equal(before.vector, after.vector)
            np.testing.assert_array_equal(before.mask, after.mask)

    def test_rollout_and_normal_evaluation_preserve_campaign_trace(self):
        # Only the opening in this synthetic campaign offers alternatives.
        def call(method, params=None):
            nonlocal session
            if method == "hello":
                return dict(supported_subset="Ironclad A0 frozen campaign v1", game_build=BUILD,
                            server="sts2-native-sim-godot", protocol_version=1,
                            observation_schema_version=2, certifying=False,
                            methods=["hello", "run_reset", "run_step", "close"])
            if method == "run_reset":
                run = frames(loss=0, event_fight=True)
                for frame in run:
                    frame["observation"]["run"]["seed"] = params["seed"]
                option = dict(option_index=1, text_key="NEOW.pages.INITIAL.options.OTHER", is_proceed=False)
                run[0]["observation"]["event"]["options"].append(dict(option, chosen=False, locked=False))
                run[0]["legal_actions"].append(action("choose_event:1:" + option["text_key"], "choose_event", **option))
                session = iter(run)
            frame = next(session)
            if frame["transition"]["kind"] == "choose_event" and frame["transition"]["history_length"] == 1:
                frame["transition"]["action_id"] = params["action_id"]
            return frame

        session = None
        self.enterContext(patch("tests.check_act_pilot.verify_decision"))
        reply = campaign.training_request(call, [*self.header, rollout.VERSION, self.weights])
        profiled = campaign.profiled_request(call, [*self.header, rollout.VERSION, self.weights])
        self.assertEqual(profiled[:3], reply)
        self.assertIsNotNone(ppo_profile.worker_metrics(profiled[3]))
        ordinary = campaign.training_request(call, [*self.header, self.weights])
        self.assertEqual(reply[:2], ordinary)
        case, digest, _ = reply
        worker.validate_case(case)
        self.assertEqual(digest, self.header[4])
        (frame, selected, reward), = rollout.unpack(*reply, self.model)
        self.assertIn(selected, [a["action_id"] for a in frame["legal_actions"]])
        self.assertEqual(reward, case["fitness"])
        self.assertEqual(act.pack(self.model), self.weights)

    def packet(self, case):
        frame = card_prompt()
        record = rollout.Recorder()
        record.record(frame, frame["legal_actions"][0]["action_id"], 0)
        return record.pack(case, self.header[4])

    def test_recording_matches_whole_list_encoding_after_delayed_credit(self):
        record = rollout.Recorder()
        digest = self.header[4]
        case = dict(steps=5, fitness=155, acts=[{}])
        combat, prompt = visible(combat_frame()), card_prompt()
        key = 'quoted "id"\n\\\u2603'
        combat["legal_actions"][0]["action_id"] = key
        record.record(combat, key, 0)
        record.progress([dict(point_type="Monster")], 1, 0)
        choice = prompt["legal_actions"][0]["action_id"]
        record.record(prompt, choice, 0)
        expected = v1_packet(case, digest, [
            [rollout._observation(combat["observation"], 0), key, 130],
            [rollout._observation(prompt["observation"], 0), choice, 25],
        ])
        packet = record.pack(case, digest)
        self.assertEqual(packet, expected)
        self.assertEqual(record.pack(case, digest), packet)
        path = rollout.unpack(case, digest, packet, self.model)
        self.assertEqual([(a, r) for _, a, r in path], [(key, 130), (choice, 25)])

    def test_nonfinite_snapshot_does_not_redirect_credit(self):
        record = rollout.Recorder()
        frame = card_prompt()
        key = frame["legal_actions"][0]["action_id"]
        record.record(frame, key, 0)
        frame["observation"]["visible"]["gold"] = float("nan")
        with self.assertRaises(ValueError):
            record.record(frame, key, 0)
        case = dict(steps=2, fitness=100, acts=[{}])
        self.assertEqual(record.pack(case, self.header[4]), self.packet(case))

    def test_bound_and_verify_packets_before_training(self):
        case = campaign_case(*self.header[:3], track=True)
        digest = self.header[4]
        size, body, checksum = packet = self.packet(case)
        extra = base64.b64encode(base64.b64decode(body) + b"trailing").decode()
        for bad in (None, [], [True, body, checksum], [size - 1, body, checksum], [size + 1, body, checksum],
                    [size, body[:-4], checksum], [size, extra, checksum], [size, "!", checksum],
                    [size, body, "0" * 64]):
            with self.assertRaises(ValueError):
                rollout.unpack(case, digest, bad, self.model)
        with patch.object(rollout, "MAX_BYTES", size - 1), self.assertRaises(ValueError):
            rollout.unpack(case, digest, packet, self.model)
        with self.assertRaises(ValueError):
            rollout.unpack(dict(case, draw=81), digest, packet, self.model)
        with self.assertRaises(ValueError):
            rollout.unpack(case, "0" * 64, packet, self.model)
        with self.assertRaises(ValueError):
            rollout.Recorder().pack(case, digest)
        obs = rollout._observation(card_prompt()["observation"], 0)
        obs["run"]["seed"] = "SECRET"
        bad = v1_packet(case, digest, [[obs, "choose_cards:q:done", case["fitness"]]])
        with self.assertRaisesRegex(ValueError, "Unexpected data"):
            rollout.unpack(case, digest, bad, self.model)
        for frame, act_index, choice, initial in ((card_prompt(), 0, "illegal", 0),
                                                  (card_prompt(), 3, None, 0),
                                                  (card_prompt(), 0, None, 1),
                                                  (visible(frame_for(0, 0)), 0, None, 0)):
            obs = rollout._observation(frame["observation"], act_index)
            key = choice or frame["legal_actions"][0]["action_id"]
            bad = v1_packet(case, digest, [[obs, key, case["fitness"] + initial]])
            with self.assertRaises(ValueError):
                rollout.unpack(case, digest, bad, self.model)

    def test_parallel_completion_keeps_schedule_order_and_never_publishes_invalid_cases(self):
        lanes = self.enterContext(worker._Lanes(("root", "build", "pin"), 2, campaign=True))
        self.enterContext(patch.object(bridge, "verify_sources"))
        self.enterContext(patch.object(bridge, "_host_digest", return_value="pin"))
        seed, draw = self.header[:2]
        schedule = [(seed, draw), (seed, draw + 1)]
        gate, completed = Event(), []

        def progress(done, total, case):
            completed.append((done, total, case["draw"]))
            gate.set()

        @contextmanager
        def lane(root, directory, **opts):
            self.assertEqual(opts, dict(act=True, pooled=True, campaign=True))

            def send(request):
                self.assertEqual(request[2:], [*self.header[2:], rollout.VERSION, self.weights])
                if request[1] == draw:
                    self.assertTrue(gate.wait(5))
                case = campaign_case(*request[:3], track=True)
                return [case, self.header[4], self.packet(case)]

            yield send

        self.enterContext(patch.object(bridge, "_lane", lane))
        rows = worker.run_rollouts(lanes, self.model, schedule, progress, Event())
        self.assertEqual(completed, [(1, 2, draw + 1), (2, 2, draw)])
        self.assertEqual([(case["seed"], case["draw"]) for case, path in rows], schedule)
        self.assertTrue(all(len(path) == 1 for case, path in rows))
        state = ppo.initialize(self.model)
        prepared = worker.run_rollouts(lanes, self.model, schedule, progress, Event(), critic=state.critic)
        self.assertEqual([case for case, _ in rows], [case for case, _ in prepared])
        with ppo_profile.collect() as timing:
            profiled = worker.run_rollouts(lanes, self.model, schedule, progress, Event(), critic=state.critic)
        self.assertEqual([case for case, _ in rows], [case for case, _ in profiled])
        self.assertEqual(timing["attempts"], len(schedule))
        self.assertLessEqual(timing["worker_busy"], timing["worker_capacity"])
        for name in ("replay", "replay_encoding", "replay_inference"):
            self.assertGreaterEqual(timing[name], 0)
            self.assertEqual(timing[name], sum(path.timing[name] for _, path in profiled))
        old = ppo.update(state, [p for _, p in rows], 78, Event())[0]
        for result in (prepared, profiled):
            new = ppo.update(state, [p for _, p in result], 78, Event())[0]
            self.assertEqual(ppo.pack(old), ppo.pack(new))
        other = campaign_case(seed, draw + 1, 0, track=True)
        self.enterContext(patch.object(lanes, "send", return_value=[other, self.header[4], self.packet(other)]))
        progress = Mock()
        with self.assertRaisesRegex(ValueError, "Wrong Act case"):
            worker.run_rollouts(lanes, self.model, schedule[:1], progress, Event())
        progress.assert_not_called()
