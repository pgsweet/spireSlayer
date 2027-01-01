"""V8 attributes observed outcomes only to a single resolved combat action."""

import base64
from copy import deepcopy
from hashlib import sha256
import json
from threading import Event
from unittest import TestCase
from unittest.mock import patch
import zlib

from src import act_worker, campaign
from src.training import act_policy, ppo, ppo_net, rollout
from tests.check_act_pilot import BUILD
from tests.test_campaign import campaign as campaign_frames
from tests.test_combat_targets import battle, defeat
from tests.test_long_credit import record, stage
from tests.test_ppo_rollout import v1_packet


def after(frame, action, kind="play_card"):
    frame["transition"].update(action_id=action, kind=kind)
    return frame


def recording():
    return rollout.Recorder(outcomes=True, long_term=True, combat=True, action=True)


class ActionTargetTests(TestCase):
    def test_action_evidence_needs_the_turn_ledger(self):
        with self.assertRaisesRegex(ValueError, "turn evidence"):
            rollout.Recorder(outcomes=True, long_term=True, action=True)

    def test_worker_terminal_attack_credited_before_later_forced_defeat(self):
        actor = act_policy.ActionPolicy(31)
        data = act_policy.pack(actor)
        seed = act_worker.COMBAT_POOL[0]
        request = [seed, 42, 0, act_policy.ACTION_VERSION, sha256(data).hexdigest(), rollout.VERSION, data]
        frames = campaign_frames(loss=1)
        for frame in frames:
            frame["observation"]["run"]["seed"] = seed
        # First boss, only one living enemy. Kill is confirmed by the ledger,
        # even though the creature disappears on the room-clear frame.
        current, end = frames[3:5]
        source = battle(2)
        obs = current["observation"]
        obs["visible"]["floor"] = obs["run"]["act_floor"] = 2
        obs["combat"] = source["observation"]["combat"]
        obs["combat"]["creatures"].pop(1)
        obs["combat"]["creatures"][1]["hp"] = 6
        obs["combat"]["playable_targets"][0] = [3]
        current["legal_actions"][:] = [a for a in source["legal_actions"] if a["action_id"] != "left"]
        end["enemy_outcomes"].pop(0)
        after(end, "right")
        steps = iter(frames)

        def call(method, params=None):
            if method == "hello":
                return dict(supported_subset="Ironclad A0 frozen campaign v1", game_build=BUILD,
                            server="sts2-native-sim-godot", protocol_version=1,
                            observation_schema_version=2, certifying=False,
                            methods=["hello", "run_reset", "run_step", "close"])
            return next(steps)

        def sample(decision, model, rng):
            return "right" if "right" in decision.slots else next(k for k in decision.slots if k)

        with patch("tests.check_act_pilot.verify_decision"), patch.object(act_policy.Decision, "sample", sample):
            case, digest, packet = campaign.training_request(call, request)
        self.assertEqual(digest, request[4])
        self.assertEqual(case["outcome"], "death")
        state = ppo.initialize(actor)
        replay = ppo.prepare(case, digest, packet, actor, state.critic)
        self.assertEqual([row[-3:] for row in replay.outcomes], [(1., 0., 1)])
        learned, metrics = ppo.update(state, [replay], 31, Event(), extended=True)
        self.assertEqual(metrics["decisions"], 1)
        self.assertTrue(learned.critic[:, -3:].any(axis=0).all())
        self.assertFalse(state.critic.any())

    def packet(self, model=act_policy.ActionPolicy):
        recorder = recording()
        record(recorder, 0)
        # A block, a costly attack and then a forced step before end turn.
        # One foe dies on the attack. The other is damaged by the forced step.
        frames = [None, battle(1), after(battle(1), "block"), after(battle(1, 66), "right"),
                  after(battle(1, 65), "left"), after(defeat(3), "end", "end_turn")]
        frames[3]["observation"]["combat"]["creatures"].pop()
        last = frames[4]
        last["observation"]["combat"]["creatures"].pop()
        last["observation"]["combat"]["creatures"][1]["hp"] = 15
        last["observation"]["combat"]["playable_targets"][0] = [8]
        last["legal_actions"].pop(0)
        for i, action in ((1, "block"), (2, "right"), (4, "end")):
            recorder.record(frames[i], action, 0, step=i)
        recorder.fight_result(False, act=0, depth=1, hp=0, maximum=80, frames=frames)
        actor = model(31)
        digest = sha256(act_policy.pack(actor)).hexdigest()
        case = dict(steps=5, fitness=75, outcome="death", max_hp=80, acts=[stage("Monster")])
        return actor, case, digest, recorder.pack(case, digest)

    def test_only_v10_training_batches_replay_and_preserves_outcome_order(self):
        with patch.object(ppo_net, "encode_v10", wraps=ppo_net.encode_v10) as batched:
            for model in (act_policy.ActionPolicy, act_policy.V10Policy):
                actor, case, digest, packet = self.packet(model)
                state = ppo.initialize(actor)
                labels = []
                path = rollout.unpack(case, digest, packet, actor, outcomes=labels)
                batched.assert_not_called()
                replay = ppo.prepare(case, digest, packet, actor, state.critic)
                self.assertEqual(replay.outcomes, labels)
                self.assertEqual(replay.rewards, [reward for _, _, reward in path])
                self.assertEqual(len(replay.samples), 4)
                self.assertEqual(batched.call_count, int(model is act_policy.V10Policy))
                for (frame, action, _), sample in zip(path, replay.samples, strict=True):
                    self.assertEqual(act_policy.encode_act(frame, campaign=True, model=actor).slots[sample.action],
                                     action)

    def test_only_immediate_losses_are_attributed_to_selected_action(self):
        actor, case, digest, packet = self.packet()
        outcomes = []
        path = rollout.unpack(case, digest, packet, actor, outcomes=outcomes)
        self.assertEqual([len(t) for t in outcomes], [13] * 4)
        self.assertEqual([t[-3:] for t in outcomes], [
            (-1, -1, -1), (0., 0., 0), (7 / 32, 4 / 80, 1), (-1, -1, -1)])
        self.assertEqual([t[7] for t in outcomes], [-1, 1, 1, 0])
        self.assertEqual([r for _, _, r in path], [0, 0, 0, 75])
        self.assertEqual(path[2][0]["observation"]["visible"]["current_hp"], 70)
        self.assertEqual(len(path[2][0]["observation"]["combat"]["creatures"]), 3)

    def test_corrupted_immediate_evidence_rejected_even_with_new_digest(self):
        actor, case, digest, packet = self.packet()
        data = json.loads(zlib.decompress(base64.b64decode(packet[1])))
        valid = data["rows"][2][5]
        for index, evidence in ((0, valid), (1, valid), (2, [0, 1, 66, [0, 8]]),
                                (2, [0, 1, 66, [0]]), (2, [0, 1, True, [0, 7]]),
                                (2, [0, 1, 66, [False, 7]]), (2, [0, 1, 81, [0, 7]]),
                                (2, [0, 2, 66, [0, 7]]), (2, [-1, 1, 66, [0, 7]]),
                                (3, [2, 1, 65, [0]])):
            changed = deepcopy(data)
            changed["rows"][index][5] = evidence
            with self.subTest(index=index, evidence=evidence), self.assertRaises(ValueError):
                rollout.unpack(case, digest, v1_packet(case, digest, changed), actor)
        data["rows"][2][4][0] = 0
        with self.assertRaisesRegex(ValueError, "defeat"):
            rollout.unpack(case, digest, v1_packet(case, digest, data), actor)
        with self.assertRaisesRegex(ValueError, "PPO step"):
            rollout.unpack(case, digest, packet, act_policy.CombatPolicy(31))

    def test_prompt_turn_change_revival_escape_and_spawn_are_censored(self):
        for problem in ("prompt", "turn", "revival", "escape", "summon"):
            recorder = recording()
            first, result, end = battle(1), after(battle(1), "left"), defeat(3)
            obs = result["observation"]
            if problem == "prompt":
                obs["decision"]["kind"] = "card_choice"
            elif problem == "turn":
                obs["combat"]["turn"] = 2
            elif problem == "revival":
                obs["combat"]["creatures"][1].update(alive=False, hp=0)
            elif problem == "escape":
                obs["combat"]["creatures"].pop(1)
                end["observation"]["combat"]["creatures"].pop(1)
                end["enemy_outcomes"].append(dict(combat_id=8, outcome="escaped"))
            else:
                result["transition"]["enemy_summons"] = [dict(combat_id=31)]
            recorder.record(first, "left", 0, step=0)
            recorder.fight_result(False, act=0, depth=1, hp=0, maximum=80, frames=[first, result, end])
            with self.subTest(problem=problem):
                self.assertIsNone(recorder.rows[0][5])

    def test_mismatched_transition_rejected_before_mutating_recorder_and_retry(self):
        recorder = recording()
        first, result = battle(1), after(battle(1), "right")
        recorder.record(first, "left", 0, step=0)
        original = deepcopy(recorder.rows)
        frames = [first, result, defeat(3)]
        with self.assertRaisesRegex(ValueError, "action"):
            recorder.fight_result(False, act=0, depth=1, hp=0, maximum=80, frames=frames)
        self.assertEqual(original, recorder.rows)
        after(result, "left")
        result["observation"]["combat"]["creatures"].reverse()
        result["observation"]["combat"]["creatures"][1]["hp"] -= 6
        recorder.fight_result(False, act=0, depth=1, hp=0, maximum=80, frames=frames)
        self.assertEqual(recorder.rows[0][5], (2, 1, 70, [6, 0]))
