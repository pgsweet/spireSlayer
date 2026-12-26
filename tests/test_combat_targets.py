"""V7 labels from completed combats, including forced steps between decisions."""

import base64
from copy import deepcopy
from hashlib import sha256
import json
from threading import Event
from unittest import TestCase
from unittest.mock import patch
import zlib

from src import act_worker, campaign
from src.training import act_policy, ppo, rollout
from src.training.combat_targets import turn_evidence
from tests.check_act_pilot import BUILD
from tests.test_act_policy import card_prompt, visible
from tests.test_campaign import campaign as campaign_frames
from tests.test_linked_policy import combat_frame
from tests.test_long_credit import record, stage
from tests.test_ppo_rollout import v1_packet


def battle(turn, hp=70):
    frame = visible(combat_frame())
    obs = frame["observation"]
    obs["combat"]["turn"] = turn
    obs["combat"]["creatures"][0].update(hp=hp, alive=hp > 0)
    obs["visible"].update(current_hp=hp, floor=2)
    obs["run"]["act_floor"] = 2
    frame["transition"] = {}
    return frame


def defeat(*defeated):
    frame = battle(3, 0)
    frame["enemy_outcomes"] = [dict(combat_id=key, outcome="defeated") for key in defeated]
    frame["observation"]["combat"]["creatures"] = [
        c for c in frame["observation"]["combat"]["creatures"] if c["combat_id"] not in defeated]
    return frame


class CombatTargetTests(TestCase):
    def test_campaign_worker_collects_combat_outcomes_after_forced_entry(self):
        actor = act_policy.CombatPolicy(31)
        data = act_policy.pack(actor)
        seed = act_worker.PPO_POOL[0]
        request = [seed, 42, 0, act_policy.COMBAT_VERSION, sha256(data).hexdigest(), rollout.VERSION, data]
        frames = campaign_frames(loss=0)
        for frame in frames:
            frame["observation"]["run"]["seed"] = seed
        frame = frames[-2]
        source = combat_frame()
        frame["legal_actions"][:] = source["legal_actions"]
        frame["observation"]["combat"] = source["observation"]["combat"]
        frame["observation"]["visible"]["floor"] = frame["observation"]["run"]["act_floor"] = 2
        steps = iter(frames)

        def call(method, params=None):
            if method == "hello":
                return dict(supported_subset="Ironclad A0 frozen campaign v1", game_build=BUILD,
                            server="sts2-native-sim-godot", protocol_version=1,
                            observation_schema_version=2, certifying=False,
                            methods=["hello", "run_reset", "run_step", "close"])
            return next(steps)

        def sample(decision, model, rng):
            return "end" if "end" in decision.slots else next(k for k in decision.slots if k)

        with patch("tests.check_act_pilot.verify_decision"), patch.object(act_policy.Decision, "sample", sample):
            case, digest, packet = campaign.training_request(call, request)
        self.assertEqual(digest, request[4])
        outcomes = []
        rollout.unpack(case, digest, packet, actor, outcomes=outcomes)
        self.assertEqual([row[-3:] for row in outcomes], [(0, 70 / 80, 0.)])

    def test_credit_final_defeat_only_and_ignore_escape(self):
        frames = [battle(1), battle(1), battle(2, 60), battle(3, 54), defeat(8)]
        # Downed on turn one, revived on turn two, defeated on turn three.
        frames[1]["observation"]["combat"]["creatures"][1].update(alive=False, hp=0)
        frames[-1]["enemy_outcomes"].append(dict(combat_id=3, outcome="escaped"))
        for frame in frames[1:]:
            frame["observation"]["combat"]["creatures"].pop()
        self.assertEqual(turn_evidence(frames, [0, 2, 3]), [(0, 60, 2), (0, 54, 1), (1, 0, 0)])

    def test_forced_action_and_same_step_summon_between_decisions(self):
        frames = [battle(1), battle(1), battle(1), battle(2, 65), defeat(42)]
        frames[1]["transition"]["enemy_summons"] = None
        frames[2]["transition"]["enemy_summons"] = [dict(combat_id=42)]
        self.assertEqual(turn_evidence(frames, [0, 2, 3]), [(1, 65, 1), (0, 65, 1), (0, 0, 0)])
        frames[3]["observation"]["visible"]["current_hp"] = 64
        with self.assertRaisesRegex(ValueError, "HP"):
            turn_evidence(frames, [0, 2, 3])

    def test_nested_prompt_uses_its_own_hp_and_failed_fight_can_retry(self):
        actor = act_policy.CombatPolicy(31)
        recorder = rollout.Recorder(outcomes=True, long_term=True, combat=True)
        first, prompt, next_turn = battle(1), card_prompt(), battle(2, 65)
        prompt["observation"]["combat"] = battle(1, 60)["observation"]["combat"]
        prompt["observation"]["visible"].update(current_hp=60, floor=2)
        prompt["observation"]["run"]["act_floor"] = 2
        prompt["transition"] = {}
        frames = [first, prompt, next_turn, defeat(3)]
        recorder.record(first, "right", 0, step=0)
        recorder.record(prompt, prompt["legal_actions"][0]["action_id"], 0, step=1)
        case = dict(steps=5, fitness=75, outcome="death", max_hp=80, acts=[stage("Monster")])
        with self.assertRaisesRegex(ValueError, "combat frames"):
            recorder.fight_result(False, act=0, depth=1, hp=0, maximum=80)
        with self.assertRaisesRegex(ValueError, "fight result"):
            recorder.pack(case, "digest")
        recorder.fight_result(False, act=0, depth=1, hp=0, maximum=80, frames=frames)
        outcomes = []
        rows = rollout.unpack(case, "digest", recorder.pack(case, "digest"), actor, outcomes=outcomes)
        self.assertEqual(rows[1][0]["observation"]["combat"], {})
        self.assertEqual([row[-3:] for row in outcomes], [(0, 5 / 80, .2), (0, 0., .2)])

    def packet(self):
        recorder = rollout.Recorder(outcomes=True, long_term=True, combat=True)
        record(recorder, 0)
        frames = [None, battle(1), battle(1), battle(2, 62), defeat(3)]
        frames[2]["observation"]["combat"]["creatures"][2].update(hp=0, alive=False)
        frames[3]["observation"]["combat"]["creatures"][2].update(hp=0, alive=False)
        frames[3]["observation"]["combat"]["playable_targets"][0] = [8]
        frames[3]["legal_actions"].pop(0)
        for step, action in ((1, "right"), (3, "end")):
            recorder.record(frames[step], action, 0, step=step)
        recorder.fight_result(False, act=0, depth=1, hp=0, maximum=80, frames=frames)
        actor = act_policy.CombatPolicy(31)
        digest = sha256(act_policy.pack(actor)).hexdigest()
        case = dict(steps=5, fitness=75, outcome="death", max_hp=80, acts=[stage("Monster")])
        return actor, case, digest, recorder.pack(case, digest)

    def test_ppo_receives_ten_labels_without_future_actor_input(self):
        actor, case, digest, packet = self.packet()
        outcomes = []
        rows = rollout.unpack(case, digest, packet, actor, outcomes=outcomes)
        self.assertEqual(outcomes, [
            (-1, 0, 0, 0., 0, 0, 0., -1, -1, -1),
            (0, 0, 0, 0., 0, 0, 0., 1, .1, .2),
            (0, 0, 0, 0., 0, 0, 0., 0, 62 / 80, 0.),
        ])
        self.assertEqual(rows[1][0]["observation"]["visible"]["current_hp"], 70)
        self.assertEqual([row[2] for row in rows], [0, 0, 75])
        state = ppo.initialize(actor)
        trajectory = ppo.prepare(case, digest, packet, actor, state.critic)
        self.assertEqual(trajectory.outcomes, outcomes)
        learned, metrics = ppo.update(state, [trajectory], 123, Event(), extended=True)
        self.assertGreater(metrics["outcome_loss"], 0)
        self.assertTrue(learned.critic[:, -3:].any(axis=0).all())
        self.assertFalse(state.critic.any())

    def test_reject_changed_evidence_even_with_recomputed_digest(self):
        actor, case, digest, packet = self.packet()
        data = json.loads(zlib.decompress(base64.b64decode(packet[1])))
        for index, evidence in ((0, [0, 70, 0]), (1, None), (1, [True, 62, 1]), (1, [0, 62, -1]),
                                (1, [0, -1, 1]), (1, [0, 62, 30]), (1, [1, 0, 0]), (2, [0, 17, 0])):
            changed = deepcopy(data)
            changed["rows"][index][4] = evidence
            with self.subTest(evidence=evidence), self.assertRaises(ValueError):
                rollout.unpack(case, digest, v1_packet(case, digest, changed), actor)
        with self.assertRaisesRegex(ValueError, "PPO step"):
            rollout.unpack(case, digest, packet, act_policy.ContextPolicy(31))
