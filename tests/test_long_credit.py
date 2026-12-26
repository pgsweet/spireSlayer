"""V6 target assignment on completed campaigns, without native simulation."""

import base64
from copy import deepcopy
from hashlib import sha256
import json
from threading import Event
from unittest import TestCase
from unittest.mock import patch
import zlib

from src import campaign
from src.training import act_policy as act, ppo, rollout
from tests.check_act_pilot import BUILD, play
from tests.test_act_map import frame_for, point
from tests.test_act_policy import card_prompt, visible
from tests.test_campaign import campaign as campaign_frames
from tests.test_linked_policy import combat_frame
from tests.test_ppo_rollout import v1_packet
from tests.test_room_choices import action


def stage(*rooms, hp=0):
    return dict(route=[dict(point_type=r) for r in rooms], cleared=hp > 0, hp=hp,
                fights=sum(r in ("Monster", "Elite", "Boss") for r in rooms))


def record(recorder, depth, *, index=0, combat=False):
    frame = visible(combat_frame()) if combat else card_prompt()
    obs = frame["observation"]
    floor = depth + 1 if depth or index else 0
    obs["visible"]["floor"] = floor
    obs["run"].update(act_index=index, act_floor=floor)
    recorder.record(frame, frame["legal_actions"][0]["action_id"], index)


class LongCreditTests(TestCase):
    def decode(self, recorder, case):
        actor = act.ContextPolicy(31)
        digest = sha256(act.pack(actor)).hexdigest()
        packet = recorder.pack(case, digest)
        outcomes = []
        path = rollout.unpack(case, digest, packet, actor, outcomes=outcomes)
        self.assertEqual(sum(row[2] for row in path), case["fitness"])
        return outcomes, path

    def test_cross_act_after_boss_and_death_on_fifth_future_floor(self):
        r = rollout.Recorder(outcomes=True, long_term=True)
        record(r, 0)
        record(r, 1, combat=True)
        r.fight_result(True, act=0, depth=1, hp=24, maximum=80)
        record(r, 1)  # Room rewards after the boss.
        record(r, 0, index=1)
        r.fight_result(True, act=1, depth=1, hp=60, maximum=100)  # No alternatives in this fight.
        record(r, 5, index=1, combat=True)
        r.fight_result(False, act=1, depth=5, hp=0, maximum=100)
        case = dict(steps=26, fitness=5400, outcome="death", max_hp=100,
                    acts=[stage("Boss", hp=24), stage("Monster", "Shop", "RestSite", "Treasure", "Elite")])
        outcomes, path = self.decode(r, case)
        self.assertEqual(outcomes, [
            (-1, 1, 0, .3, 1, 1, 5 / 48),
            (1, 1, 0, .3, 0, 0, 4 / 48),
            (-1, 1, 0, .6, 0, 0, 4 / 48),
            (-1, 0, 0, .6, 0, 0, 4 / 48),
            (0, 0, 0, 0., 0, 0, 0.),
        ])
        for frame, _, _ in path:
            self.assertNotIn("fights", frame["observation"])
            self.assertEqual(frame["observation"]["visible"]["current_hp"], 70)
        state = ppo.initialize(act.ContextPolicy(31))
        digest = sha256(act.pack(state.actor)).hexdigest()
        path = ppo.prepare(case, digest, r.pack(case, digest), state.actor, state.critic)
        self.assertEqual(path.outcomes, outcomes)
        learned, metrics = ppo.update(state, [path], 123, Event(), extended=True)
        self.assertEqual(metrics["decisions"], len(outcomes))
        self.assertGreater(metrics["outcome_loss"], 0)
        self.assertTrue(learned.critic[:, 1:].any(axis=0).all())
        self.assertFalse(state.critic.any())

    def test_victory_censors_short_horizon_and_unreachable_fourth_boss(self):
        r = rollout.Recorder(outcomes=True, long_term=True)
        for i in range(3):
            record(r, 0, index=i)
            record(r, 1, index=i, combat=True)
            r.fight_result(True, act=i, depth=1, hp=20, maximum=80)
        case = dict(steps=21, fitness=14000, outcome="victory", max_hp=80,
                    acts=[stage("Boss", hp=20) for _ in range(3)])
        outcomes, _ = self.decode(r, case)
        self.assertEqual(outcomes[-3:], [(1, 1, 1, .25, 1, -1, 1 / 48),
                                         (-1, 1, 1, .25, 1, -1, 1 / 48),
                                         (1, 1, 1, .25, -1, -1, 0.)])

    def test_long_routes_saturate_progress_without_rescaling_shorter_targets(self):
        r = rollout.Recorder(outcomes=True, long_term=True)
        acts = []
        for index, height in enumerate((16, 17, 17)):
            record(r, 0, index=index)
            record(r, height, index=index, combat=True)
            r.fight_result(True, act=index, depth=height, hp=20, maximum=80)
            acts.append(stage(*(["Unknown"] * (height - 1)), "Boss", hp=20))
        case = dict(steps=120, fitness=14000, outcome="victory", max_hp=80, acts=acts)
        outcomes, _ = self.decode(r, case)
        self.assertEqual([row[-1] for row in outcomes], [1., 34 / 48, 34 / 48, 17 / 48, 17 / 48, 0.])

    def test_map_counts_completed_rooms_and_reaching_a_lethal_boss(self):
        points = [point(0, 1, "Monster", 0, 1), point(2, 1, "Monster", 1),
                  point(0, 2, "Elite", 0), point(1, 2, "Shop", 0),
                  point(0, 3, "Monster", 0), point(0, 4, "RestSite", 0),
                  point(0, 5, "Shop", 0), point(0, 6, "Boss")]
        r = rollout.Recorder(outcomes=True, long_term=True)
        r.record(visible(frame_for(points=points)), "choose_map:0:1", 0)
        r.fight_result(True, act=0, depth=1, hp=40, maximum=80)
        frame = visible(frame_for(0, points=points))
        frame["observation"]["visible"]["floor"] = 2
        r.record(frame, "choose_map:0:2", 0)
        # All remaining choices are forced. Only the first fight supplies next HP.
        r.fight_result(True, act=0, depth=2, hp=20, maximum=80)
        r.fight_result(True, act=0, depth=3, hp=12, maximum=80)
        r.fight_result(False, act=0, depth=6, hp=0, maximum=80)
        case = dict(steps=28, fitness=1300, outcome="death", max_hp=80,
                    acts=[stage("Monster", "Elite", "Monster", "RestSite", "Shop", "Boss")])
        outcomes, _ = self.decode(r, case)
        self.assertEqual(outcomes, [(-1, 0, 0, .5, 1, 1, 5 / 48), (-1, 0, 0, .25, 1, 0, 4 / 48)])

    def test_no_future_fight_on_event_death_and_preserve_visible_context(self):
        r = rollout.Recorder(outcomes=True, long_term=True)
        r.fight_result(True, act=0, depth=1, hp=18, maximum=80)
        frame = card_prompt()
        frame["observation"]["visible"].update(floor=3, upcoming=["Unknown"], future="SECRET")
        frame["observation"]["run"]["act_floor"] = 3
        r.record(frame, frame["legal_actions"][0]["action_id"], 0)
        case = dict(steps=14, fitness=130, outcome="death", max_hp=80,
                    acts=[stage("Monster", "RestSite", "Unknown")])
        outcomes, path = self.decode(r, case)
        self.assertEqual(outcomes, [(-1, 0, 0, -1, 0, 0, 0.)])
        projected = path[0][0]["observation"]["visible"]
        self.assertEqual(projected["upcoming"], ["Unknown"])
        self.assertNotIn("future", projected)

    def test_reject_missing_or_contradictory_evidence_even_with_recomputed_digest(self):
        r = rollout.Recorder(outcomes=True, long_term=True)
        record(r, 0)
        record(r, 1, combat=True)
        with self.assertRaisesRegex(ValueError, "fight"):
            r.fight_result(False, act=0, depth=1, hp=1, maximum=80)
        r.fight_result(False, act=0, depth=1, hp=0, maximum=80)
        actor = act.ContextPolicy(31)
        case = dict(steps=8, fitness=75, outcome="death", max_hp=80, acts=[stage("Monster")])
        packet = r.pack(case, "digest")
        data = json.loads(zlib.decompress(base64.b64decode(packet[1])))
        for changed in ([], [[2, 0, 1, 1, 80]], [[1, 0, 1, 0, 80]],
                        [[2, 0, 2, 0, 80]], [[True, 0, 1, 0, 80]], [[2, 0, 1, 0, 60]]):
            bad = v1_packet(case, "digest", dict(data, fights=changed))
            with self.subTest(changed=changed), self.assertRaises(ValueError):
                rollout.unpack(case, "digest", bad, actor)
        for field, value in (("floor", 6), ("floor", 2), ("floor", True), ("target", 42)):
            changed = deepcopy(data)
            changed["rows"][0][0]["visible"][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                rollout.unpack(case, "digest", v1_packet(case, "digest", changed), actor)

    def test_pilot_carries_verifiable_results_through_forced_combat(self):
        frames = campaign_frames(loss=0, event_fight=True)
        option = dict(option_index=1, text_key="NEOW.pages.INITIAL.options.OTHER", is_proceed=False)
        frames[0]["observation"]["event"]["options"].append(dict(option, chosen=False, locked=False))
        frames[0]["legal_actions"].append(action("choose_event:1:" + option["text_key"], "choose_event", **option))
        steps = iter(frames)

        def call(method, params=None):
            if method == "hello":
                return dict(supported_subset="Ironclad A0 frozen campaign v1", game_build=BUILD,
                            server="sts2-native-sim-godot", protocol_version=1,
                            observation_schema_version=2, certifying=False,
                            methods=["hello", "run_reset", "run_step", "close"])
            frame = next(steps)
            if frame is frames[1]:
                frame["transition"]["action_id"] = params["action_id"]
            return frame

        actor = act.ContextPolicy(31)
        recorder = rollout.Recorder(outcomes=True, long_term=True)
        with patch("tests.check_act_pilot.verify_decision"):
            result = play(call, actor, "test", 42, network=0, campaign=True, track=True, recorder=recorder)
        outcomes, _ = self.decode(recorder, campaign.training_case(result))
        self.assertEqual(outcomes, [(-1, 0, 0, 0., 0, 0, 0.)])
