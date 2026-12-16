from copy import deepcopy
import unittest
from unittest.mock import patch

from src.training.act_one import _decision
from tests.check_divine_catalog import BUILD
from tests.check_linked import diagnostic, verify_decision
from tests.linked_diagnostic import collect
from tests.test_two_fights import trace
from src.training.two_fights import check_two_fights


def worker(frames, calls):
    def call(method, params):
        index = len(calls)
        calls.append(method)
        if not index:
            assert method == "run_reset" and params["use_character_starting_loadout"]
        else:
            assert method == "run_step" and params == {"action_id": frames[index]["transition"]["action_id"]}
        frame = frames[index]
        obs = frame["observation"]
        obs["run"]["seed"] = "SPIRETEST1"
        obs["game_build"] = dict(BUILD, version="test")
        return frame
    return call


def long_trace():
    """Stretch both fights to 27 decisions each, keeping a single forced action."""
    frames = trace()
    for entry in (7, 1):
        for _ in range(26):
            extra = deepcopy(frames[entry])
            extra["transition"] = dict(kind="play_card", action_id="card")
            frames.insert(entry + 1, extra)
    for i, frame in enumerate(frames[1:], 1):
        frame["transition"]["history_length"] = i
        frame["observation"]["run"]["rng_counters"]["shuffle"] = i
    return frames


class LinkedDiagnosticTests(unittest.TestCase):
    def test_collection_validates_links_in_linear_passes(self):
        frames, calls = long_trace(), []
        with patch("src.training.two_fights._decision", wraps=_decision) as decisions:
            self.assertEqual(collect(worker(frames, calls), card=1), frames)
        self.assertEqual(len(calls), len(frames))
        self.assertLessEqual(decisions.call_count, 2 * len(frames))

    def test_late_bad_link_stops_before_next_action(self):
        for issue in ("history", "kind", "rewind", "missing_stream", "menu", "build"):
            frames, calls = long_trace(), []
            index = len(frames) - 3
            frame = frames[index]
            if issue == "history":
                frame["transition"]["history_length"] -= 1
            elif issue == "kind":
                frame["transition"]["kind"] = "end_turn"
            elif issue == "rewind":
                frame["observation"]["run"]["rng_counters"]["shuffle"] = 0
            elif issue == "missing_stream":
                frames[index - 1]["observation"]["run"]["rng_counters"]["other"] = 1
            elif issue == "menu":
                frame["observation"]["decision"]["legal_actions"] = []
            call = worker(frames, calls)

            def reply(method, params):
                result = call(method, params)
                if issue == "build" and result is frame:
                    result["observation"]["game_build"]["version"] = "changed"
                return result

            with self.subTest(issue=issue), self.assertRaises(ValueError):
                collect(reply, card=1)
            self.assertEqual(len(calls), index + 1)

    def test_final_check_rejects_mutation_of_earlier_response(self):
        frames, calls = trace(), []
        call = worker(frames, calls)

        def reply(method, params):
            result = call(method, params)
            if result is frames[-1]:
                frames[1]["transition"]["history_length"] = 0
            return result

        with self.assertRaisesRegex(ValueError, "Broken action history"):
            collect(reply, card=1)

    def test_wrong_host_fails_before_reset(self):
        calls = []

        def wrong_host(method):
            calls.append(method)
            return dict(server="other")

        with self.assertRaises(ValueError):
            diagnostic(wrong_host, card=None)
        self.assertEqual(calls, ["hello"])

    def test_unexpected_starter_inventory_and_roster_stop_before_next_action(self):
        frames = trace()
        with self.assertRaises(ValueError):
            verify_decision(frames[0])
        for index in (0, 1, 2):
            frames, calls = trace(), []
            if index == 2:
                frames[2]["observation"]["combat"]["creatures"].append(
                    dict(side="Enemy", hp=1, alive=True, combat_id=7, model_id="SPAWN"))
            else:
                frames[index]["scoring_features"]["deck"].pop()
            with self.assertRaises(ValueError):
                collect(worker(frames, calls), card=1)
            self.assertEqual(len(calls), 2 if index < 2 else 3)

    def test_native_play_checks_hand_target_and_end_turn(self):
        frame = trace()[1]
        combat = frame["observation"]["combat"]
        combat.update(phase="Play", playable_targets=[[1]], piles=[dict(name="Hand", cards=[
            dict(net_id=0, instance_id="c", target_type="AnyEnemy")])])
        params = frame["legal_actions"][0]["parameters"]
        params.update(card_id=0, instance_id="c", target_id=1)
        with self.assertRaises(ValueError):
            verify_decision(frame)
        frame["legal_actions"].append(dict(kind="end_turn", action_id="end_turn", parameters={}))
        verify_decision(frame)
        for field, invalid in (("card_id", False), ("instance_id", "other"), ("target_id", 9)):
            saved = params[field]
            params[field] = invalid
            with self.assertRaises(ValueError):
                verify_decision(frame)
            params[field] = saved
        combat["phase"] = "Enemy"
        with self.assertRaises(ValueError):
            verify_decision(frame)

    def test_first_loss_preserves_confirmed_points_without_requesting_rewards(self):
        frames, calls = trace()[:3], []
        end = frames[-1]
        end["terminated"] = end["observation"]["terminal"] = True
        end["observation"]["decision"]["kind"] = "terminal"
        end["legal_actions"].clear()
        end["scoring_features"]["current_hp"] = 0
        end["observation"]["combat"]["creatures"][0].update(hp=0, alive=False)
        result = check_two_fights(collect(worker(frames, calls), card=None))
        self.assertEqual(len(calls), 3)
        self.assertFalse(result.first_won)
        self.assertIsNone(result.second_won)
        self.assertIsNone(result.card_taken)
        self.assertEqual(result.enemy_points, 1)
        del end["enemy_outcomes"]
        with self.assertRaises(ValueError):
            check_two_fights(frames)

    def test_stop_before_second_rewards_and_replay_both_branches(self):
        for card in (1, None):
            calls = []
            frames = trace(skip=card is None)
            result = collect(worker(frames, calls), card=card)
            self.assertEqual(result, frames)
            self.assertEqual(calls, ["run_reset"] + ["run_step"] * 8)
            repeat = trace(skip=card is None)
            self.assertEqual(collect(worker(repeat, []), card=card, reference=result), frames)

    def test_stop_before_next_action_on_divergence_or_missing_feed(self):
        reference = collect(worker(trace(), []), card=1)
        for index in range(len(reference)):
            calls = []
            frames = trace()
            frames[index]["state_hash"] = "other"
            with self.subTest(index=index), self.assertRaises(ValueError):
                collect(worker(frames, calls), card=1, reference=reference)
            self.assertEqual(len(calls), index + 1)
        frames, calls = trace(), []
        del frames[2]["enemy_outcomes"]
        with self.assertRaises(ValueError):
            collect(worker(frames, calls), card=1)
        self.assertEqual(len(calls), 3)

    def test_no_retry_no_unsupported_branch_or_extra_reset(self):
        calls = []
        for card in (-1, False, "1"):
            with self.assertRaises(ValueError):
                collect(worker(trace(), calls), card=card)
        self.assertFalse(calls)
        with self.assertRaises(ValueError):
            collect(worker(trace(), calls), card=9)
        self.assertEqual(len(calls), 5)
        frames, calls = trace(), []
        frames[0]["observation"]["map"]["points"][0]["children"].clear()
        with self.assertRaises(ValueError):
            collect(worker(frames, calls), card=1)
        self.assertEqual(calls, ["run_reset"])

    def test_wrong_card_stops_before_room_exit(self):
        frames, calls = trace(), []
        frames[5]["observation"]["run"]["deck"][-1] = "Z"
        frames[5]["scoring_features"]["deck"][-1]["model_id"] = "Z"
        with self.assertRaises(ValueError):
            collect(worker(frames, calls), card=1)
        self.assertEqual(len(calls), 6)
