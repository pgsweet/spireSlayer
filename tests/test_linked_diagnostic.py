import unittest

from tests.check_divine_catalog import BUILD
from tests.linked_diagnostic import collect
from tests.test_two_fights import trace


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


class LinkedDiagnosticTests(unittest.TestCase):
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
