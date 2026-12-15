"""Synthetic protocol tests; no local game files or native process required."""

from copy import deepcopy
import unittest
from unittest.mock import Mock, patch

from tests import check_divine_battle as probe


def state(outcome=None):
    finished = outcome is not None
    won = outcome is True
    hand = [dict(net_id=i, instance_id=str(i), target_type="AnyEnemy") for i in range(5)]
    plays = [dict(kind="play_card", action_id=f"play-{i}",
                  parameters=dict(card_id=i, instance_id=str(i), target_id=1)) for i in range(5)]
    actions = [] if finished else plays + [dict(kind="end_turn", action_id="end")]
    creatures = [dict(side="Player", model_id="IRONCLAD", alive=outcome is not False,
                      hp=0 if outcome is False else 80)]
    if not won:
        creatures.append(dict(side="Enemy", model_id="SHRINKER_BEETLE", combat_id=1, alive=True, hp=39))
    piles = [dict(name="Hand", cards=hand), dict(name="DrawPile", cards=[{}] * 5)]
    piles.extend(dict(name=name, cards=[]) for name in ("DiscardPile", "ExhaustPile", "PlayPile"))
    obs = dict(game_build=probe.BUILD, schema_version=2, run=dict(seed="SPIRETEST1", ascension=0),
               combat=dict(phase="Play", turn=1, creatures=creatures, piles=piles, energy=3),
               terminal=finished, victory=won,
               decision=dict(kind="terminal" if finished else "combat_action", legal_actions=actions))
    return dict(observation=obs, state_hash="A" * 64, legal_actions=actions,
                terminated=finished, victory=won)


def worker(opening, final):
    def respond(method, params=None):
        if method == "hello":
            return dict(server="sts2-native-sim-godot", protocol_version=1,
                        observation_schema_version=2, game_build=probe.BUILD)
        if method == "reset":
            return opening
        if method == "step":
            return final | {"transition": params}
        raise AssertionError(method)
    return Mock(side_effect=respond)


class BattleTests(unittest.TestCase):
    def test_replay_stops_at_either_terminal_result(self):
        for victory in (True, False):
            with self.subTest(victory=victory):
                call = worker(state(), state(victory))
                first = probe.battle(call)
                self.assertEqual([c.args[0] for c in call.call_args_list], ["hello", "reset", "step"])
                self.assertEqual(call.call_args_list[1].args[1], probe.SCENARIO)
                again = probe.battle(worker(state(), state(victory)), first)
                self.assertEqual(probe.summary(first), probe.summary(again))
                self.assertIs(probe.summary(first)["victory"], victory)

    def test_divergence_prevents_further_actions(self):
        first = probe.battle(worker(state(), state(True)))
        for key, different in (("observation", {}), ("state_hash", "F" * 64), ("action", "other")):
            expected = deepcopy(first)
            expected[0][key] = different
            call = worker(state(), state(True))
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "decision 0"):
                probe.battle(call, expected)
            self.assertEqual(call.call_count, 2)

    def test_rejects_invalid_openings_before_step(self):
        for issue in ("hand", "target", "duplicate", "reward", "phase", "seed", "pending", "missing"):
            initial = state()
            obs, actions = initial["observation"], initial["legal_actions"]
            if issue == "hand":
                obs["combat"]["piles"][1]["cards"].pop()
            elif issue == "target":
                actions[0]["parameters"]["target_id"] = 2
            elif issue == "duplicate":
                actions[0]["parameters"] = actions[1]["parameters"]
            elif issue == "reward":
                actions[0]["kind"] = "generate_room_rewards"
            elif issue == "phase":
                obs["combat"]["phase"] = "Enemy"
            elif issue == "seed":
                obs["run"]["seed"] = "other"
            elif issue == "pending":
                obs["outstanding_choice"] = {}
            else:
                actions.pop()
            call = worker(initial, state(True))
            with self.subTest(issue=issue), self.assertRaises(ValueError):
                probe.battle(call)
            self.assertEqual(call.call_count, 2)

    def test_conflicting_outcomes_and_timeouts_never_score(self):
        for field in ("terminated", "victory"):
            terminal = state(True)
            terminal[field] = False
            with self.assertRaises(ValueError):
                probe.battle(worker(state(), terminal))
        terminal = state(False)
        terminal["observation"]["victory"] = terminal["victory"] = True
        with self.assertRaises(ValueError):
            probe.battle(worker(state(), terminal))
        with patch.object(probe, "MAX_STEPS", 0), self.assertRaisesRegex(ValueError, "Step limit"):
            probe.battle(worker(state(), state(True)))
        with self.assertRaises(TimeoutError):
            probe.battle(Mock(side_effect=TimeoutError))
