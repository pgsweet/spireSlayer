"""Synthetic protocol tests; no local game files or native process required."""

from copy import deepcopy
import unittest
from unittest.mock import Mock, patch

import numpy as np

from src.training.divine import SUPPORTED_BUILD, read_turn
from src.training.observations import OBSERVATION_SIZE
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


def neural_opening():
    result = state()
    obs = result["observation"]
    player, enemy = obs["combat"]["creatures"]
    player.update(combat_id=0, max_hp=80)
    enemy.update(max_hp=39, next_move={"intents": [
        dict(intent_type="DebuffStrong", implementation="DebuffIntent")
    ]})
    obs["combat"]["max_energy"] = 3
    for card in obs["combat"]["piles"][0]["cards"]:
        card.update(model_id="STRIKE_IRONCLAD", upgrades=0, costs_x=False, energy_cost=1)
    for action in result["legal_actions"]:
        if action["kind"] == "end_turn":
            action["parameters"] = {}
    return result


class BattleTests(unittest.TestCase):
    def test_network_uses_hand_order_not_native_action_order_or_hidden_data(self):
        vectors = []

        def choose_second(vector, mask):
            vectors.append(vector.copy())
            np.testing.assert_array_equal(np.flatnonzero(mask), [0, 1, 2, 3, 4, 10])
            return np.eye(probe.ACTIONS)[1]

        with patch.object(probe.NeuralPolicy, "probabilities", side_effect=choose_second):
            for seed in probe.SEEDS:
                opening, final = neural_opening(), state(True)
                for result in (opening, final):
                    result["observation"]["run"].update(seed=seed)
                if seed == probe.SEEDS[1]:
                    opening["legal_actions"].reverse()
                    opening["observation"]["combat"]["piles"][1]["cards"][0]["secret"] = "other"
                    opening["scoring_features"] = {"score": 1}
                call = worker(opening, final)
                trace = probe.battle(call, seed=seed, network=0)
                self.assertEqual(call.call_args_list[1].args[1]["seed"], seed)
                self.assertEqual(call.call_args_list[2].args[1], {"action_id": "play-1"})
                self.assertEqual(probe.summary(trace)["seed"], seed)
        np.testing.assert_array_equal(*vectors)
        self.assertEqual(vectors[0][-OBSERVATION_SIZE + 6 + 5], 1)  # First enemy: visible debuff.

    def test_diagnostic_projection_does_not_relax_training_acceptance(self):
        opening = neural_opening()
        obs = opening["observation"]
        with self.assertRaisesRegex(ValueError, "build"):
            read_turn(obs)
        with self.assertRaisesRegex(ValueError, "intent"):
            read_turn(obs | {"game_build": SUPPORTED_BUILD})
        obs["combat"]["creatures"][1]["next_move"]["intents"][0]["implementation"] = "Other"
        call = worker(opening, state(True))
        with self.assertRaisesRegex(ValueError, "intent"):
            probe.battle(call, network=0)
        self.assertEqual(call.call_count, 2)

    def test_neural_replay_preserves_result_and_stops_before_rewards(self):
        for won in (True, False):
            call = worker(neural_opening(), state(won))
            with patch.object(probe.NeuralPolicy, "update", side_effect=AssertionError):
                trace = probe.battle(call, network=3)
                self.assertEqual(probe.battle(call, trace, network=3), trace)
            self.assertEqual([c.args[0] for c in call.call_args_list], ["hello", "reset", "step"] * 2)
            self.assertIs(probe.summary(trace)["victory"], won)

    def test_loss_control_rejects_victory_and_never_uses_a_policy(self):
        with patch.object(probe, "NeuralPolicy", side_effect=AssertionError):
            trace = probe.battle(worker(state(), state(False)), loss_check=True)
            self.assertEqual(trace[0]["action"], "end")
            with self.assertRaisesRegex(ValueError, "No defeat"):
                probe.battle(worker(state(), state(True)), loss_check=True)

    def test_invalid_modes_and_mismatched_seed_do_not_step(self):
        for args in (dict(network=True), dict(network=-1), dict(network=10), dict(draw_seed=-1),
                     dict(draw_seed=2**32), dict(draw_seed=True),
                     dict(seed="unknown"), dict(network=0, loss_check=True)):
            call = Mock()
            with self.subTest(args=args), self.assertRaises(ValueError):
                probe.battle(call, **args)
            call.assert_not_called()
        call = worker(neural_opening(), state(True))
        with self.assertRaisesRegex(ValueError, "Scenario changed"):
            probe.battle(call, seed=probe.SEEDS[1], network=0)
        self.assertEqual(call.call_count, 2)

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
        for invalid in (False, -1, 0.0):
            terminal = state(False)
            terminal["observation"]["combat"]["creatures"][0]["hp"] = invalid
            with self.subTest(hp=invalid), self.assertRaisesRegex(ValueError, "combatants"):
                probe.battle(worker(state(), terminal))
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
