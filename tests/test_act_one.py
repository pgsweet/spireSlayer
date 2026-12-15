"""Synthetic Divine run-mode examples, not evidence of a playable act."""

import unittest

from src.training.act_one import boss_result


def sample():
    coord = dict(col=2, row=15)
    choose = dict(action_id="go", kind="choose_map", parameters=dict(**coord, point_type="Boss"))
    play = dict(action_id="card", kind="play_card", parameters={})
    reward = dict(action_id="generate_room_rewards", kind="generate_room_rewards", parameters={})
    player = dict(side="Player", model_id="IRONCLAD", hp=17, alive=True)
    enemy = dict(side="Enemy", hp=6, alive=True)

    def frame(kind, actions, previous, **fields):
        obs = dict(schema_version=2, game_build=dict(assembly_sha256="unit", pck_sha256="test"),
                   run=dict(seed="sample", ascension=0), terminal=False, victory=False,
                   decision=dict(kind=kind, legal_actions=actions), **fields)
        return dict(observation=obs, terminated=False, victory=False, legal_actions=actions,
                    transition=previous)

    start = frame("map_choice", [choose], None,
                  map=dict(points=[dict(coord=coord, point_type="Boss")]))
    start["observation"]["run"]["act_index"] = 0
    fight = frame("combat_action", [play], dict(kind="choose_map", action_id="go", history_length=8),
                  combat=dict(creatures=[player, enemy]))
    end = frame("combat_action", [reward], dict(kind="play_card", action_id="card", history_length=9),
                combat=dict(creatures=[dict(player)]))
    return [start, fight, end]


class ActOneTests(unittest.TestCase):
    def test_multiple_steps_can_reuse_the_same_action_id_across_frames(self):
        start, fight, end = sample()
        another = dict(fight, transition=dict(kind="play_card", action_id="card", history_length=9))
        end["transition"]["history_length"] = 10
        self.assertIs(boss_result([start, fight, another, end]), True)
        another["transition"]["action_id"] = "not-offered"
        with self.assertRaises(ValueError):
            boss_result([start, fight, another, end])

    def test_clear_before_rewards_even_when_run_is_nonterminal(self):
        frames = sample()
        self.assertIs(boss_result(frames), True)
        frames[-1]["observation"]["combat"]["creatures"].append(dict(side="Enemy", hp=0, alive=False))
        self.assertIs(boss_result(frames), True)

    def test_only_confirmed_death_is_a_loss(self):
        frames = sample()
        end = frames[-1]
        obs = end["observation"]
        obs["combat"]["creatures"][0].update(hp=0, alive=False)
        obs["combat"]["creatures"].append(dict(side="Enemy", hp=6, alive=True))
        obs["terminal"] = end["terminated"] = True
        obs["decision"] = dict(kind="terminal", legal_actions=[])
        end["legal_actions"] = []
        self.assertIs(boss_result(frames), False)
        obs["combat"]["creatures"][0].update(hp=1, alive=True)
        with self.assertRaises(ValueError):
            boss_result(frames)

    def test_no_credit_for_wrong_node_act_or_unlinked_actions(self):
        for field, value in [
            ("act", 1), ("act", False), ("type", "Elite"), ("coord", 4),
            ("transition", "other"), ("seed", "unrelated"), ("history", 11), ("hash", "other")
        ]:
            start, fight, end = frames = sample()
            if field == "act":
                start["observation"]["run"]["act_index"] = value
            elif field == "type":
                start["legal_actions"][0]["parameters"]["point_type"] = value
                start["observation"]["map"]["points"][0]["point_type"] = value
            elif field == "coord":
                start["legal_actions"][0]["parameters"]["col"] = value
            elif field == "transition":
                end["transition"]["action_id"] = value
            elif field == "seed":
                fight["observation"]["run"]["seed"] = value
            elif field == "hash":
                end["observation"]["game_build"]["pck_sha256"] = value
            else:
                end["transition"]["history_length"] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                boss_result(frames)

    def test_rejects_ambiguous_incomplete_and_post_reward_evidence(self):
        for kind in ("map", "truncated", "extra", "boss", "enemy", "flags", "reward",
                     "pending", "transition", "menu", "isolated", "duplicate", "later_act"):
            start, fight, end = frames = sample()
            obs = end["observation"]
            if kind == "map":
                frames.pop(0)
            elif kind == "truncated":
                frames.pop()
            elif kind == "extra":
                frames.append(end)
            elif kind == "boss":
                start["observation"]["map"]["points"] *= 2
            elif kind == "enemy":
                obs["combat"]["creatures"].append(dict(side="Enemy", alive=True, hp=1))
            elif kind == "flags":
                end["terminated"] = True
            elif kind == "reward":
                end["legal_actions"].clear()
            elif kind == "pending":
                obs["outstanding_choice"] = {}
            elif kind == "transition":
                obs["decision"]["kind"] = "act_transition"
            elif kind == "menu":
                end["legal_actions"] = []
            elif kind == "duplicate":
                fight["legal_actions"] *= 2
            elif kind == "later_act":
                obs["run"]["act_index"] = 1
            else:
                end["terminated"] = end["victory"] = obs["terminal"] = obs["victory"] = True
            with self.subTest(kind=kind), self.assertRaises(ValueError):
                boss_result(frames)
