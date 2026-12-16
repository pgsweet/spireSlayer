"""Linked synthetic Divine results. No native workers or model updates."""

import unittest
from copy import deepcopy

from src.training.two_fights import check_two_fights, verify_replay
from tests.test_room_choices import action, menu, returned_map, rewards


def trace(*, skip=False, loss=False):
    path = returned_map()
    first = deepcopy(path)
    first["observation"]["map"].update(visited=[], current=None)
    first["legal_actions"][:] = [action("choose_map:1:0", "choose_map", col=1, row=0,
                                        point_type="Monster")]
    player = dict(combat_id=0, side="Player", model_id="IRONCLAD", hp=80, max_hp=80, alive=True)
    foe = dict(combat_id=1, side="Enemy", model_id="A", hp=10, alive=True)
    shot = action("card", "play_card")
    generate = action("generate_room_rewards", "generate_room_rewards")
    battle = menu("combat_action", [shot], combat=dict(creatures=[player, foe]),
                  inventory=dict(relics=[dict(model_id="BLOOD")], potions=[None]))
    del battle["observation"]["run"]["act_index"]
    cleared = deepcopy(battle)
    cleared["legal_actions"][:] = [generate]
    cleared["observation"]["combat"]["creatures"].pop()
    cleared["enemy_outcomes"] = [dict(combat_id=1, model_id="A", outcome="defeated")]

    offers = rewards()
    offers["observation"]["room_rewards"]["current_hp"] = 70
    for option in offers["observation"]["room_rewards"]["rewards"][1]["options"]:
        option["upgrades"] = 0
    gold = deepcopy(offers)
    gold["observation"]["room_rewards"]["rewards"][0]["resolved"] = True
    del gold["legal_actions"][:2]
    card = deepcopy(gold)
    card["observation"]["room_rewards"]["rewards"][1]["resolved"] = True
    del card["legal_actions"][:-1]
    second, end = deepcopy(battle), deepcopy(cleared)
    second["observation"]["combat"]["creatures"].append(dict(foe, combat_id=2))
    end["enemy_outcomes"].append(dict(combat_id=2, model_id="A", outcome="defeated"))
    if loss:
        end["legal_actions"].clear()
        obs = end["observation"]
        obs["decision"]["kind"] = "terminal"
        obs["terminal"] = end["terminated"] = True
        obs["combat"]["creatures"][0].update(hp=0, alive=False)
        obs["combat"]["creatures"].append(dict(foe, combat_id=2))
        end["enemy_outcomes"][1]["outcome"] = "alive"

    frames = [first, battle, cleared, offers, gold, card, path, second, end]
    for i, frame in enumerate(frames):
        frame["state_hash"] = f"hash-{i}"
        obs = frame["observation"]
        obs["game_build"] = dict(assembly_sha256="unit", pck_sha256="test")
        obs["run"].update(seed="scenario", rng_counters={"shuffle": i})
        gold_count = 99 if i < 4 else 112
        deck = ["X", "X"] + (["Y"] if i >= 5 and not skip else [])
        if "combat" in obs:
            obs["run"].update(gold=gold_count)
        if "room_rewards" in obs:
            obs["run"].update(deck=deck, gold=gold_count, relics=["BLOOD"], potions=[None])
        hp = 80 if i < 2 else 70
        if i == 8:
            hp = 0 if loss else 65
        if "combat" in obs:
            obs["combat"]["creatures"][0]["hp"] = hp
        floor = 0 if i == 0 else 1 if i < 7 else 2
        if "map" in obs:
            obs["run"]["act_floor"] = floor
        frame["scoring_features"] = dict(
            schema_version=3, character="IRONCLAD", act_index=0, ascension=0,
            act_floor=floor, map_col=[None, 1, 0][floor], map_row=[None, 0, 1][floor],
            current_hp=hp, max_hp=80, gold=gold_count, relics=["BLOOD"],
            potion_count=0, potion_capacity=1,
            deck=[dict(model_id=name, upgrades=0, enchantment=None) for name in deck])
        if not i:
            frame["transition"] = dict(kind="run_reset", replayed_actions=0)
        else:
            chosen = frames[i-1]["legal_actions"][(2 if skip else 1) if i == 5 else 0]
            frame["transition"] = dict(kind=chosen["kind"], action_id=chosen["action_id"],
                                       history_length=i)
    return frames


class TwoFightTests(unittest.TestCase):
    def test_identical_replays_still_require_the_immediately_preceding_menu(self):
        frames = trace()
        # The first fight offered "card", but the second now offers only "other".
        frames[7]["legal_actions"][0]["action_id"] = "other"
        with self.assertRaises(ValueError):
            verify_replay(frames, deepcopy(frames))
        frames[8]["transition"]["action_id"] = "other"
        self.assertTrue(verify_replay(frames, deepcopy(frames)).second_won)
        # Even with no next action, both copies of the final menu must agree.
        frames[8]["observation"]["decision"]["legal_actions"] = []
        with self.assertRaisesRegex(ValueError, "conflicting legal actions"):
            verify_replay(frames, deepcopy(frames))

    def test_card_take_may_remove_only_the_selected_option(self):
        frames = trace()
        options = frames[5]["observation"]["room_rewards"]["rewards"][1]["options"]
        del options[1]
        self.assertEqual(check_two_fights(frames).card_taken, "Y")
        options[0]["model_id"] = "Y"
        with self.assertRaises(ValueError):
            check_two_fights(frames)
        frames = trace(skip=True)
        frames[5]["observation"]["room_rewards"]["rewards"][1]["options"].pop()
        with self.assertRaises(ValueError):
            check_two_fights(frames)

    def test_require_rng_evidence_on_map_and_in_combat(self):
        frames = trace()
        frames[0]["observation"]["run"]["rng_counters"] = {}
        with self.assertRaises(ValueError):
            check_two_fights(frames)
        frames = trace()
        frames[1]["observation"]["run"]["rng_counters"] = {}
        with self.assertRaises(ValueError):
            check_two_fights(frames)

    def test_first_monster_may_be_on_row_one_after_the_opener(self):
        frames = trace()
        del frames[0]["observation"]["map"]["current"]  # Godot omits null properties.
        for frame in frames:
            obs = frame["observation"]
            if "map" in obs:
                # Fixture shares current, visited and child coordinate objects.
                for point in obs["map"]["points"]:
                    point["coord"]["row"] += 1
                if obs["run"]["act_floor"]:
                    obs["run"]["act_floor"] += 1
                for choice in frame["legal_actions"]:
                    p = choice["parameters"]
                    p["row"] += 1
                    choice["action_id"] = f"choose_map:{p['col']}:{p['row']}"
            features = frame["scoring_features"]
            if features["map_row"] is not None:
                features["map_row"] += 1
                features["act_floor"] += 1
        for i in (1, 7):
            frames[i]["transition"]["action_id"] = frames[i-1]["legal_actions"][0]["action_id"]
        self.assertEqual(check_two_fights(frames).enemy_points, 3)
        frames[7]["scoring_features"]["act_floor"] = 2
        with self.assertRaises(ValueError):
            check_two_fights(frames)

    def test_replay_checks_fields_outside_hash_and_ignores_elapsed_time(self):
        reference = trace()
        replay = trace()
        replay[3]["transition"]["elapsed_ms"] = 123
        self.assertEqual(verify_replay(reference, replay), check_two_fights(reference))
        for issue in ("hash", "inventory", "events", "branch", "rng"):
            replay = trace()
            if issue == "hash":
                replay[1]["state_hash"] = "other"
            elif issue == "inventory":
                for frame in replay[5:]:
                    frame["scoring_features"]["deck"][-1]["upgrades"] = 1
                with self.assertRaisesRegex(ValueError, "Wrong permanent deck change"):
                    check_two_fights(replay)
                for frame in replay[3:6]:
                    frame["observation"]["room_rewards"]["rewards"][1]["options"][1]["upgrades"] = 1
            elif issue == "events":
                replay[-1]["enemy_outcomes"][0]["outcome"] = "escaped"
            elif issue == "branch":
                replay = trace(skip=True)
            else:
                replay[-1]["observation"]["run"]["rng_counters"]["shuffle"] += 1
            check_two_fights(replay)
            with self.subTest(issue=issue), self.assertRaises(ValueError):
                verify_replay(reference, replay)

    def test_take_skip_and_loss_keep_only_confirmed_points(self):
        for skip in (False, True):
            for loss in (False, True):
                frames = trace(skip=skip, loss=loss)
                before = deepcopy(frames)
                result = check_two_fights(frames)
                self.assertEqual(result.card_taken, None if skip else "Y")
                self.assertEqual(result.enemy_points, 2 if loss else 3)
                self.assertIs(result.second_won, not loss)
                self.assertEqual(frames, before)

    def test_escape_never_counts_and_unconfirmed_disappearance_is_invalid(self):
        frames = trace()
        frames[-1]["enemy_outcomes"][1]["outcome"] = "escaped"
        self.assertEqual(check_two_fights(frames).enemy_points, 2)
        for changes in (dict(combat_id=0), dict(combat_id=True), dict(model_id="B"),
                        dict(combat_id=1), dict(outcome="alive"), dict(outcome="unknown")):
            frames = trace()
            frames[-1]["enemy_outcomes"][1].update(changes)
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                check_two_fights(frames)
        frames = trace(loss=True)
        frames[-1]["enemy_outcomes"][1]["outcome"] = "defeated"
        with self.assertRaises(ValueError):
            check_two_fights(frames)

    def test_reject_disconnected_wrong_or_unfinished_runs(self):
        for issue in ("extra", "truncated", "no_feed", "gap", "reset", "build", "seed", "rewind",
                      "wrong_node", "map_changed", "visited", "stale", "missing", "wrong_card",
                      "lost_card", "upgrade", "gold", "potions", "relics", "hp", "floor"):
            frames = trace()
            second = frames[7]["scoring_features"]
            if issue == "extra":
                frames.append(frames[-1])
            elif issue == "truncated":
                frames.pop()
            elif issue == "no_feed":
                del frames[2]["enemy_outcomes"]
            elif issue == "gap":
                frames[4]["transition"]["history_length"] += 1
            elif issue == "reset":
                frames[7]["transition"] = frames[0]["transition"]
            elif issue == "build":
                frames[4]["observation"]["game_build"]["pck_sha256"] = "other"
            elif issue == "seed":
                frames[7]["observation"]["run"]["seed"] = "other"
            elif issue == "rewind":
                frames[7]["observation"]["run"]["rng_counters"]["shuffle"] = 0
            elif issue == "wrong_node":
                frames[7]["transition"]["action_id"] = "choose_map:2:1"
            elif issue == "map_changed":
                frames[0]["observation"]["map"]["points"][2]["point_type"] = "Shop"
            elif issue == "visited":
                frames[6]["observation"]["map"]["visited"].clear()
            elif issue == "stale":
                frames[4]["observation"]["room_rewards"]["rewards"][0]["resolved"] = False
            elif issue == "missing":
                frames[2]["enemy_outcomes"].clear()
            elif issue == "wrong_card":
                frames[5]["transition"]["action_id"] = "choose_room_reward:1:card:0:X"
            elif issue == "lost_card":
                second["deck"].pop()
            elif issue == "upgrade":
                second["deck"][0]["upgrades"] += 1
            elif issue == "gold":
                frames[6]["scoring_features"]["gold"] = 0
            elif issue == "potions":
                frames[7]["observation"]["inventory"]["potions"] = [dict(slot=0, model_id="P")]
            elif issue == "relics":
                second["relics"].clear()
            elif issue == "hp":
                second["current_hp"] = frames[7]["observation"]["combat"]["creatures"][0]["hp"] = 80
            else:
                second["act_floor"] = 1
            with self.subTest(issue=issue), self.assertRaises(ValueError):
                check_two_fights(frames)

    def test_reject_hidden_inventory_changes_and_misplaced_feed(self):
        for index in (0, 2, 8):
            frames = trace()
            frames[index]["scoring_features"]["deck"].pop()
            with self.subTest(index=index), self.assertRaises(ValueError):
                check_two_fights(frames)
        frames = trace()
        frames[4]["enemy_outcomes"] = frames[2]["enemy_outcomes"]
        with self.assertRaises(ValueError):
            check_two_fights(frames)
