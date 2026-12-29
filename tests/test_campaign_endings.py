"""Ledger checks for native campaign results at the edge of a turn."""

from copy import deepcopy
from unittest import TestCase

from tests import test_campaign
from tests.test_room_choices import action


def _third_act_room():
    frames = test_campaign.campaign(lantern_act=2)
    position = next(i for i, f in enumerate(frames)
                    if f["observation"].get("event", {}).get("model_id") == "THE_LANTERN_KEY")
    return frames, position


def _renumber(frames):
    for index, frame in enumerate(frames[1:], 1):
        frame["transition"]["history_length"] = index
    return frames


class EndingTests(TestCase):
    attempt = test_campaign.CampaignTests.attempt

    def test_map_entry_death_needs_a_live_player_before_and_a_complete_terminal_roster(self):
        frames = test_campaign.campaign(loss=0, event_fight=True)
        event, _, end = frames[3:]
        del frames[3:5]
        frames[2]["observation"]["visible"]["current_hp"] = 1
        initial = [dict(combat_id=c["combat_id"], model_id=c["model_id"]) for c in end["enemy_outcomes"]]
        end["transition"] = dict(event["transition"], opening_enemies=initial)
        end["observation"]["combat"].update(turn=1, phase="Play")
        result = self.attempt(frames)
        act = result["acts"][0]
        self.assertEqual((result["outcome"], act["fights"], act["kills"], act["damage_bonus"]),
                         ("death", 1, 0, 0))
        self.assertEqual(self.calls[-1], "choose_map:3:1")
        for issue in ("missing", "partial", "alive", "phase", "turn", "prompt", "credit", "hp", "already_dead"):
            bad = deepcopy(frames)
            last = bad[-1]
            obs = last["observation"]
            if issue == "missing":
                del last["transition"]["opening_enemies"]
            elif issue == "partial":
                last["transition"]["opening_enemies"].pop()
            elif issue == "alive":
                obs["combat"]["creatures"][0].update(hp=1, alive=True)
            elif issue == "phase":
                obs["combat"]["phase"] = "Start"
            elif issue == "turn":
                obs["combat"]["turn"] = 2
            elif issue == "prompt":
                obs["outstanding_rewards"] = {"pending": True}
            elif issue == "credit":
                last["enemy_outcomes"][0]["outcome"] = "defeated"
            elif issue == "hp":
                obs["visible"]["current_hp"] = 1
            else:
                bad[2]["observation"]["visible"]["current_hp"] = 0
            with self.subTest(issue=issue), self.assertRaises(ValueError):
                self.attempt(bad)
            self.assertNotIn("generate_room_rewards", self.calls)

    def test_native_fabricator_clear_preserves_living_minion_without_kill_credit(self):
        frames, i = _third_act_room()
        event = frames.pop(i)
        battle, end = frames[i:i + 2]
        combat = battle["observation"]["combat"]
        combat["turn"] = 1
        combat["creatures"].pop()
        boss = combat["creatures"][1]
        boss.update(model_id="FABRICATOR", hp=1)
        source = dict(combat_id=boss["combat_id"], model_id=boss["model_id"])
        battle["transition"] = dict(event["transition"], opening_enemies=[source])
        bot = dict(combat_id=9, model_id="STABBOT")
        final = end["observation"]["combat"]
        final.pop("playable_targets")
        final.update(phase="None", settled_minion=9)
        final["creatures"].append(dict(boss, **bot, powers=[dict(model_id="MINION_POWER", amount=1)]))
        end["transition"]["enemy_summons"] = [bot]
        end["enemy_outcomes"] = [dict(source, outcome="defeated"), dict(bot, outcome="alive")]
        result = self.attempt(_renumber(frames))
        self.assertEqual(result["acts"][2]["kills"], 3)  # Fabricator and the two later boss enemies.
        self.assertEqual(self.calls[-5:], ["end", "generate_room_rewards", "leave_room_rewards", "choose_map:3:2", "end"])
        for issue in ("marker", "id", "summons", "power", "phase", "fabricator", "credit", "actions"):
            bad = deepcopy(frames)
            last = bad[i + 1]
            state = last["observation"]["combat"]
            if issue == "marker":
                del state["settled_minion"]
            elif issue == "id":
                state["settled_minion"] = 10
            elif issue == "summons":
                del last["transition"]["enemy_summons"]
            elif issue == "power":
                state["creatures"][1]["powers"] = []
            elif issue == "phase":
                state["phase"] = "Play"
            elif issue == "fabricator":
                last["enemy_outcomes"][0]["outcome"] = "escaped"
            elif issue == "credit":
                last["enemy_outcomes"][1]["outcome"] = "defeated"
            else:
                last["legal_actions"].append(action("end", "end_turn"))
            with self.subTest(issue=issue), self.assertRaises(ValueError):
                self.attempt(bad)
            self.assertNotIn("generate_room_rewards", self.calls[-1:])

    def test_opening_battleworn_dummy_requires_selected_setting_and_native_defeat(self):
        frames, i = _third_act_room()
        event, battle, end, resume, path = frames[i:i + 5]
        prompt = event["observation"]["event"]
        prompt["model_id"] = "BATTLEWORN_DUMMY"
        key = "BATTLEWORN_DUMMY.pages.INITIAL.options.SETTING_1"
        choice = event["legal_actions"][0]
        choice["parameters"]["text_key"] = prompt["options"][0]["text_key"] = key
        choice["action_id"] = "choose_event:0:" + key
        enemy = dict(combat_id=8, model_id="BATTLE_FRIEND_V1")
        end["transition"] = dict(battle["transition"], opening_enemies=[enemy], action_id=choice["action_id"])
        end["observation"]["combat"].update(phase="None", turn=1)
        end["enemy_outcomes"] = [dict(enemy, outcome="defeated")]
        frames.pop(i + 1)
        resume["legal_actions"][:] = [action("leave_event", "leave_event")]
        obs = resume["observation"]
        del obs["room_rewards"]
        obs["event"] = dict(model_id="BATTLEWORN_DUMMY", finished=True, options=[])
        obs["decision"]["kind"] = "event_complete"
        path["transition"].update(kind="leave_event", action_id="leave_event")
        self.assertEqual(self.attempt(_renumber(frames))["acts"][2]["kills"], 3)
        self.assertEqual(self.calls[-4:], ["generate_room_rewards", "leave_event", "choose_map:3:2", "end"])
        for issue in ("setting", "missing", "escape"):
            bad = deepcopy(frames)
            result = bad[i + 1]
            if issue == "setting":
                result["transition"]["opening_enemies"][0]["model_id"] = "BATTLE_FRIEND_V2"
                result["enemy_outcomes"][0]["model_id"] = "BATTLE_FRIEND_V2"
            elif issue == "missing":
                del result["transition"]["opening_enemies"]
            else:
                result["enemy_outcomes"][0]["outcome"] = "escaped"
            with self.subTest(issue=issue), self.assertRaises(ValueError):
                self.attempt(bad)

    def test_test_subject_can_start_reviving_before_first_decision(self):
        frames = test_campaign.campaign(loss=2)
        start, entry, end = frames[-3:]
        for frame in (start, entry, end):
            obs = frame["observation"]
            obs["visible"]["boss"] = "TEST_SUBJECT_BOSS"
            if frame is start:
                obs["map"]["boss"] = "TEST_SUBJECT_BOSS"
            else:
                creatures = obs["combat"]["creatures"]
                creatures.pop()
                creatures[1].update(model_id="TEST_SUBJECT", powers=[dict(model_id="ADAPTABLE_POWER", amount=1)])
        enemy = dict(combat_id=8, model_id="TEST_SUBJECT")
        entry["transition"]["opening_enemies"] = [enemy]
        combat = entry["observation"]["combat"]
        combat.update(turn=1, reviving=True)
        combat["creatures"][1].update(alive=False, hp=0)
        end["enemy_outcomes"] = [dict(enemy, outcome="alive")]
        self.assertEqual(self.attempt(frames)["acts"][2]["kills"], 0)
        self.assertEqual(self.calls[-1], "end")
        combat["creatures"][1]["powers"] = []
        with self.assertRaisesRegex(ValueError, "revival"):
            self.attempt(frames)
