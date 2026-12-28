"""Synthetic transitions for frozen evaluation. No game or saved run needed."""

from contextlib import nullcontext
from copy import deepcopy
from hashlib import sha256
import unittest
from unittest.mock import patch

from src import campaign as evaluator
from src import act_training as training
from src.training.act_policy import MENU, AttentionPolicy, Decision, encode_act, policy
from tests.check_act_pilot import BUILD, play
from tests.test_act_map import frame_for, point
from tests.test_act_policy import boss_trace, visible, with_neow
from tests.test_linked_policy import combat_frame
from tests.test_room_choices import action, menu, rewards


def campaign(loss=None, *, event_fight=False, lantern_act=None):
    frames = []
    for index in range(3):
        segment = with_neow(boss_trace(loss=index == loss))
        nested = (event_fight and not index) or index == lantern_act
        if nested:
            points = [point(3, 1, "Unknown", 3), point(3, 2, "Boss")]
            model, page = (("THE_LANTERN_KEY", "KEEP_THE_KEY") if index == lantern_act
                           else ("DENSE_VEGETATION", "REST"))
            option = dict(option_index=0, text_key=f"{model}.pages.{page}.options.FIGHT",
                          is_proceed=False)
            event = visible(menu("event_choice", [
                action("choose_event:0:" + option["text_key"], "choose_event", **option)],
                event=dict(model_id=model, finished=False,
                           options=[dict(option, locked=False, chosen=False)])))
            segment[2:3] = [visible(frame_for(points=points)), event]
            if loss != index:
                rewards = visible(menu("room_reward_choice", [action("leave_room_rewards", "leave_room_rewards")],
                                       room_rewards=dict(rewards=[], current_hp=70)))
                segment.extend([rewards, visible(frame_for(3, points=points)), *boss_trace()[1:]])
        if index:
            for opener in segment[:2]:
                opener["observation"]["event"]["model_id"] = f"ANCIENT_{index}"
                opener["observation"]["visible"]["floor"] = 1
                opener["observation"]["run"]["act_floor"] = 1
            segment[2]["observation"]["run"]["act_floor"] = 1
        if index != loss and index < 2:
            segment.append(visible(menu("room_reward_choice", [action("leave_room_rewards", "leave_room_rewards")],
                                        room_rewards=dict(rewards=[], current_hp=70))))
            segment.append(menu("act_transition", [action("advance_act", "advance_act")]))
        for step, frame in enumerate(segment):
            obs = frame["observation"]
            obs["game_build"] = BUILD
            obs["run"] = dict(obs["run"], seed="test", act_index=index, rng_counters={"x": len(frames)})
            hp = 0 if frame["terminated"] else 70
            if "visible" in obs:
                obs["visible"]["current_hp"] = hp
            frame["scoring_features"] = dict(character="IRONCLAD", act_index=index, act_floor=2,
                map_col=3, map_row=1, schema_version=3, ascension=0, current_hp=hp, max_hp=80,
                deck=[dict(model_id="BASH", upgrades=1)], relics=["BURNING_BLOOD"])
            if nested and step >= 8:
                frame["scoring_features"].update(map_row=2, act_floor=3)
            frame["state_hash"] = str(len(frames))
            if frames:
                prior = frames[-1]["legal_actions"][0]
                frame["transition"] = dict(action_id=prior["action_id"], kind=prior["kind"],
                                            history_length=len(frames))
            frames.append(frame)
        if index == loss:
            break
    return frames


def opening_fight():
    """One initial enemy died before the map action returned the first prompt."""
    frames = campaign(loss=0)
    battle, end = frames[-2:]
    combat = battle["observation"]["combat"]
    combat["turn"] = 1
    hidden = dict(combat_id=1, model_id="LIVING_SHIELD")
    battle["transition"]["opening_enemies"] = [hidden] + [
        dict(combat_id=c["combat_id"], model_id=c["model_id"]) for c in combat["creatures"][1:]]
    end["enemy_outcomes"].append(dict(hidden, outcome="defeated"))
    return frames


class CampaignTests(unittest.TestCase):
    def test_full_potion_belt_disables_only_room_pickup_and_preserves_slot_identity(self):
        frame = visible(rewards())
        obs = frame["observation"]
        obs["room_rewards"]["rewards"][0].update(kind="potion", options=[dict(model_id="WEAK_POTION")])
        take, skip, *_ = frame["legal_actions"]
        take["parameters"].update(reward_kind="potion", model_id="WEAK_POTION")
        skip["parameters"].update(reward_kind="PotionReward")
        obs["visible"]["potions"] = ["A", "B", None]
        open_slots = encode_act(frame, campaign=True).slots
        self.assertEqual(open_slots[MENU:MENU + 2], (take["action_id"], skip["action_id"]))
        obs["visible"]["potions"][2] = "C"
        before = deepcopy(frame)
        full_slots = open_slots[:MENU] + (None,) + open_slots[MENU + 1:]
        self.assertEqual(encode_act(frame, campaign=True).slots, full_slots)
        self.assertEqual(frame, before)
        model = AttentionPolicy(12)
        obs["visible"]["potions"].extend(["D", "E", None])
        self.assertEqual(encode_act(frame, campaign=True, model=model).slots, open_slots)
        obs["visible"]["potions"][-1] = "F"
        self.assertEqual(encode_act(frame, campaign=True, model=model).slots, full_slots)
        frame["legal_actions"].remove(take)
        with self.assertRaises(ValueError):
            encode_act(frame, campaign=True, model=model)

    def test_first_turn_passive_victory_requires_opening_roster_and_confirmed_defeats(self):
        frames = campaign(event_fight=True)
        event, _, end = frames[3:6]
        del frames[3:5]
        for step, frame in enumerate(frames[4:], 4):
            frame["transition"]["history_length"] = step
        opening = [dict(combat_id=row["combat_id"], model_id=row["model_id"])
                   for row in end["enemy_outcomes"]]
        end["transition"] = dict(event["transition"], opening_enemies=opening)
        combat = end["observation"]["combat"]
        combat.update(phase="None", turn=1, creatures=combat["creatures"][:1])
        result = self.attempt(frames)
        self.assertEqual((result["acts"][0]["kills"], result["acts"][0]["fights"]), (4, 2))
        self.assertEqual(self.calls[4:6], ["generate_room_rewards", "leave_room_rewards"])
        for issue in ("missing", "duplicate", "altered", "escape", "turn", "extra", "active"):
            bad = deepcopy(frames)
            evidence = bad[3]["transition"]["opening_enemies"]
            if issue == "missing":
                del bad[3]["transition"]["opening_enemies"]
            elif issue == "duplicate":
                evidence.append(evidence[0])
            elif issue == "altered":
                evidence[0]["model_id"] = "ANOTHER"
            elif issue == "escape":
                bad[3]["enemy_outcomes"][0]["outcome"] = "escaped"
            elif issue == "turn":
                bad[3]["observation"]["combat"]["turn"] = 2
            elif issue == "active":
                bad[3]["observation"]["combat"]["phase"] = "Play"
            else:
                bad[4]["transition"]["opening_enemies"] = evidence
            with self.subTest(issue=issue), self.assertRaises(ValueError):
                self.attempt(bad)

    def test_passive_kill_before_first_decision_preserves_verified_room_clear(self):
        frames = campaign(event_fight=True)
        event = frames.pop(3)
        battle = frames[3]
        combat = battle["observation"]["combat"]
        combat["turn"] = 1
        opening = [dict(combat_id=c["combat_id"], model_id=c["model_id"]) for c in combat["creatures"][1:]]
        battle["transition"] = dict(event["transition"], opening_enemies=opening)
        combat["creatures"].pop()
        for step, frame in enumerate(frames[4:], 4):
            frame["transition"]["history_length"] = step
        result = self.attempt(frames)
        self.assertEqual((result["acts"][0]["kills"], result["acts"][0]["fights"]), (4, 2))
        self.assertEqual(self.calls[4:6], ["end", "generate_room_rewards"])

    def test_partial_opening_defeat_and_summon_need_independent_confirmation(self):
        frames = opening_fight()
        battle, end = frames[-2:]
        egg = dict(combat_id=7, model_id="TOUGH_EGG")
        battle["transition"]["enemy_summons"] = [egg]
        end["enemy_outcomes"].append(dict(egg, outcome="defeated"))
        result = self.attempt(frames)
        self.assertEqual((result["outcome"], result["acts"][0]["kills"]), ("death", 2))
        self.assertEqual(self.calls[-1], "end")
        for issue in ("missing", "partial", "identity", "duplicate", "summon", "outcome",
                      "turn", "phase", "terminal", "injected", "late"):
            bad = deepcopy(frames)
            entry, last = bad[-2:]
            initial = entry["transition"]["opening_enemies"]
            combat = entry["observation"]["combat"]
            if issue == "missing":
                del entry["transition"]["opening_enemies"]
            elif issue == "partial":
                initial.pop()
            elif issue == "identity":
                initial[0]["model_id"] = "OTHER"
            elif issue == "duplicate":
                initial.append(initial[0])
            elif issue == "summon":
                initial.append(egg)
            elif issue == "outcome":
                last["enemy_outcomes"].pop()
            elif issue == "turn":
                combat["turn"] = 2
            elif issue == "phase":
                combat["phase"] = "None"
            elif issue == "terminal":
                entry["terminated"] = entry["observation"]["terminal"] = True
            elif issue == "injected":
                creatures = last["observation"]["combat"]["creatures"]
                creatures.append(dict(creatures[-1], combat_id=9))
                last["enemy_outcomes"].append(dict(combat_id=9, model_id="NIBBIT", outcome="alive"))
            else:
                last["transition"]["opening_enemies"] = initial
            with self.subTest(issue=issue), self.assertRaises(ValueError):
                self.attempt(bad)

    def test_opening_card_prompt_needs_a_live_enemy_and_preserves_initial_roster(self):
        frames = opening_fight()
        battle, end = frames[-2:]
        prompt = deepcopy(battle)
        frames.insert(-2, prompt)
        action_id = "choose_cards:q:0"
        prompt["legal_actions"][:] = [action(action_id, "choose_cards", choice_id="q", option_ids=["0"])]
        obs = prompt["observation"]
        obs["decision"]["kind"] = "card_choice"
        obs["outstanding_choice"] = dict(choice_id="q", kind="choose_cards", min_select=1, max_select=1,
                                         options=[dict(option_id="0", model_id="STRIKE")])
        battle["transition"] = dict(kind="choose_cards", action_id=action_id, history_length=4)
        end["transition"]["history_length"] = 5
        result = self.attempt(frames)
        self.assertEqual(result["acts"][0]["kills"], 1)
        self.assertEqual(self.calls[-2:], [action_id, "end"])
        obs["combat"]["phase"] = "Start"
        self.assertEqual(self.attempt(frames)["acts"][0]["kills"], 1)
        # The terminal boss recheck must use the same policy capacity as the original decision.
        wide = deepcopy(frames)
        belt = wide[-3]["observation"]["visible"]["potions"]
        belt[:] = [None] * 6
        actor = AttentionPolicy(41)
        self.assertEqual(self.attempt(wide, actor)["acts"][0]["kills"], 1)
        with self.assertRaisesRegex(ValueError, "Invalid visible inventory"):
            self.attempt(wide)
        belt.extend([None] * 5)
        with self.assertRaisesRegex(ValueError, "Invalid visible inventory"):
            self.attempt(wide, actor)
        invalid = opening_fight()
        invalid[-2]["observation"]["combat"]["phase"] = "Start"
        with self.assertRaisesRegex(ValueError, "opening"):
            self.attempt(invalid)
        for enemy in obs["combat"]["creatures"][1:]:
            enemy.update(alive=False, hp=0)
        with self.assertRaisesRegex(ValueError, "opening"):
            self.attempt(frames)

    def test_battleworn_dummy_resumes_event_after_defeat_or_timeout(self):
        def fight(setting, *, expired=False, act=2):
            frames = campaign(lantern_act=act)
            i = next(i for i, f in enumerate(frames)
                     if f["observation"].get("event", {}).get("model_id") == "THE_LANTERN_KEY")
            event, battle, end, resume, path = frames[i:i + 5]
            prompt = event["observation"]["event"]
            prompt["model_id"] = "BATTLEWORN_DUMMY"
            key = f"BATTLEWORN_DUMMY.pages.INITIAL.options.SETTING_{setting}"
            choice = event["legal_actions"][0]
            choice["parameters"]["text_key"] = prompt["options"][0]["text_key"] = key
            choice["action_id"] = battle["transition"]["action_id"] = "choose_event:0:" + key
            foes = battle["observation"]["combat"]["creatures"]
            foes.pop()
            model = f"BATTLE_FRIEND_V{setting}"
            foes[1].update(model_id=model, next_move=dict(id="NOTHING_MOVE", intents=[]),
                           powers=[dict(model_id="BATTLEWORN_DUMMY_TIME_LIMIT_POWER", amount=3)])
            end["enemy_outcomes"] = [dict(combat_id=foes[1]["combat_id"], model_id=model,
                                          outcome="escaped" if expired else "defeated")]
            resume["legal_actions"][:] = [action("leave_event", "leave_event")]
            obs = resume["observation"]
            del obs["room_rewards"]
            obs["event"] = dict(model_id="BATTLEWORN_DUMMY", finished=True, options=[])
            obs["decision"]["kind"] = "event_complete"
            path["transition"].update(kind="leave_event", action_id="leave_event")
            return frames

        for setting in (1, 2, 3):
            for expired in (True, False):
                last = self.attempt(fight(setting, expired=expired))["acts"][2]
                self.assertEqual((last["fights"], last["kills"]), (2, 2 if expired else 3))
                self.assertEqual(self.calls[-4:], ["generate_room_rewards", "leave_event", "choose_map:3:2", "end"])
        for invalid in (fight(4), fight(1, act=1)):
            with self.assertRaisesRegex(ValueError, "Unexpected combat entry"):
                self.attempt(invalid)
        for change in (dict(powers=[]), dict(next_move=dict(id="OTHER", intents=[]))):
            frames = fight(1)
            battle = next(f for f in frames if "combat" in f["observation"]
                          and f["scoring_features"]["act_index"] == 2)
            battle["observation"]["combat"]["creatures"][1].update(change)
            with self.assertRaisesRegex(ValueError, "Missing intents"):
                self.attempt(frames)

    def test_test_subject_downed_phase_is_not_a_kill_or_act_clear(self):
        frames = campaign(loss=2)
        entry, end = frames[-2:]
        for frame in frames[-3:]:
            obs = frame["observation"]
            obs["visible"]["boss"] = "TEST_SUBJECT_BOSS"
            if "map" in obs:
                obs["map"]["boss"] = "TEST_SUBJECT_BOSS"
            else:
                creatures = obs["combat"]["creatures"]
                creatures.pop()
                creatures[1].update(model_id="TEST_SUBJECT", powers=[dict(model_id="ADAPTABLE_POWER", amount=1)])
        end["enemy_outcomes"] = [dict(combat_id=8, model_id="TEST_SUBJECT", outcome="alive")]
        down = deepcopy(entry)
        down["transition"] = end["transition"].copy()
        down["observation"]["combat"]["creatures"][1].update(hp=0, alive=False)
        down["observation"]["combat"]["reviving"] = True
        end["transition"]["history_length"] += 1
        frames.insert(-1, down)
        result = self.attempt(frames)
        self.assertEqual((result["outcome"], result["acts"][-1]["kills"]), ("death", 0))
        self.assertEqual(self.calls[-2:], ["end", "end"])
        down["enemy_outcomes"] = [dict(combat_id=8, model_id="TEST_SUBJECT", outcome="defeated")]
        with self.assertRaisesRegex(ValueError, "Premature outcome"):
            self.attempt(frames)

    def attempt(self, frames, actor=None):
        steps = iter(frames)
        self.calls = []

        def call(method, params=None):
            if method == "hello":
                return dict(supported_subset="Ironclad A0 frozen campaign v1", game_build=BUILD,
                            server="sts2-native-sim-godot", protocol_version=1,
                            observation_schema_version=2, certifying=False,
                            methods=["hello", "run_reset", "run_step", "close"])
            self.calls.append(params.get("action_id"))
            reply = next(steps)
            if isinstance(reply, Exception):
                raise reply
            return reply

        with patch("tests.check_act_pilot.verify_decision"):
            return play(call, actor if actor is not None else policy(0), "test", 42, network=0, campaign=True)

    def test_dense_vegetation_routes_rewards_and_counts_only_observed_kills(self):
        result = self.attempt(campaign(event_fight=True))
        first = result["acts"][0]
        self.assertEqual((first["fights"], first["kills"], first["elites"]), (2, 4, 0))
        self.assertEqual([p["point_type"] for p in first["route"]], ["Unknown", "Boss"])
        self.assertEqual(self.calls[4:9], ["choose_event:0:DENSE_VEGETATION.pages.REST.options.FIGHT",
                                           "end", "generate_room_rewards", "leave_room_rewards", "choose_map:3:2"])
        death = self.attempt(campaign(loss=0, event_fight=True))
        self.assertEqual(death["outcome"], "death")
        self.assertEqual(death["acts"][0]["kills"], 0)
        self.assertNotIn("generate_room_rewards", self.calls)

    def test_punch_off_credits_the_fight_on_the_same_node_and_requires_a_terminal_ledger(self):
        def punch(loss):
            frames = campaign(loss=loss, event_fight=True)
            event, fight = frames[3:5]
            key = "PUNCH_OFF.pages.I_CAN_TAKE_THEM.options.FIGHT"
            event["observation"]["event"]["model_id"] = "PUNCH_OFF"
            event["observation"]["event"]["options"][0]["text_key"] = key
            choice = event["legal_actions"][0]
            choice["parameters"]["text_key"] = key
            choice["action_id"] = fight["transition"]["action_id"] = "choose_event:0:" + key
            return frames

        first = self.attempt(punch(None))["acts"][0]
        self.assertEqual([node["point_type"] for node in first["route"]], ["Unknown", "Boss"])
        self.assertEqual((first["fights"], first["kills"], first["elites"]), (2, 4, 0))
        self.assertEqual(self.calls[5:8], ["end", "generate_room_rewards", "leave_room_rewards"])
        self.assertEqual(self.attempt(punch(0))["outcome"], "death")
        self.assertNotIn("generate_room_rewards", self.calls)
        broken = punch(0)
        broken[-1]["enemy_outcomes"].pop()
        with self.assertRaisesRegex(ValueError, "Incomplete enemy feed"):
            self.attempt(broken)

    def test_lantern_key_fight_keeps_the_act_two_node_and_credits_only_verified_kills(self):
        result = self.attempt(campaign(lantern_act=1))
        second = result["acts"][1]
        self.assertEqual((second["fights"], second["kills"], second["elites"]), (2, 4, 0))
        self.assertEqual([p["point_type"] for p in second["route"]], ["Unknown", "Boss"])
        self.assertEqual(self.calls[11:16], ["choose_event:0:THE_LANTERN_KEY.pages.KEEP_THE_KEY.options.FIGHT",
                                            "end", "generate_room_rewards", "leave_room_rewards", "choose_map:3:2"])
        self.assertEqual(result["outcome"], "victory")
        death = self.attempt(campaign(loss=1, lantern_act=1))
        self.assertEqual(death["outcome"], "death")
        self.assertEqual([a["kills"] for a in death["acts"]], [2, 0])
        self.assertEqual(self.calls.count("generate_room_rewards"), 1)
        frames = campaign(loss=1, lantern_act=1)
        frames[-1]["enemy_outcomes"].pop()
        with self.assertRaisesRegex(ValueError, "Incomplete enemy feed") as failure:
            self.attempt(frames)
        self.assertIn("Act 2", failure.exception.__notes__[0])
        self.assertIn("outcomes", failure.exception.__notes__[0])

    def test_lantern_key_fight_requires_act_two_exact_event_option_and_unknown_node(self):
        for act in (0, 2):
            with self.subTest(act=act), self.assertRaisesRegex(ValueError, "Unexpected combat entry"):
                self.attempt(campaign(loss=act, lantern_act=act))
        for mismatch in ("event", "option", "node"):
            frames = campaign(loss=1, lantern_act=1)
            node, event, fight = frames[9:12]
            if mismatch == "event":
                event["observation"]["event"]["model_id"] = "OTHER"
            elif mismatch == "option":
                key = "THE_LANTERN_KEY.pages.INITIAL.options.FIGHT"
                event["observation"]["event"]["options"][0]["text_key"] = key
                selected = event["legal_actions"][0]
                selected["parameters"]["text_key"] = key
                selected["action_id"] = fight["transition"]["action_id"] = "choose_event:0:" + key
            else:
                node["observation"]["map"]["points"][0]["point_type"] = "Monster"
                node["legal_actions"][0]["parameters"]["point_type"] = "Monster"
            with self.subTest(mismatch=mismatch), self.assertRaisesRegex(ValueError, "Unexpected combat entry"):
                self.attempt(frames)

    def test_empty_doll_room_menu_reports_event_without_inventing_a_choice(self):
        frames = campaign(loss=0, event_fight=True)
        event = frames[3]
        obs = event["observation"]
        obs["event"].update(model_id="DOLL_ROOM", options=[])
        obs["decision"]["legal_actions"] = event["legal_actions"] = []
        with self.assertRaisesRegex(ValueError, "Expected a live decision") as failure:
            self.attempt(frames)
        self.assertIn("Event: DOLL_ROOM", failure.exception.__notes__)
        self.assertEqual(len(self.calls), 4)

    def test_native_play_failure_reports_the_selected_card_before_the_step(self):
        frames = campaign(loss=0)
        battle = frames[3]
        source = combat_frame()
        battle["legal_actions"][:] = source["legal_actions"]
        battle["observation"]["combat"] = source["observation"]["combat"]
        failure = RuntimeError("headless failure")
        frames[4] = failure
        sample = Decision.sample

        def choose(decision, model, rng):
            return "block" if "block" in decision.slots else sample(decision, model, rng)

        with patch.object(Decision, "sample", choose), self.assertRaises(RuntimeError) as raised:
            self.attempt(frames)
        self.assertIs(raised.exception, failure)
        self.assertEqual(self.calls[-1], "block")
        self.assertIn("Selected card: DEFEND_IRONCLAD", failure.__notes__)

    def test_event_combat_requires_verified_entry_and_outcomes(self):
        frames = campaign(loss=0, event_fight=True)
        frames[3]["observation"]["event"]["model_id"] = "OTHER"
        with self.assertRaisesRegex(ValueError, "Unexpected combat entry"):
            self.attempt(frames)
        frames = campaign(loss=0, event_fight=True)
        frames[-1]["enemy_outcomes"].pop()
        with self.assertRaisesRegex(ValueError, "Incomplete enemy feed"):
            self.attempt(frames)

    def test_short_lived_summon_requires_both_spawn_and_final_outcome(self):
        def fight():
            frames = campaign(loss=1, lantern_act=1)
            egg = dict(combat_id=7, model_id="TOUGH_EGG")
            frames[-1]["transition"]["enemy_summons"] = [egg]
            frames[-1]["enemy_outcomes"].append(dict(egg, outcome="defeated"))
            return frames

        result = self.attempt(fight())
        self.assertEqual([a["kills"] for a in result["acts"]], [2, 1])
        frames = fight()
        frames[-1]["enemy_outcomes"][-1]["outcome"] = "escaped"
        self.assertEqual(self.attempt(frames)["acts"][-1]["kills"], 0)
        frames = fight()
        creatures = frames[-1]["observation"]["combat"]["creatures"]
        creatures.append(dict(creatures[-1], combat_id=7, model_id="TOUGH_EGG"))
        frames[-1]["enemy_outcomes"][-1]["outcome"] = "alive"
        self.assertEqual(self.attempt(frames)["acts"][-1]["kills"], 0)
        for error in ("missing", "duplicate", "changed", "alive", "no outcome", "outside combat", "reused",
                      "player"):
            frames = fight()
            end = frames[-1]
            summons = end["transition"]["enemy_summons"]
            if error == "missing":
                del end["transition"]["enemy_summons"]
            elif error == "duplicate":
                summons.append(summons[0])
            elif error == "changed":
                summons[0]["model_id"] = "OTHER"
            elif error == "alive":
                end["enemy_outcomes"][-1]["outcome"] = "alive"
            elif error == "no outcome":
                end["enemy_outcomes"].pop()
            elif error == "outside combat":
                frames[2]["transition"]["enemy_summons"] = summons
            elif error == "player":
                summons[0]["combat_id"] = end["observation"]["combat"]["creatures"][0]["combat_id"]
            else:
                summons[0]["combat_id"] = end["enemy_outcomes"][0]["combat_id"]
            with self.subTest(error=error), self.assertRaises(ValueError):
                self.attempt(frames)

    def test_three_bosses_and_kills_score_once_across_acts(self):
        result = self.attempt(campaign())
        seeds = training.seed_pair(7, 1)
        result.update(seed=seeds[0], draw=20001, steps=300)
        for a in result["acts"]:
            a.update(steps=100 * a["act"], route=[
                dict(row=i, col=3, point_type="Boss" if i == 16 else "Monster") for i in range(1, 17)])
        case = evaluator.training_case(result)
        evaluator.validate_training(case)
        # Generation 515: Vantom on 16, then Kaiser Crab on 15.
        second = case["acts"][1]
        short = [*second["route"][:14], dict(second["route"][-1], row=15)]
        def shortened(index, route):
            stages = case["acts"].copy()
            stages[index] = dict(stages[index], route=route)
            return evaluator.training_case(dict(case, acts=stages))
        evaluator.validate_training(shortened(1, short))
        # Update 271 reached Queen on row 14 after Vantom (16) and Kaiser Crab (15).
        third = [*short[:-2], dict(short[-1], row=14)]
        evaluator.validate_training(shortened(2, third))
        with self.assertRaises(ValueError):
            evaluator.validate_training(shortened(2, [*third[:-2], dict(third[-1], row=13)]))
        with self.assertRaises(ValueError):
            evaluator.validate_training(shortened(2, [*third, short[-1]]))
        with self.assertRaises(ValueError):
            evaluator.validate_training(shortened(0, short))
        with self.assertRaises(ValueError):
            evaluator.validate_training(shortened(1, [*short[:-2], dict(short[-1], row=14)]))
        with self.assertRaises(ValueError):
            evaluator.validate_training(shortened(1, [*short, second["route"][-1]]))
        for invalid in (dict(case, extra=0), dict(case, fitness=float(case["fitness"])),
                        dict(case, acts=[dict(case["acts"][0], act=True), *case["acts"][1:]])):
            with self.assertRaises(ValueError):
                evaluator.validate_training(invalid)
        self.assertEqual((case["clears"], case["points"], case["fitness"]), (3, 6, 3 * 3960))
        cells = [dict(case, seed=s, network=i) for s in seeds for i in range(training.SIZE)]
        scores, winner = training.evaluate(7, 1, cells, seeds=seeds)
        self.assertEqual(scores[0], (6, 23760))
        self.assertEqual((winner["furthest"], winner["victories"], winner["reached"]), (48, 50, [50, 50]))
        for key in ("points", "clears", "fitness"):
            with self.assertRaises(ValueError):
                evaluator.validate_training(dict(case, **{key: case[key] + 1}))
        with self.assertRaises(ValueError):
            evaluator.validate_training(dict(case, acts=case["acts"][:2]))
        cells[0]["draw"] += training.LIMIT
        with self.assertRaises(ValueError):
            training.evaluate(7, 1, cells, seeds=seeds)

    def test_same_policy_chooses_at_each_opening_and_stops_at_final_clear(self):
        result = self.attempt(campaign())
        self.assertEqual(result["outcome"], "victory")
        self.assertEqual([a["ancient"] for a in result["acts"]], ["NEOW", "ANCIENT_1", "ANCIENT_2"])
        self.assertEqual([a["kills"] for a in result["acts"]], [2, 2, 2])
        self.assertEqual(self.calls.count("advance_act"), 2)
        self.assertEqual(self.calls.count("generate_room_rewards"), 2)
        self.assertEqual(self.calls[-1], "end")

    def test_extended_route_metrics_and_terminal_boss_validation(self):
        from src.training.campaign_metrics import Metrics

        result = self.attempt(campaign())
        result.update(seed=training.seed_pair(7, 1)[0], draw=20001, steps=300)
        heights = (16, 17, 17)
        for stage, height in zip(result["acts"], heights, strict=True):
            stage.update(steps=100 * stage["act"], route=[
                dict(row=i, col=3, point_type="Boss" if i == height else "Unknown")
                for i in range(1, height + 1)])
        result["metrics"] = dict(Metrics().summary(), floors=[[0] * n for n in heights], held=[[], [], []])
        evaluator.validate_training(evaluator.training_case(result))
        # Failure on the 16th ordinary room of an extended route is distinct from boss death.
        result.update(outcome="death", hp=0)
        last = result["acts"][-1]
        last.update(cleared=False, hp=0)
        evaluator.validate_training(evaluator.training_case(result))
        last["route"][-1]["point_type"] = "Monster"
        with self.assertRaisesRegex(ValueError, "Invalid route step"):
            evaluator.validate_training(evaluator.training_case(result))
        last["route"].pop()
        result["metrics"]["floors"][-1].pop()
        evaluator.validate_training(evaluator.training_case(result))

    def test_recorded_draw_requires_saved_trace_but_fresh_draw_can_diverge(self):
        result = self.attempt(campaign())
        model = policy(0)
        fingerprint = sha256(evaluator.act_worker.pack_policy(model)).hexdigest()
        case = dict(seed="test", draw=42, trace_sha256=result["acts"][0]["trace_sha256"])
        info = dict(generation=1, network=0, cases=[case])

        def send(request):
            return dict(result, draw=request[1]), fingerprint

        with (patch.object(evaluator, "verify_sources"),
              patch.object(evaluator.benchmark_worker, "_host_digest", return_value="digest"),
              patch.object(evaluator.benchmark_worker, "_lane", return_value=nullcontext(send))):
            args = ((None, None, "digest"), model, info, "test")
            self.assertEqual(evaluator.evaluate(*args, 42)["outcome"], "victory")
            case["trace_sha256"] = "0" * 64
            with self.assertRaisesRegex(ValueError, "Saved Act 1 trace did not match"):
                evaluator.evaluate(*args, 42)
            self.assertEqual(evaluator.evaluate(*args, 43)["draw"], 43)

    def test_death_in_each_act_is_terminal(self):
        for loss in range(3):
            result = self.attempt(campaign(loss))
            self.assertEqual(result["outcome"], "death")
            self.assertEqual([a["cleared"] for a in result["acts"]], [True] * loss + [False])
            self.assertEqual(self.calls.count("advance_act"), loss)

    def test_reject_skipped_act_missing_opening_and_ambiguous_advance(self):
        frames = campaign()
        frames[7]["scoring_features"]["act_index"] = 2
        with self.assertRaises(ValueError):
            self.attempt(frames)
        frames = campaign()
        frames[7]["observation"]["visible"]["floor"] = 0
        with self.assertRaises(ValueError):
            self.attempt(frames)
        frames = campaign()
        frames[6]["legal_actions"].append(action("skip", "skip"))
        with self.assertRaisesRegex(ValueError, "Invalid act transition"):
            self.attempt(frames)
        with self.assertRaises(ValueError):
            encode_act(frames[9])
