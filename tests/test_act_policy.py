"""Act pilot policy and terminal boundaries. No native game or checkpoint required."""

from copy import deepcopy
import unittest
from unittest.mock import patch

import numpy as np

from src.training import act_policy as act, linked_policy as linked
from src.training.act_prompts import check_card_transition
from src.training.policy import NeuralPolicy
from tests.check_act_pilot import BUILD, play
from tests.test_act_map import frame_for, point
from tests.test_act_menus import rest, shop
from tests.test_linked_policy import combat_frame
from tests.test_room_choices import action, menu


def visible(frame):
    obs = frame["observation"]
    obs["visible"] = dict(boss="A", current_hp=70, max_hp=80, gold=99, floor=0,
                          deck=[dict(model_id="BASH", upgrades=1)], relics=["BURNING_BLOOD"],
                          potions=[None] * 3)
    if "map" in obs:
        obs["map"]["boss"] = "A"
    return frame


def card_prompt(n=10, lo=0, hi=3, selected=()):
    options = [dict(option_id=str(i), model_id="STRIKE") for i in range(n)]
    choice = dict(choice_id="q", kind="choose_cards", min_select=lo, max_select=hi,
                  options=options, selected_ids=list(selected))
    actions = [action(f"choose_cards:q:pick:{i}", "choose_cards", choice_id="q", option_ids=[str(i)])
               for i in range(n) if str(i) not in selected]
    if len(selected) >= lo:
        actions.append(action("choose_cards:q:done", "choose_cards", choice_id="q", option_ids=[]))
    return visible(menu("card_choice", actions, outstanding_choice=choice))


class PolicyTests(unittest.TestCase):
    def test_test_subject_revival_keeps_the_turn_but_has_no_enemy_target(self):
        from src.training import rollout
        frame = visible(combat_frame())
        obs = frame["observation"]
        obs["run"]["act_index"] = 2
        obs["visible"]["boss"] = "TEST_SUBJECT_BOSS"
        combat = obs["combat"]
        combat.update(reviving=True, playable_targets=[None, [], None])
        combat["creatures"].pop()
        enemy = combat["creatures"][1]
        enemy.update(model_id="TEST_SUBJECT", hp=0, alive=False,
                     powers=[dict(model_id="ADAPTABLE_POWER", amount=1)])
        frame["legal_actions"][:] = frame["legal_actions"][1::2]
        compact = dict(frame, observation=rollout._observation(obs, 2))
        for sample in (frame, compact):
            decision = act.encode_act(sample, act_index=2, campaign=True)
            self.assertEqual(set(filter(None, decision.slots)), {"block", "end"})
        for issue in ("missing", "type", "power", "target", "alive", "boss", "act"):
            bad = deepcopy(frame)
            view = bad["observation"]
            battle = view["combat"]
            if issue == "missing":
                del battle["reviving"]
            elif issue == "type":
                battle["reviving"] = 1
            elif issue == "power":
                battle["creatures"][1]["powers"].clear()
            elif issue == "target":
                battle["playable_targets"][0] = [8]
            elif issue == "alive":
                battle["creatures"][1].update(alive=True, hp=3)
            elif issue == "boss":
                view["visible"]["boss"] = "QUEEN_BOSS"
            else:
                view["run"]["act_index"] = 1
            with self.subTest(issue=issue), self.assertRaises(ValueError):
                act.encode_act(bad, act_index=view["run"]["act_index"], campaign=True)

    def test_campaign_sixth_enemy_preserves_existing_slots_and_features(self):
        frame = visible(combat_frame())
        obs = frame["observation"]
        combat = obs["combat"]
        creatures = combat["creatures"]
        obs["visible"]["potions"][0] = "P"
        for i in range(3, 6):
            creatures.append(dict(creatures[1], combat_id=10 + i))
        five = act.encode_act(frame)
        opted = act.encode_act(frame, campaign=True)
        np.testing.assert_array_equal(five.vector, opted.vector)
        self.assertEqual(five.slots, opted.slots)
        creatures.append(dict(creatures[1], combat_id=16))
        with self.assertRaises(ValueError):
            act.encode_act(frame)
        six = act.encode_act(frame, campaign=True)
        self.assertEqual(five.slots, six.slots)
        np.testing.assert_array_equal(five.vector[:-act.MAX_MENU * act._OPTION],
                                      six.vector[:-act.MAX_MENU * act._OPTION])
        self.assertFalse(np.array_equal(five.vector, six.vector))
        model = act.policy(0)
        # The extra enemy still affects inference without a legal sixth target.
        with patch.object(model, "probabilities", wraps=model.probabilities) as predict:
            six.sample(model, np.random.default_rng(0))
            self.assertIsNone(predict.call_args.kwargs["prefix"])
        combat["playable_targets"][0].append(16)
        with self.assertRaisesRegex(ValueError, "Incomplete combat menu"):
            act.encode_act(frame, campaign=True)
        frame["legal_actions"].extend([
            action("strike6", "play_card", instance_id="a", card_id=17, target_id=16),
            action("drink6", "use_potion", slot=0, model_id="P", target_id=16)])
        choice = act.encode_act(frame, campaign=True)
        self.assertEqual(choice.slots[act.MENU], "strike6")
        self.assertEqual(choice.slots[act.MENU + act.MAX_CARDS], "drink6")
        self.assertEqual(choice.slots[:act.MENU], five.slots[:act.MENU])
        creatures.append(dict(creatures[1], combat_id=17))
        with self.assertRaises(ValueError):
            act.encode_act(frame, campaign=True)

    def test_forced_action_preserves_random_stream(self):
        model = act.policy(22)
        forced = act.Decision(np.zeros(act.INPUTS), (None,) * (act.ACTIONS - 1) + ("only",))
        a, b = np.random.default_rng(7), np.random.default_rng(7)
        self.assertEqual(forced.sample(model, a), "only")
        b.choice(act.ACTIONS, p=model.probabilities(forced.vector, forced.mask))
        self.assertEqual(a.random(), b.random())

    def test_warm_start_preserves_combat_without_sharing_weights(self):
        parent = NeuralPolicy(linked.INPUTS, linked.ACTIONS, seed=53)
        model = act.policy(11, parent)
        frame = visible(combat_frame())
        old = linked.encode_linked(frame)
        new = act.encode_act(frame)
        np.testing.assert_array_equal(new.vector[:linked.INPUTS], old.vector)
        probs = model.probabilities(new.vector, new.mask)
        np.testing.assert_allclose(probs[:linked.ACTIONS], parent.probabilities(old.vector, old.mask))
        self.assertFalse(probs[linked.ACTIONS:].any())
        for x, y in zip(model._parameters(), parent._parameters()):
            self.assertFalse(np.shares_memory(x, y))

    def test_network_can_pick_either_path_without_hidden_features(self):
        frame = visible(frame_for(0))
        choice = act.encode_act(frame)
        model = act.policy(3)
        for i in (0, 1):
            model._b2.fill(0)
            model._b2[act.MAP + i] = 1000
            self.assertEqual(choice.sample(model, np.random.default_rng(0)), f"choose_map:{i}:2")
        frame["scoring_features"] = {"enemy_points": 99}
        frame["observation"]["run"].update(seed="secret", rng_counters={"x": 1})
        np.testing.assert_array_equal(choice.vector, act.encode_act(frame).vector)
        frame["observation"]["visible"]["current_hp"] -= 1
        self.assertFalse(np.array_equal(choice.vector, act.encode_act(frame).vector))

    def test_menus_random_target_and_potion_identity(self):
        for make in (shop, rest):
            frame = visible(make())
            choice = act.encode_act(frame)
            self.assertEqual(choice.mask.sum(), len(frame["legal_actions"]))
            self.assertTrue(all(i >= act.MENU for i in np.flatnonzero(choice.mask)))
        frame = visible(combat_frame())
        obs = frame["observation"]
        obs["combat"]["piles"][0]["cards"][1].update(target_type="RandomEnemy", model_id="NEW")
        obs["visible"]["potions"][1] = "P"
        frame["legal_actions"].append(action("drink", "use_potion", slot=1, model_id="P", target_id=3))
        self.assertIn("drink", act.encode_act(frame).slots)
        obs["visible"]["potions"][1] = "OTHER"
        with self.assertRaises(ValueError):
            act.encode_act(frame)

    def test_neows_fury_uses_individual_cards_and_optional_done(self):
        # 176 possible subsets, at most 11 legal actions at a time.
        initial = act.encode_act(card_prompt())
        self.assertEqual(initial.mask.sum(), 11)
        self.assertEqual(initial.slots[act.MENU], "choose_cards:q:done")
        model = act.policy(5)
        rng = np.random.default_rng(1)
        selected = []
        for i in (7, 2):
            model._b2.fill(0)
            model._b2[act.MENU + i + 1] = 1000
            prompt = act.encode_act(card_prompt(selected=selected))
            self.assertEqual(prompt.sample(model, rng), f"choose_cards:q:pick:{i}")
            selected.append(str(i))
        prompt = act.encode_act(card_prompt(selected=selected))
        self.assertEqual(prompt.mask.sum(), 9)
        self.assertFalse(prompt.mask[act.MENU + 8] or prompt.mask[act.MENU + 3])
        self.assertFalse(np.array_equal(initial.vector, prompt.vector))
        model._b2[act.MENU] = 2000
        self.assertEqual(prompt.sample(model, rng), "choose_cards:q:done")
        self.assertEqual(act.encode_act(card_prompt(100, 0, 50)).mask.sum(), 101)

    def test_multi_select_requires_every_legal_next_pick(self):
        frame = card_prompt(8, 2, 2)
        self.assertEqual(act.encode_act(frame).mask.sum(), 8)
        frame["legal_actions"].pop()
        with self.assertRaises(ValueError):
            act.encode_act(frame)
        for selected in [(), ("1",), ("3", "4")]:
            prompt = act.encode_act(card_prompt(8, 2, 3, selected))
            self.assertEqual(prompt.mask[act.MENU], len(selected) >= 2)
            self.assertEqual(prompt.mask.sum(), 8 - len(selected) + (len(selected) >= 2))
        for invalid in [("1", "1"), ("bad",), ("1", "2", "3")]:
            with self.assertRaises(ValueError):
                act.encode_act(card_prompt(selected=invalid))
        frame = card_prompt(lo=2, selected=["1"])
        frame["legal_actions"].append(card_prompt()["legal_actions"][-1])
        with self.assertRaises(ValueError):
            act.encode_act(frame)
        frame = card_prompt(selected=["1"])
        frame["legal_actions"][0]["parameters"]["option_ids"] = ["1"]
        with self.assertRaises(ValueError):
            act.encode_act(frame)

    def test_card_transition_cannot_drop_replace_or_duplicate_a_pick(self):
        first = card_prompt()["observation"]
        one = card_prompt(selected=["0"])["observation"]
        two = card_prompt(selected=["0", "1"])["observation"]
        pick = first["decision"]["legal_actions"][0]
        check_card_transition(first, pick, one)
        for bad in (first, two, {}, card_prompt(selected=["1"])["observation"]):
            with self.assertRaises(ValueError):
                check_card_transition(first, pick, bad)
        done = first["decision"]["legal_actions"][-1]
        check_card_transition(one, done, {})
        last = two["decision"]["legal_actions"][0]
        check_card_transition(two, last, {})
        with self.assertRaises(ValueError):
            check_card_transition(two, last, two)
        with self.assertRaises(ValueError):
            check_card_transition({}, {}, one)

    def test_custom_skip_and_potion_take(self):
        item = dict(selected=False, implementation="PotionReward", kind="potion", model_id="P")
        offer = dict(can_skip=True, rewards=[dict(reward_index=0, reward=item, children=[])])
        actions = [action("choose_custom_reward:0:-1:0:potion:P", "choose_custom_reward",
                          reward_index=0, child_index=-1, option_index=0, reward_kind="potion", model_id="P"),
                   action("skip_custom_rewards", "skip_custom_rewards")]
        frame = visible(menu("custom_reward_choice", actions, outstanding_rewards=offer))
        self.assertEqual(act.encode_act(frame).mask.sum(), 2)
        inventory = frame["observation"]["visible"]
        inventory["potions"] = ["BLOCK_POTION", "ENERGY_POTION", "ATTACK_POTION"]
        full = deepcopy(frame)
        decision = act.encode_act(frame, campaign=True)
        self.assertEqual(decision.mask.sum(), 1)
        self.assertTrue(decision.forced)
        self.assertEqual(decision.slots[act.MENU + 1], "skip_custom_rewards")
        self.assertEqual(frame, full)
        mixed = deepcopy(frame)
        mixed["observation"]["outstanding_rewards"]["rewards"].append(dict(
            reward_index=1, reward=dict(selected=False, implementation="RelicReward", kind="relic", model_id="R"),
            children=[]))
        relic = "choose_custom_reward:1:-1:0:relic:R"
        mixed["legal_actions"].insert(1, action(relic, "choose_custom_reward",
            reward_index=1, child_index=-1, option_index=0, reward_kind="relic", model_id="R"))
        self.assertEqual(act.encode_act(mixed).slots[act.MENU:act.MENU + 3],
                         (None, relic, "skip_custom_rewards"))
        inventory["potions"][1] = None
        self.assertFalse(act.encode_act(frame, campaign=True).forced)
        self.assertEqual(act.encode_act(frame, campaign=True).mask.sum(), 2)
        offer["can_skip"] = False
        with self.assertRaises(ValueError):
            act.encode_act(frame)
        actions.pop()
        inventory["potions"][1] = "P"
        with self.assertRaisesRegex(ValueError, "No available custom reward"):
            act.encode_act(frame)


def boss_trace(*, loss=False):
    start = visible(frame_for(points=[point(3, 1, "Boss")]))
    battle = visible(combat_frame())
    battle["legal_actions"][:] = [action("end", "end_turn")]
    battle["observation"]["combat"]["playable_targets"] = [None] * 3
    end = deepcopy(battle)
    enemies = end["observation"]["combat"]["creatures"]
    end["enemy_outcomes"] = [dict(combat_id=e["combat_id"], model_id=e["model_id"],
                                   outcome="alive" if loss else "defeated") for e in enemies[1:]]
    if loss:
        enemies[0].update(alive=False, hp=0)
        end["legal_actions"].clear()
        end["terminated"] = end["observation"]["terminal"] = True
        end["observation"]["decision"]["kind"] = "terminal"
    else:
        del enemies[1:]
        end["legal_actions"][:] = [action("generate_room_rewards", "generate_room_rewards")]
    frames = [start, battle, end]
    for i, frame in enumerate(frames):
        frame["state_hash"] = str(i)
        frame["observation"]["game_build"] = BUILD
        frame["observation"]["run"].update(seed="test", rng_counters={"x": i})
        frame["scoring_features"] = dict(character="IRONCLAD", act_index=0, map_col=3, map_row=1,
                                         act_floor=2, current_hp=0 if loss and i == 2 else 70)
        if i:
            previous = frames[i - 1]["legal_actions"][0]
            frame["transition"] = dict(kind=previous["kind"], action_id=previous["action_id"], history_length=i)
        else:
            frame["transition"] = dict(kind="run_reset", replayed_actions=0)
    return frames


def with_neow(frames):
    frames = deepcopy(frames)
    option = dict(option_index=0, text_key="NEOW.pages.INITIAL.options.TEST", is_proceed=False)
    first = visible(menu("event_choice", [action("choose_event:0:" + option["text_key"], "choose_event", **option)],
                         event=dict(model_id="NEOW", options=[dict(option, locked=False, chosen=False)], finished=False)))
    leave = visible(menu("event_complete", [action("leave_event", "leave_event")],
                         event=dict(model_id="NEOW", options=[], finished=True)))
    for i, frame in enumerate((first, leave)):
        frame["state_hash"] = f"opening-{i}"
        frame["scoring_features"] = frames[0]["scoring_features"]
        frame["observation"]["game_build"] = BUILD
        frame["observation"]["run"] = frames[0]["observation"]["run"].copy()
    first["transition"] = frames[0]["transition"]
    leave["transition"] = dict(action_id=first["legal_actions"][0]["action_id"], kind="choose_event",
                               history_length=1)
    frames[0]["transition"] = dict(action_id="leave_event", kind="leave_event", history_length=0)
    for frame in frames:
        frame["transition"]["history_length"] += 2
    return [first, leave, *frames]


class PilotTests(unittest.TestCase):
    def attempt(self, frames, limit=10):
        steps = iter(with_neow(frames))
        self.calls = []

        def call(method, params=None):
            if method == "hello":
                return dict(supported_subset="Ironclad A0 Act 1 pilot v2", game_build=BUILD,
                            server="sts2-native-sim-godot", protocol_version=1,
                            observation_schema_version=2, certifying=False,
                            methods=["hello", "run_reset", "run_step", "close"])
            self.calls.append(params.get("action_id"))
            return next(steps)

        with patch("tests.check_act_pilot.verify_decision"):
            return play(call, act.policy(0), "test", 42, limit=limit + 2)

    def test_combat_entry_can_pause_for_a_card_before_first_turn(self):
        start, battle, end = boss_trace()
        prompt = menu("card_choice", [action("choose_cards:q:0", "choose_cards", choice_id="q", option_ids=["0"])],
                      outstanding_choice=dict(choice_id="q", kind="choose_cards", min_select=1, max_select=1,
                                              options=[dict(option_id="0", model_id="STRIKE")]))
        opening = deepcopy(battle)
        opening["state_hash"] = "before-draw"
        opening["legal_actions"] = prompt["legal_actions"]
        for key in ("decision", "outstanding_choice"):
            opening["observation"][key] = prompt["observation"][key]
        pick = opening["legal_actions"][0]
        battle["transition"] = dict(kind=pick["kind"], action_id=pick["action_id"], history_length=2)
        end["transition"]["history_length"] = 3
        result = self.attempt([start, opening, battle, end])
        self.assertEqual(self.calls[-2:], [pick["action_id"], "end"])
        self.assertEqual((result["fights"], result["points"]), (1, 2))

    def test_boss_stops_before_reward_even_without_terminal_flag(self):
        for loss in (False, True):
            result = self.attempt(boss_trace(loss=loss))
            self.assertEqual(result["outcome"], "death" if loss else "boss_clear")
            self.assertEqual(result["points"], 0 if loss else 2)
            self.assertEqual(result["fitness"], 300 if loss else 2460)
            self.assertEqual((result["elites"], result["damage_bonus"]), (0, 0))
            self.assertEqual(result["opening"], "TEST")
            self.assertEqual(self.calls, [None, "choose_event:0:NEOW.pages.INITIAL.options.TEST",
                                          "leave_event", "choose_map:3:1", "end"])

    def test_elite_then_boss_loss_scores_each_fight_once(self):
        points = [point(3, 1, "Elite", 3), point(3, 2, "Boss")]
        opening, elite, win = boss_trace()
        opening["observation"]["map"]["points"] = points
        opening["legal_actions"][0]["parameters"]["point_type"] = "Elite"
        rewards = visible(menu("room_reward_choice", [action("leave_room_rewards", "leave_room_rewards")],
                               room_rewards=dict(rewards=[], current_hp=70)))
        returned = visible(frame_for(3, points=points))
        _, boss, death = boss_trace(loss=True)
        # Same combat IDs as the elite. One confirmed kill and 10 of 25 HP off the survivor.
        death["enemy_outcomes"][1]["outcome"] = "defeated"
        creatures = death["observation"]["combat"]["creatures"]
        creatures.pop()
        creatures[1]["hp"] = 15
        frames = [opening, elite, win, rewards, returned, boss, death]
        for i in range(3, len(frames)):
            frame = frames[i]
            previous = frames[i - 1]["legal_actions"][0]
            frame["state_hash"] = str(i)
            frame["transition"] = dict(kind=previous["kind"], action_id=previous["action_id"], history_length=i)
            frame["observation"]["game_build"] = BUILD
            frame["observation"]["run"].update(seed="test", rng_counters={"x": i})
            row = 2 if i >= 5 else 1
            frame["scoring_features"] = dict(win["scoring_features"], map_row=row, act_floor=row + 1,
                                             current_hp=0 if frame is death else 70)
        for outcome, wins in (("defeated", 1), ("escaped", 0)):
            for event in win["enemy_outcomes"]:
                event["outcome"] = outcome
            case = self.attempt(frames)
            self.assertEqual((case["elites"], case["points"], case["damage_bonus"]), (wins, 1 + 2 * wins, 40))
            self.assertEqual(case["fitness"], 680 if wins else 470)

    def test_elite_loss_with_a_kill_and_escape_is_not_a_win(self):
        start, battle, end = boss_trace(loss=True)
        start["observation"]["map"]["points"] = [point(3, 1, "Elite", 3), point(3, 2, "Boss")]
        start["legal_actions"][0]["parameters"]["point_type"] = "Elite"
        end["enemy_outcomes"][0]["outcome"] = "defeated"
        end["enemy_outcomes"][1]["outcome"] = "escaped"
        del end["observation"]["combat"]["creatures"][1:]
        case = self.attempt([start, battle, end])
        self.assertEqual((case["elites"], case["points"], case["damage_bonus"], case["fitness"]), (0, 1, 0, 30))
        end["enemy_outcomes"][1]["outcome"] = "alive"
        with self.assertRaisesRegex(ValueError, "Conflicting enemy"):
            self.attempt([start, battle, end])

    def test_wrong_room_missing_evidence_and_limit_are_not_losses(self):
        with self.assertRaisesRegex(ValueError, "budget"):
            self.attempt(boss_trace(), limit=1)
        frames = boss_trace()
        frames[1]["scoring_features"]["map_col"] = 0
        with self.assertRaisesRegex(ValueError, "Wrong room"):
            self.attempt(frames)
        frames = boss_trace(loss=True)
        frames[-1]["enemy_outcomes"].pop()
        with self.assertRaisesRegex(ValueError, "Incomplete enemy"):
            self.attempt(frames)

    def test_only_verified_noncombat_death_ends_run(self):
        start, _, terminal = boss_trace(loss=True)
        path = start["observation"]["map"]
        path["points"] = [point(3, 1, "Unknown", 3), point(3, 2, "Boss")]
        start["legal_actions"][0]["parameters"]["point_type"] = "Unknown"
        terminal["transition"] = dict(kind="choose_map", action_id="choose_map:3:1", history_length=1)
        terminal.pop("enemy_outcomes")
        terminal["observation"].pop("combat")
        terminal["observation"]["decision"]["kind"] = "run_terminal"
        terminal["scoring_features"]["current_hp"] = 0
        result = self.attempt([start, terminal])
        self.assertEqual(result["outcome"], "death")
        self.assertEqual((result["fitness"], result["damage_bonus"], result["elites"]), (0, 0, 0))
        terminal["scoring_features"]["current_hp"] = 1
        with self.assertRaises(ValueError):
            self.attempt([start, terminal])
