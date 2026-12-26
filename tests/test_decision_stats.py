"""Offline reports on decoded PPO rows. No simulator, model or gameplay input."""

from copy import deepcopy
from unittest import TestCase

from live.ppo_probe import _combat
from src.training import decision_stats as stats
from tests.test_act_policy import visible
from tests.test_room_choices import action, menu, rewards


def rest(hp):
    choices = [action(name, "choose_rest", option_id=name) for name in ("SMITH", "HEAL")]
    frame = visible(menu("rest_choice", choices))
    frame["observation"]["visible"]["current_hp"] = hp
    return frame


def cheese(name="ROOM_FULL_OF_CHEESE"):
    choices = [action(key, "choose_event", text_key=f"{name}.pages.INITIAL.options.{key}")
               for key in ("SEARCH", "GORGE")]
    return menu("event_choice", choices, event=dict(model_id=name))


class DecisionStatsTests(TestCase):
    def test_one_or_two_strikes_need_energy_target_and_distinct_legal_cards(self):
        frame = _combat("Attack", True)
        combat = frame["observation"]["combat"]
        enemy = combat["creatures"][1]
        enemy.update(hp=5, block=1)
        defend, strike = "play:1:none", "play:0:1"
        before = deepcopy(frame)
        result = stats.count([(frame, defend, 0), (frame, strike, 0), (frame, "end_turn", 0)])
        self.assertEqual((result["strike_lethal"], result["lethal_defend"], result["lethal_strike"]), (3, 1, 1))
        self.assertEqual(frame, before)
        enemy["hp"] = 14
        hand = combat["piles"][0]["cards"]
        hand.append(dict(hand[1], net_id=2, instance_id="other", upgrades=1))
        combat["playable_targets"].append([1])
        extra = action("extra", "play_card", card_id=2, instance_id="other", target_id=1)
        frame["legal_actions"].append(extra)
        rows = [(frame, defend, 0)]
        self.assertEqual(stats.count(rows)["strike_lethal"], 0)
        combat["energy"] = 2
        self.assertEqual(stats.count(rows)["strike_lethal"], 1)
        enemy["block"] = 2
        self.assertEqual(stats.count(rows)["strike_lethal"], 0)
        enemy["block"] = 1
        extra["parameters"]["target_id"] = 99
        self.assertEqual(stats.count(rows)["strike_lethal"], 0)
        extra["parameters"]["target_id"] = 1
        enemy["powers"].append(dict(model_id="INTANGIBLE_POWER", amount=1))
        self.assertEqual(stats.count(rows)["strike_lethal"], 0)
        enemy["powers"].clear()
        combat["creatures"].append(dict(enemy, combat_id=2))
        self.assertEqual(stats.count(rows)["strike_lethal"], 0)

    def test_defend_requires_known_nonattacking_intents_for_all_living_enemies(self):
        frame = _combat("Buff", False)
        rows = [(frame, "play:1:none", 0)]
        enemy = frame["observation"]["combat"]["creatures"][1]
        for intents in ([], [dict(intent_type="Unknown")], [dict(intent_type="Attack")],
                        [dict(intent_type="Debuff", damage=8)]):
            enemy["next_move"]["intents"] = intents
            self.assertEqual(stats.count(rows)["no_attack"], 0)
        enemy["next_move"]["intents"] = [dict(intent_type="Defend"), dict(intent_type="Buff")]
        result = stats.count(rows + [(frame, "end_turn", 0)])
        self.assertEqual((result["no_attack"], result["no_attack_defend"]), (2, 1))
        frame["observation"]["combat"]["creatures"].append(dict(
            enemy, combat_id=2, next_move=dict(intents=[dict(intent_type="Attack", damage=7)])))
        self.assertEqual(stats.count(rows)["no_attack"], 0)

    def test_only_resolved_gold_groups_count_once_including_leave(self):
        frame = rewards()
        rows = [(frame, "choose_room_reward:1:card:0:X", 0), (frame, "choose_room_reward:0:take", 0),
                (frame, "choose_room_reward:0:skip", 0), (frame, "leave_room_rewards", 0)]
        result = stats.count(rows)
        self.assertEqual((result["gold_take"], result["gold_skip"]), (1, 2))
        choices = [action("skip", "skip_custom_rewards")]
        for index in (0, 1, 1):
            choices.append(action(str(len(choices)), "choose_custom_reward", reward_kind="gold", reward_index=index))
        custom = menu("custom_reward_choice", choices)
        result = stats.count([(custom, "skip", 0)])
        self.assertEqual(result["gold_skip"], 2)
        stats.validate(result, 1)

    def test_exact_cheese_event_and_full_hp_rest_with_both_options(self):
        disabled = rest(80)
        disabled["legal_actions"].pop(0)
        rows = [(rest(79), "HEAL", 0), (rest(80), "HEAL", 0), (rest(80), "SMITH", 0),
                (disabled, "HEAL", 0), (cheese(), "SEARCH", 0), (cheese(), "GORGE", 0),
                (cheese("OTHER"), "SEARCH", 0)]
        expected = dict(stats.combine([]), full_hp_rest_site=2, full_hp_rest=1, full_hp_upgrade=1,
                        cheese_search=1, cheese_gorge=1)
        self.assertEqual(stats.count(rows), expected)
        self.assertEqual(stats.combine([stats.count(rows[:4]), stats.count(rows[4:])]), expected)

    def test_invalid_counters_rejected(self):
        empty = stats.combine([])
        stats.validate(empty, 0)
        with self.assertRaises(ValueError):
            stats.combine([dict(empty, no_attack=True)])
        for changed in ({}, dict(empty, extra=1), dict(empty, strike_lethal=True),
                        dict(empty, gold_skip=-1), dict(empty, no_attack_defend=1),
                        dict(empty, no_attack=1, no_attack_defend=1, strike_lethal=1, lethal_strike=1),
                        dict(empty, lethal_defend=1, lethal_strike=1, strike_lethal=1),
                        dict(empty, full_hp_upgrade=1), dict(empty, cheese_search=1, gold_take=1)):
            with self.subTest(changed=changed), self.assertRaises(ValueError):
                stats.validate(changed, 1)
