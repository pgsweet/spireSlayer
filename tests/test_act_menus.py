"""Synthetic Divine v2 room decisions. No native workers or policy calls."""

import unittest
from copy import deepcopy

from src.training.act_menus import KINDS, menu_options
from tests.test_room_choices import action, menu, returned_map, rewards


def rest():
    options = [dict(option_id="SMITH", enabled=True), dict(option_id="OTHER", enabled=False),
               dict(option_id="REST", enabled=True)]
    actions = [action("choose_rest:SMITH", "choose_rest", option_id="SMITH"),
               action("choose_rest:REST", "choose_rest", option_id="REST")]
    return menu("rest_choice", actions, rest_site=dict(selected=False, options=options))


def event():
    options = [
        dict(option_index=0, text_key="LOCKED", locked=True, chosen=False, is_proceed=False),
        dict(option_index=1, text_key="OLD", locked=False, chosen=True, is_proceed=False),
        dict(option_index=2, text_key="A/B +?", locked=False, chosen=False, is_proceed=False),
        dict(option_index=10, text_key="NEXT", locked=False, chosen=False, is_proceed=True),
    ]
    actions = [
        action("choose_event:2:A%2FB%20%2B%3F", "choose_event", option_index=2,
               text_key="A/B +?", is_proceed=False),
        action("choose_event:10:NEXT", "choose_event", option_index=10,
               text_key="NEXT", is_proceed=True),
    ]
    return menu("event_choice", actions, event=dict(model_id="EVENT", finished=False, options=options))


def shop():
    entries = [
        dict(entry_index=0, kind="card", model_id="A", cost=0, stocked=True, enough_gold=True),
        dict(entry_index=1, kind="relic", model_id="B", cost=50, stocked=False, enough_gold=True),
        dict(entry_index=2, kind="potion", model_id="C", cost=90, stocked=True, enough_gold=False),
        dict(entry_index=3, kind="card_removal", model_id=None, cost=75, stocked=True, enough_gold=True),
    ]
    actions = [
        action("buy_shop:0:card:A", "buy_shop", entry_index=0, entry_kind="card", model_id="A", cost=0),
        action("buy_shop:3:card_removal:none", "buy_shop", entry_index=3,
               entry_kind="card_removal", model_id=None, cost=75),
        action("leave_shop", "leave_shop"),
    ]
    return menu("shop_choice", actions, shop=dict(entries=entries))


def treasure():
    relics = [dict(option_index=0, model_id="X"), dict(option_index=1, model_id="X")]
    actions = [action("choose_treasure:0:X", "choose_treasure", option_index=0, model_id="X"),
               action("choose_treasure:1:X", "choose_treasure", option_index=1, model_id="X"),
               action("skip_treasure", "skip_treasure")]
    return menu("treasure_relic_choice", actions,
                treasure=dict(opened=True, resolved=False, relic_options=relics))


class ActMenuTests(unittest.TestCase):
    def test_canonical_slots_only_expose_visible_identity_and_shop_cost(self):
        cases = [
            (rest, (("choose_rest:REST", "choose_rest", "REST", 0),
                    ("choose_rest:SMITH", "choose_rest", "SMITH", 0))),
            (event, (("choose_event:2:A%2FB%20%2B%3F", "choose_event", "A/B +?", 0),
                     ("choose_event:10:NEXT", "choose_event", "NEXT", 0))),
            (shop, (("buy_shop:0:card:A", "buy_shop", "A", 0),
                    ("buy_shop:3:card_removal:none", "buy_shop", "", 75),
                    ("leave_shop", "leave_shop", "", 0))),
            (treasure, (("choose_treasure:0:X", "choose_treasure", "X", 0),
                        ("choose_treasure:1:X", "choose_treasure", "X", 0),
                        ("skip_treasure", "skip_treasure", "", 0))),
            (rewards, (("choose_room_reward:0:take", "choose_room_reward", "", 0),
                       ("choose_room_reward:0:skip", "choose_room_reward", "", 0),
                       ("choose_room_reward:1:card:0:X", "choose_room_reward", "X", 0),
                       ("choose_room_reward:1:card:1:Y", "choose_room_reward", "Y", 0),
                       ("choose_room_reward:1:skip", "choose_room_reward", "", 0),
                       ("leave_room_rewards", "leave_room_rewards", "", 0))),
        ]
        for make, expected in cases:
            with self.subTest(make=make):
                frame = make()
                self.assertEqual(menu_options(frame), expected)
                frame["legal_actions"].reverse()
                before = deepcopy(frame)
                self.assertEqual(menu_options(frame), expected)
                self.assertEqual(frame, before)

    def test_single_actions_and_completion_flags(self):
        cases = [
            ("rest_complete", "leave_rest", dict(rest_site=dict(selected=True, options=[]))),
            ("event_complete", "leave_event", dict(event=dict(finished=True, options=[]))),
            ("treasure_open", "open_treasure",
             dict(treasure=dict(opened=False, resolved=False, relic_options=[]))),
            ("treasure_complete", "leave_treasure",
             dict(treasure=dict(opened=True, resolved=True, relic_options=[]))),
            ("shop_choice", "leave_shop", dict(shop=dict(entries=[]))),
            ("room_reward_choice", "leave_room_rewards", dict(room_rewards=dict(rewards=[]))),
        ]
        for decision, kind, fields in cases:
            with self.subTest(decision=decision):
                frame = menu(decision, [action(kind, kind)], **fields)
                self.assertEqual(menu_options(frame), ((kind, kind, "", 0),))
                frame["legal_actions"][0]["parameters"]["extra"] = True
                with self.assertRaises(ValueError):
                    menu_options(frame)

    def test_resolved_rewards_leave_only_the_remaining_offer_and_exits(self):
        for kind in ("relic", "potion"):
            frame = rewards()
            gold, card = frame["observation"]["room_rewards"]["rewards"]
            gold.update(kind=kind, options=[dict(model_id="ITEM")])
            card["resolved"] = True
            del frame["legal_actions"][2:5]
            take, skip, leave = frame["legal_actions"]
            take["parameters"].update(reward_kind=kind, model_id="ITEM")
            skip["parameters"].update(reward_kind=kind.title() + "Reward")
            with self.subTest(kind=kind):
                self.assertEqual(menu_options(frame), (
                    (take["action_id"], "choose_room_reward", "ITEM", 0),
                    (skip["action_id"], "choose_room_reward", "", 0),
                    (leave["action_id"], "leave_room_rewards", "", 0)))

    def test_parasol_sold_slots_keep_known_identities_but_no_purchase_action(self):
        frame = shop()
        entries = frame["observation"]["shop"]["entries"]
        for entry in entries:
            entry.update(stocked=False, enough_gold=True)
        with self.assertRaises(ValueError):
            menu_options(frame)  # Stale purchase actions, including card removal.
        del frame["legal_actions"][:-1]
        self.assertEqual(menu_options(frame), (("leave_shop", "leave_shop", "", 0),))
        for entry in entries[:-1]:
            with self.subTest(kind=entry["kind"]):
                model = entry.pop("model_id")
                with self.assertRaises(ValueError):
                    menu_options(frame)
                entry["model_id"] = model

    def test_native_shop_omits_null_model_only_for_card_removal(self):
        frame = shop()
        entries = frame["observation"]["shop"]["entries"]
        del entries[3]["model_id"]
        self.assertEqual(menu_options(frame), menu_options(shop()))
        del entries[0]["model_id"]
        with self.assertRaises(ValueError):
            menu_options(frame)

    def test_shop_rejects_invalid_entries_even_when_actions_agree(self):
        for cost in (-1, False, 0.0, "0"):
            frame = shop()
            frame["observation"]["shop"]["entries"][0]["cost"] = cost
            frame["legal_actions"][0]["parameters"]["cost"] = cost
            with self.subTest(cost=cost), self.assertRaises(ValueError):
                menu_options(frame)
        frame = shop()
        frame["observation"]["shop"]["entries"][0]["kind"] = "unknown"
        frame["legal_actions"][0] = action("buy_shop:0:unknown:A", "buy_shop", entry_index=0,
                                           entry_kind="unknown", model_id="A", cost=0)
        with self.assertRaises(ValueError):
            menu_options(frame)

    def test_missing_extra_duplicate_or_mismatched_legal_actions(self):
        for make in (rest, event, shop, treasure, rewards):
            for i in range(len(make()["legal_actions"])):
                frame = make()
                frame["legal_actions"].pop(i)
                with self.subTest(make=make, missing=i), self.assertRaises(ValueError):
                    menu_options(frame)
            for mutate in (
                lambda a: a.append(a[0]),
                lambda a: a.append(action("extra", "leave_shop")),
                lambda a: a[0].update(action_id="wrong"),
                lambda a: a[0].update(kind="unknown"),
                lambda a: a[0]["parameters"].clear(),
            ):
                frame = make()
                mutate(frame["legal_actions"])
                with self.subTest(make=make, mutate=mutate), self.assertRaises(ValueError):
                    menu_options(frame)
            frame = make()
            frame["legal_actions"] = frame["legal_actions"][1:]
            with self.subTest(make=make), self.assertRaises(ValueError):
                menu_options(frame)

    def test_independent_observation_disagreements(self):
        for make, change in (
            (rest, lambda o: o["rest_site"].update(selected=True)),
            (rest, lambda o: o["rest_site"]["options"][1].update(enabled=True)),
            (rest, lambda o: o["rest_site"]["options"][1].update(option_id="REST")),
            (event, lambda o: o["event"].update(finished=True)),
            (event, lambda o: o["event"]["options"][0].update(locked=False)),
            (event, lambda o: o["event"]["options"][1].update(chosen=False)),
            (event, lambda o: o["event"]["options"][2].update(is_proceed=0)),
            (event, lambda o: o["event"]["options"][1].update(option_index=0)),
            (shop, lambda o: o["shop"]["entries"][0].update(cost=False)),
            (shop, lambda o: o["shop"]["entries"][1].update(stocked=True)),
            (shop, lambda o: o["shop"]["entries"][2].update(enough_gold=True)),
            (shop, lambda o: o["shop"]["entries"][3].update(cost=74)),
            (treasure, lambda o: o["treasure"].update(opened=False)),
            (treasure, lambda o: o["treasure"]["relic_options"][0].update(option_index=False)),
            (rewards, lambda o: o["room_rewards"]["rewards"][1]["options"][0].update(model_id="Z")),
        ):
            frame = make()
            change(frame["observation"])
            with self.subTest(make=make, change=change), self.assertRaises(ValueError):
                menu_options(frame)

    def test_reject_other_prompts_and_nested_or_terminal_menus(self):
        for field in ("outstanding_choice", "outstanding_rewards", "shop", "reward", "custom_rewards"):
            frame = rest()
            frame["observation"][field] = {}
            with self.subTest(field=field), self.assertRaises(ValueError):
                menu_options(frame)
        terminal = event()
        terminal["terminated"] = terminal["observation"]["terminal"] = True
        generate = action("generate_room_rewards", "generate_room_rewards")
        for frame in (terminal, returned_map(), menu("combat_action", [generate]),
                      menu("custom_reward_choice", []), menu("rest_choice", []),
                      menu("event_choice", [], event=dict(finished=False, options=[]))):
            with self.assertRaises(ValueError):
                menu_options(frame)

    def test_policy_kind_order(self):
        self.assertEqual(KINDS, ("choose_rest", "leave_rest", "buy_shop", "leave_shop",
                                 "choose_event", "leave_event", "open_treasure", "choose_treasure",
                                 "skip_treasure", "leave_treasure", "choose_room_reward",
                                 "leave_room_rewards"))
