"""Synthetic run-mode menus, independent of native workers."""

import unittest
from copy import deepcopy

from src.training.room_choices import room_action_ids


def action(action_id, kind, **parameters):
    return dict(action_id=action_id, kind=kind, parameters=parameters)


def menu(kind, actions, **fields):
    obs = dict(schema_version=2, run=dict(ascension=0, act_index=0),
               terminal=False, victory=False, decision=dict(kind=kind, legal_actions=actions),
               **fields)
    return dict(observation=obs, legal_actions=actions, terminated=False, victory=False)


def rewards():
    offers = [
        dict(reward_index=0, kind="gold", resolved=False, options=[]),
        dict(reward_index=1, kind="card", resolved=False,
             options=[dict(model_id="X"), dict(model_id="Y")]),
    ]
    kind = "choose_room_reward"
    actions = [
        action("choose_room_reward:0:take", kind, reward_index=0, option_index=0,
               reward_kind="gold", model_id=None),
        action("choose_room_reward:0:skip", kind, reward_index=0, option_index=-1,
               reward_kind="GoldReward", model_id=None),
        action("choose_room_reward:1:card:0:X", kind, reward_index=1, option_index=0,
               reward_kind="card", model_id="X"),
        action("choose_room_reward:1:card:1:Y", kind, reward_index=1, option_index=1,
               reward_kind="card", model_id="Y"),
        action("choose_room_reward:1:skip", kind, reward_index=1, option_index=-1,
               reward_kind="CardReward", model_id=None),
        action("leave_room_rewards", "leave_room_rewards"),
    ]
    result = menu("room_reward_choice", actions, room_rewards=dict(rewards=offers))
    del result["observation"]["run"]["act_index"]
    return result


def card_groups(*resolved):
    """Two room rewards with a common card in the same option slot."""
    offers, actions = [], []
    for index, other in enumerate(("Y", "Z")):
        options = [dict(model_id="X"), dict(model_id=other)]
        offers.append(dict(reward_index=index, kind="card", resolved=index in resolved, options=options))
        if index in resolved:
            continue
        prefix = f"choose_room_reward:{index}"
        for slot, card in enumerate(("X", other)):
            actions.append(action(f"{prefix}:card:{slot}:{card}", "choose_room_reward", reward_index=index,
                                  option_index=slot, reward_kind="card", model_id=card))
        actions.append(action(f"{prefix}:skip", "choose_room_reward", reward_index=index,
                              option_index=-1, reward_kind="CardReward", model_id=None))
    actions.append(action("leave_room_rewards", "leave_room_rewards"))
    return menu("room_reward_choice", actions, room_rewards=dict(rewards=offers))


def returned_map():
    current = dict(col=1, row=0)
    choices = [dict(col=0, row=1), dict(col=2, row=1)]
    points = [dict(coord=current, point_type="Monster", children=choices),
              dict(coord=choices[0], point_type="Monster", children=[]),
              dict(coord=choices[1], point_type="Event", children=[])]
    actions = [action("choose_map:0:1", "choose_map", col=0, row=1, point_type="Monster"),
               action("choose_map:2:1", "choose_map", col=2, row=1, point_type="Event")]
    return menu("map_choice", actions, map=dict(visited=[current], current=current, points=points))


class RoomChoiceTests(unittest.TestCase):
    def test_card_reward_groups_reject_stale_missing_and_cross_wired_actions(self):
        for index in (0, 1):
            frame = card_groups(index)
            frame["legal_actions"].insert(0, card_groups()["legal_actions"][3 * index])
            with self.subTest(stale=index), self.assertRaises(ValueError):
                room_action_ids(frame)
            frame = card_groups(index)
            frame["legal_actions"].pop(0)
            with self.subTest(missing=1 - index), self.assertRaises(ValueError):
                room_action_ids(frame)
        frame = card_groups()
        frame["legal_actions"][3]["parameters"]["reward_index"] = 0
        with self.assertRaises(ValueError):
            room_action_ids(frame)

    def test_skip_is_not_leave_and_resolved_offers_drop_out(self):
        frame = rewards()
        actions = frame["legal_actions"]
        actions.reverse()
        before = deepcopy(frame)
        self.assertEqual(room_action_ids(frame), tuple(a["action_id"] for a in actions))
        self.assertEqual(frame, before)
        offers = frame["observation"]["room_rewards"]["rewards"]
        offers[1]["resolved"] = True
        with self.assertRaises(ValueError):
            room_action_ids(frame)
        del actions[1:4]
        self.assertEqual(room_action_ids(frame), ("leave_room_rewards", "choose_room_reward:0:skip",
                                                 "choose_room_reward:0:take"))
        offers[0]["resolved"] = True
        del actions[1:]
        self.assertEqual(room_action_ids(frame), ("leave_room_rewards",))

    def test_missing_duplicate_or_conflicting_actions(self):
        for make in (returned_map, rewards):
            count = len(make()["legal_actions"])
            for i in range(count):
                frame = make()
                frame["legal_actions"].pop(i)
                with self.subTest(menu=make, index=i), self.assertRaises(ValueError):
                    room_action_ids(frame)
            frame = make()
            frame["legal_actions"].append(frame["legal_actions"][0])
            with self.assertRaises(ValueError):
                room_action_ids(frame)
            frame = make()
            frame["legal_actions"] = frame["legal_actions"][1:]
            with self.assertRaises(ValueError):
                room_action_ids(frame)

    def test_special_card_is_one_take_or_skip_not_an_indexed_card_offer(self):
        frame = rewards()
        offer = frame["observation"]["room_rewards"]["rewards"][0]
        offer["kind"] = "specialcard"
        take, skip = frame["legal_actions"][:2]
        take["parameters"]["reward_kind"] = "specialcard"
        skip["parameters"]["reward_kind"] = "SpecialCardReward"
        self.assertEqual(room_action_ids(frame)[:2],
                         ("choose_room_reward:0:take", "choose_room_reward:0:skip"))
        offer["options"] = [dict(model_id="X")]
        with self.assertRaises(ValueError):
            room_action_ids(frame)
        offer["options"] = []
        skip["parameters"]["reward_kind"] = "CardReward"
        with self.assertRaises(ValueError):
            room_action_ids(frame)

    def test_reject_mismatched_or_unsupported_rewards(self):
        frame = rewards()
        nested = deepcopy(frame["legal_actions"])
        nested[2]["parameters"]["reward_index"] = True
        frame["observation"]["decision"]["legal_actions"] = nested
        with self.assertRaises(ValueError):
            room_action_ids(frame)
        for field, value in (("reward_index", True), ("option_index", False),
                             ("model_id", "Y"), ("reward_kind", "gold")):
            frame = rewards()
            frame["legal_actions"][2]["parameters"][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                room_action_ids(frame)
        for field, value in (("options", []), ("resolved", 0), ("kind", "unknown")):
            frame = rewards()
            frame["observation"]["room_rewards"]["rewards"][1][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                room_action_ids(frame)

    def test_relic_and_potion_require_a_matching_take_identity(self):
        for kind in ("relic", "potion"):
            frame = rewards()
            offer = frame["observation"]["room_rewards"]["rewards"][0]
            offer.update(kind=kind, options=[dict(model_id="ITEM")])
            take, skip = frame["legal_actions"][:2]
            take["parameters"].update(reward_kind=kind, model_id="ITEM")
            skip["parameters"].update(reward_kind=kind.title() + "Reward")
            self.assertEqual(room_action_ids(frame)[0], "choose_room_reward:0:take")
            take["parameters"]["model_id"] = None
            with self.subTest(kind=kind), self.assertRaises(ValueError):
                room_action_ids(frame)

    def test_post_fight_map_requires_all_and_only_unvisited_children(self):
        self.assertEqual(room_action_ids(returned_map()), ("choose_map:0:1", "choose_map:2:1"))
        for issue in ("initial", "visited", "unreachable", "unknown", "wrong_type", "pending"):
            frame = returned_map()
            obs = frame["observation"]
            path = obs["map"]
            if issue == "initial":
                path.update(visited=[], current=None)
            elif issue == "visited":
                path["visited"].insert(0, dict(col=2, row=1))
            elif issue == "unreachable":
                path["points"][0]["children"].pop()
            elif issue == "unknown":
                path["points"].pop()
            elif issue == "wrong_type":
                path["points"][1]["point_type"] = "Boss"
            else:
                obs["outstanding_choice"] = {}
            with self.subTest(issue=issue), self.assertRaises(ValueError):
                room_action_ids(frame)
