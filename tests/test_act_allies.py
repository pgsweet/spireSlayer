"""Offline pilot decisions with additional player-side creatures."""

from copy import deepcopy
import unittest

import numpy as np

from src.training.act_one import boss_result
from src.training.act_policy import encode_act
from src.training.linked_policy import combat_slots
from tests.check_act_pilot import _terminal_inventory
from tests.test_act_policy import boss_trace, visible
from tests.test_linked_policy import combat_frame
from tests.test_room_choices import action


def add_ally(frame):
    creatures = frame["observation"]["combat"]["creatures"]
    ally = dict(creatures[0], combat_id=42, model_id="ALLY", hp=7, max_hp=10, alive=True)
    creatures.insert(0, ally)
    return ally


class ActAllies(unittest.TestCase):
    def test_owner_and_all_slots_preserved(self):
        for act in range(3):
            frame = visible(combat_frame())
            obs = frame["observation"]
            obs["run"]["act_index"] = act
            obs["visible"]["potions"][0] = "P"
            for target in (0, 8):
                frame["legal_actions"].append(action(str(target), "use_potion", slot=0,
                                                      model_id="P", target_id=target))
            expected = encode_act(frame, act_index=act)
            add_ally(frame)
            original = deepcopy(frame)
            actual = encode_act(frame, act_index=act)
            self.assertEqual(expected.slots, actual.slots)
            np.testing.assert_array_equal(expected.vector, actual.vector)
            self.assertEqual(frame, original)
            with self.assertRaisesRegex(ValueError, "Unexpected combat owner"):
                combat_slots(frame, potions=True, act_index=act)

    def test_ambiguous_or_conflicting_owner(self):
        for fields in (dict(model_id="IRONCLAD"), dict(hp=70, max_hp=80),
                       dict(combat_id=8), dict(alive=False)):
            frame = visible(combat_frame())
            add_ally(frame).update(fields)
            with self.assertRaises(ValueError):
                encode_act(frame)
        frame = visible(combat_frame())
        add_ally(frame)
        frame["observation"]["visible"].update(current_hp=7, max_hp=10)
        with self.assertRaises(ValueError):
            encode_act(frame)

    def test_ally_targets_reject_entire_decision(self):
        for potion in (True, False):
            frame = visible(combat_frame())
            add_ally(frame)
            obs = frame["observation"]
            if potion:
                obs["visible"]["potions"][0] = "P"
                extra = action("ally", "use_potion", slot=0, model_id="P", target_id=42)
            else:
                obs["combat"]["playable_targets"][0].append(42)
                extra = action("ally", "play_card", instance_id="a", card_id=17, target_id=42)
            frame["legal_actions"].append(extra)
            reason = "Unsupported potion target" if potion else "Invalid native targets"
            with self.assertRaisesRegex(ValueError, reason):
                encode_act(frame)

    def test_boss_and_terminal_inventory_follow_owner(self):
        for loss in (True, False):
            frames = boss_trace(loss=loss)
            for frame in frames[1:]:
                add_ally(frame)
            end = frames[-1]
            state = end["observation"]["visible"]
            state["current_hp"] = 0 if loss else 70
            end["scoring_features"].update(schema_version=3, ascension=0, max_hp=80,
                                           deck=state["deck"], relics=state["relics"])
            self.assertIs(boss_result(frames), not loss)
            self.assertEqual(_terminal_inventory(end, "A", not loss)["hp"], state["current_hp"])
