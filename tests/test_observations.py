import unittest

import numpy as np

from src.knowledge.cards import TITLES
from src.training.observations import encode_observation


def record(**fields):
    return {
        "catalog_build": "v0.111.1",
        "combat": {
            "player_hp": None, "energy": None,
            "visible_enemies": [], "visible_cards": [], **fields,
        },
    }


def enemy(hp=None, markers=(), damage=None):
    return {"hp": hp, "visible_intents": list(markers), "displayed_damage": damage}


def card(title=None, cost=None):
    definition = None if title is None else {"title": title}
    return {"definition": definition, "displayed_cost": cost, "slot": None}


class ObservationTests(unittest.TestCase):
    def test_scaled_readings_masks_order_and_padding(self):
        frame = record(
            player_hp=[17, 80], energy=[0, 3],
            visible_enemies=[
                enemy([0, 39], ["attack", "debuff"], 8),
                enemy(None, ["attack"], 0), enemy(None, ["attack"]), enemy(),
            ],
            visible_cards=[card("Bash", 0), card("Bash"), card(), card(None, 2)],
        )
        vector = encode_observation(frame)
        self.assertEqual(vector.dtype, np.float32)
        self.assertEqual(vector.shape, (136,))
        self.assertTrue(np.isfinite(vector).all())
        np.testing.assert_allclose(vector[:6], [1, 0.17, 0.8, 1, 0, 0.3])
        np.testing.assert_allclose(vector[6:46].reshape(5, 8), [
            [1, 1, 0, 0.39, 1, 1, 1, 0.8],
            [1, 0, 0, 0, 1, 0, 1, 0],
            [1, 0, 0, 0, 1, 0, 0, 0],
            [1, 0, 0, 0, 0, 0, 0, 0],
            [0] * 8,
        ])
        np.testing.assert_allclose(vector[46:].reshape(10, 9), [
            [1, 1, 0, 0, 0, 0, 0, 1, 0],
            [1, 0, 0, 0, 0, 0, 0, 1, 0],
            [1, 0, 0, 0, 0, 0, 0, 0, 0],
            [1, 1, 0.2, 0, 0, 0, 0, 0, 0],
        ] + [[0] * 9] * 6)

    def test_missing_readings_excess_energy_and_all_titles(self):
        np.testing.assert_array_equal(encode_observation(record()), np.zeros(136))
        frame = record(energy=[5, 3], visible_cards=[card(name) for name in TITLES])
        vector = encode_observation(frame)
        np.testing.assert_allclose(vector[:6], [0, 0, 0, 1, 0.5, 0.3])
        np.testing.assert_array_equal(vector[46:].reshape(10, 9)[:6, 3:], np.eye(6))

    def test_only_visible_facts_affect_encoding(self):
        frame = record(visible_enemies=[enemy()], visible_cards=[card("Strike")])
        expected = encode_observation(frame)
        frame.update(seed="private", catalog_build="other", result="win", future=[1])
        combat = frame["combat"]
        combat.update(label=4, recommendation="other", rank=2)
        combat["visible_enemies"][0].update(x=42, description="attack 8")
        item = combat["visible_cards"][0]
        item.update(slot=7, y=11)
        item["definition"].update(printed_cost=1, upgraded=True, effects=[{"amount": 6}])
        np.testing.assert_array_equal(encode_observation(frame), expected)

    def test_capacity_includes_last_entry_and_rejects_overflow(self):
        frame = record(visible_enemies=[enemy()] * 5, visible_cards=[card("Bash+", 9)] * 10)
        vector = encode_observation(frame)
        self.assertEqual(vector.shape, (136,))
        self.assertEqual(vector[38], 1)
        self.assertEqual(vector[-1], 1)
        for key in ("visible_enemies", "visible_cards"):
            entries = frame["combat"][key]
            with self.subTest(key=key), self.assertRaises(ValueError):
                encode_observation(record(**{key: entries + entries[:1]}))

    def test_rejects_missing_or_malformed_facts(self):
        invalid = [
            None, [], {}, {"combat": None}, {"combat": {}}, record()["combat"],
            record(player_hp=[1]), record(player_hp=[81, 80]), record(energy=[0, 0]),
            record(energy=[True, 3]), record(energy=[1, None]), record(visible_cards=None),
            record(visible_enemies={}), record(visible_enemies=[None]),
            record(visible_cards=[{}]), record(visible_cards=[card("Other")]),
            record(visible_cards=[{"definition": {}, "displayed_cost": 1}]),
            record(visible_cards=[card(cost=False)]), record(visible_cards=[card(cost=10)]),
            record(visible_enemies=[enemy([-1, 5])]), record(visible_enemies=[enemy([1, 10**500])]),
            record(visible_enemies=[enemy(markers=["other"])]),
            record(visible_enemies=[enemy(markers=["attack", "attack"])]),
            record(visible_enemies=[enemy(damage=4)]),
        ]
        for damage in (-1, "1", 1.5, float("nan"), float("inf")):
            invalid.append(record(visible_enemies=[enemy(None, ["attack"], damage)]))
        for frame in invalid:
            with self.subTest(frame=frame), self.assertRaises(ValueError):
                encode_observation(frame)
