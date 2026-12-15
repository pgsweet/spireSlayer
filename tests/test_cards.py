import unittest
from collections import Counter
from dataclasses import FrozenInstanceError

from src.knowledge.cards import STARTER_DECK, TITLES, Effect, lookup


class CardTests(unittest.TestCase):
    def test_starter_deck_is_a_multiset_of_base_cards(self):
        self.assertEqual(Counter(STARTER_DECK), {"Strike": 5, "Defend": 4, "Bash": 1})
        self.assertEqual(set(TITLES), {name + suffix for name in STARTER_DECK for suffix in ("", "+")})

    def test_all_printed_variants_and_effect_order(self):
        for suffix, damage, block, bash, turns in [("", 6, 5, 8, 2), ("+", 9, 8, 10, 3)]:
            with self.subTest(suffix=suffix):
                strike = lookup("Strike" + suffix)
                defend = lookup("Defend" + suffix)
                smash = lookup("Bash" + suffix)
                for card in (strike, defend, smash):
                    self.assertEqual(card.upgraded, bool(suffix))
                    self.assertEqual(card.character, "Ironclad")
                for card in (strike, smash):
                    self.assertEqual((card.kind, card.target), ("attack", "one_enemy"))
                self.assertEqual((defend.kind, defend.target), ("skill", "self"))
                self.assertEqual([c.printed_cost for c in (strike, defend, smash)], [1, 1, 2])
                self.assertEqual(strike.effects, (Effect("damage", damage),))
                self.assertEqual(defend.effects, (Effect("block", block),))
                self.assertEqual(smash.effects, (Effect("damage", bash), Effect("vulnerable", turns)))

    def test_unknowns_do_not_resolve_by_prefix_or_downgrade(self):
        for title in [None, "", "Strik", "Bash++", "Strike?", "Twin Strike", "Dash"]:
            with self.subTest(title=title):
                self.assertIsNone(lookup(title))
        with self.assertRaises(FrozenInstanceError):
            lookup("Strike").effects[0].amount = 50
        self.assertEqual(lookup("Strike").effects[0].amount, 6)
