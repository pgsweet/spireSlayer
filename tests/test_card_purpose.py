"""Only native card selector evidence may identify a prompt's operation."""

import unittest

from src.training.card_purpose import PURPOSES, card_purpose


def native(method):
    return f"MegaCrit.Sts2.Core.Commands.CardSelectCmd+<{method}>d__18.MoveNext"


class CardPurposeTests(unittest.TestCase):
    def test_native_picker_and_wrapper(self):
        wrapper = "MegaCrit.Sts2.Core.Commands.CardSelectCmd.FromDeckForRemoval"
        for stack, purpose in (
            (native("FromChooseACardScreen"), "gain"),
            (native("FromSimpleGridForRewards"), "gain"),
            (native("FromDeckForUpgrade"), "upgrade"),
            (native("FromDeckForEnchantment"), "enchant"),
            (native("FromDeckForTransformation"), "transform"),
            (native("FromDeckGeneric") + " > " + wrapper, "remove"),
            (" > ".join([native("FromDeckGeneric"), "MegaCrit.Sts2.Core.Commands.CardSelectCmd.FromDeckGeneric",
                          wrapper]), "remove"),
        ):
            with self.subTest(stack=stack):
                self.assertEqual(card_purpose(dict(provenance=stack)), purpose)
        self.assertEqual(card_purpose(dict(provenance=native("FromHandForUpgrade")), in_combat=True),
                         "upgrade")

    def test_unverified_prompts_stay_unknown(self):
        nested = " > ".join([native("FromDeckGeneric"), native("FromDeckForUpgrade"),
                             "MegaCrit.Sts2.Core.Commands.CardSelectCmd.FromDeckForRemoval"])
        for stack in ("", nested, native("FromDeckGeneric"), native("FromSimpleGrid"),
                      "Other." + native("FromDeckForUpgrade"), native("FromDeckForUpgradeLater"),
                      "MegaCrit.Sts2.Core.Models.Events.FromDeckForRemoval"):
            self.assertEqual(card_purpose(dict(provenance=stack)), "unknown")
        # The same screen also hosts combat effects such as the Knowledge Demon.
        self.assertEqual(card_purpose(dict(provenance=native("FromChooseACardScreen")), in_combat=True),
                         "unknown")
        self.assertEqual(card_purpose(dict(choice_id="FromDeckForRemoval")), "unknown")

    def test_live_contract_and_rejected_values(self):
        for purpose in PURPOSES:
            self.assertEqual(card_purpose(dict(purpose=purpose)), purpose)
        for choice in (dict(purpose=None), dict(purpose=1), dict(purpose="take"),
                       dict(provenance=[]), dict(purpose="gain", provenance=native("FromDeckForUpgrade"))):
            with self.subTest(choice=choice), self.assertRaises(ValueError):
                card_purpose(choice)
