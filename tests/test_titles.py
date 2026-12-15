import unittest

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from src.knowledge.cards import TITLES
from src.vision.hand import detect_costs
from tests.test_combat import cost, damaged_hud


def draw_title(pixels, center, title, angle=0, *, green=False):
    x, y = center
    image = Image.new("L", (200, 64))
    ImageDraw.Draw(image).text(
        (100, 32), title, 255, font=ImageFont.load_default(28), anchor="mm"
    )
    ink = np.asarray(image.rotate(angle, Image.Resampling.BILINEAR)) > 110
    region = pixels[y - 32:y + 32, x - 100:x + 100]
    region[ink] = (100, 248, 104) if green else (226, 246, 255)


class TitleTests(unittest.TestCase):
    def test_fanned_hand_with_duplicates_and_modified_costs(self):
        pixels = damaged_hud()
        expected = ["Defend", "Bash", "Strike", "Defend"]
        for i, name in enumerate(expected):
            x = 720 + 245 * i
            cost(pixels, x, 1220, "0")
            draw_title(pixels, (x + 141, 1220 + 12 * i), name, 7 - i * 5)
        before = pixels.copy()
        cards = detect_costs(pixels, titles=TITLES)
        self.assertEqual([c.title for c in cards], expected)
        self.assertEqual([c.value for c in cards], [0] * 4)
        np.testing.assert_array_equal(pixels, before)

    def test_upgrades_need_matching_color_and_suffix(self):
        for name, green, expected in [
            ("Strike+", True, "Strike+"), ("Defend+", True, "Defend+"),
            ("Bash+", True, "Bash+"), ("Bash+", False, None), ("Bash", True, None),
        ]:
            with self.subTest(name=name, green=green):
                pixels = damaged_hud()
                cost(pixels, 900, 1200, "2")
                draw_title(pixels, (1041, 1218), name, -6, green=green)
                card, = detect_costs(pixels, titles=TITLES)
                self.assertEqual(card.title, expected)

    def test_unrelated_clipped_or_covered_text_keeps_cost_only(self):
        for name in ["", "Anger", "Dash", "Rush", "Twin Strike", "Defend", "Bash+"]:
            with self.subTest(name=name):
                pixels = damaged_hud()
                cost(pixels, 900, 1200, "1")
                draw_title(pixels, (1041, 1218), name, 6, green=name.endswith("+"))
                if name == "Defend":
                    pixels[1190:1240, 1020:1050] = 0
                if name == "Bash+":
                    pixels[1190:1240, 1060:1090] = 0
                card, = detect_costs(pixels, titles=TITLES)
                self.assertEqual(card.value, 1)
                self.assertIsNone(card.title)

    def test_other_cards_do_not_contribute_starter_effects(self):
        for name, angle in [("Wound", -9), ("Cleave", -6), ("Dazed", 9), ("True Grit", -9)]:
            with self.subTest(name=name):
                pixels = damaged_hud()
                cost(pixels, 900, 1200, "1")
                draw_title(pixels, (1042, 1218), name, angle)
                card, = detect_costs(pixels, titles=TITLES)
                self.assertIsNone(card.title)
