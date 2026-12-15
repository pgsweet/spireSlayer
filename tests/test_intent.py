import unittest

import numpy as np
from PIL import Image, ImageDraw

from src.vision.combat import annotate, detect_combat
from tests.test_combat import damaged_hud, draw_number


def attack(pixels, x, y, amount):
    """Synthetic diagonal marker, with a short crossing stroke."""
    image = Image.new("L", (52, 54))
    draw = ImageDraw.Draw(image)
    draw.line((2, 2, 49, 51), fill=255, width=8)
    draw.line((21, 43, 42, 22), fill=255, width=5)
    pixels[y:y + 54, x:x + 52][np.asarray(image) > 0] = (75, 78, 240)
    if amount is not None:
        draw_number(pixels, (x - 4, y + 52), amount)


def debuff(pixels, x, y):
    image = Image.new("L", (56, 60))
    ImageDraw.Draw(image).polygon(
        [(13, 0), (42, 0), (42, 26), (55, 26), (28, 59), (0, 26), (13, 26)],
        outline=255, width=3,
    )
    pixels[y:y + 60, x:x + 56][np.asarray(image) > 0] = (12, 50, 210)


def dim_text(pixels, center, text, font_size):
    overlay = np.zeros((40, 80, 3), dtype=np.uint8)
    draw_number(overlay, (40, 20), text, font_size)
    x, y = center
    pixels[y - 20:y + 20, x - 40:x + 40][overlay.any(axis=2)] = (174, 180, 188)


class IntentTests(unittest.TestCase):
    def test_attack_and_debuff_are_independent(self):
        pixels = damaged_hud()
        attack(pixels, 1860, 470, "12")
        debuff(pixels, 1930, 478)
        before = pixels.copy()
        hints = detect_combat(pixels)
        intent, = hints.enemy_intents
        self.assertEqual(intent.damage, 12)
        self.assertEqual(intent.description, "attack 12 + debuff")
        self.assertIsNotNone(intent.attack_box)
        self.assertIsNotNone(intent.debuff_box)
        image = Image.fromarray(pixels[:, :, ::-1])
        preview = annotate(image, hints)
        np.testing.assert_array_equal(before, pixels)
        digits = (1835, 509, 1875, 535)
        self.assertEqual(preview.crop(digits).tobytes(), image.crop(digits).tobytes())
        self.assertNotEqual(preview.crop((1800, 410, 2020, 550)).tobytes(),
                            image.crop((1800, 410, 2020, 550)).tobytes())

    def test_number_or_red_patch_alone_is_not_an_attack(self):
        pixels = damaged_hud()
        draw_number(pixels, (1895, 600), "8")
        pixels[548:601, 1899:1950] = (64, 64, 255)
        intent, = detect_combat(pixels).enemy_intents
        self.assertEqual(intent.description, "unknown")
        self.assertIsNone(intent.damage)

    def test_hollow_diamond_is_not_a_debuff(self):
        pixels = damaged_hud()
        image = Image.new("L", (56, 60))
        ImageDraw.Draw(image).polygon(
            [(28, 0), (0, 30), (28, 59), (55, 30)], outline=255, width=3
        )
        pixels[470:530, 1890:1946][np.asarray(image) > 0] = (12, 50, 210)
        self.assertEqual(detect_combat(pixels).enemy_intents[0].description, "unknown")

    def test_unrelated_markers_do_not_combine(self):
        pixels = damaged_hud()
        attack(pixels, 1860, 490, "5")
        debuff(pixels, 1930, 660)
        self.assertEqual(detect_combat(pixels).enemy_intents[0].description, "unknown")

    def test_zero_damage_is_distinct_from_hidden_damage(self):
        pixels = damaged_hud()
        attack(pixels, 1895, 470, "0")
        self.assertEqual(detect_combat(pixels).enemy_intents[0].description, "attack 0")
        pixels[507:538, 1878:1905] = 0
        self.assertEqual(detect_combat(pixels).enemy_intents[0].description, "attack ?")

    def test_unsupported_or_missing_damage_is_unknown(self):
        for amount in (None, "3x2", "X"):
            with self.subTest(amount=amount):
                pixels = damaged_hud()
                attack(pixels, 1895, 620, amount)
                intent, = detect_combat(pixels).enemy_intents
                self.assertEqual(intent.description, "attack ?")
                self.assertIsNone(intent.damage)

    def test_dim_separator_must_not_join_two_digits(self):
        pixels = damaged_hud()
        attack(pixels, 1895, 620, None)
        draw_number(pixels, (1878, 672), "3")
        draw_number(pixels, (1904, 672), "2")
        self.assertEqual(detect_combat(pixels).enemy_intents[0].damage, 32)

        dim_text(pixels, (1891, 672), "x", 14)
        intent, = detect_combat(pixels).enemy_intents
        self.assertEqual(intent.description, "attack ?")

    def test_dim_suffix_only_invalidates_its_own_damage(self):
        pixels = damaged_hud()
        pixels[790:821, 1360:1640] = pixels[990:1021, 1780:2060]
        attack(pixels, 1470, 432, "8")
        attack(pixels, 1890, 636, "5")
        dim_text(pixels, (1490, 484), "x2", 24)
        left, right = detect_combat(pixels).enemy_intents
        self.assertEqual(left.description, "attack ?")
        self.assertEqual(right.description, "attack 5")

    def test_distinct_enemies_keep_their_own_evidence(self):
        pixels = damaged_hud()
        pixels[790:821, 1360:1640] = pixels[990:1021, 1780:2060]
        debuff(pixels, 1470, 432)
        attack(pixels, 1890, 636, "5")
        left, right = detect_combat(pixels).enemy_intents
        self.assertEqual(left.description, "debuff")
        self.assertIsNone(left.damage)
        self.assertEqual(right.description, "attack 5")

    def test_ambiguous_owner_or_duplicate_marker_abstains(self):
        pixels = damaged_hud()
        pixels[850:881, 1780:2060] = pixels[990:1021, 1780:2060]
        attack(pixels, 1890, 510, "9")
        hints = detect_combat(pixels)
        self.assertEqual([i.description for i in hints.enemy_intents], ["unknown", "unknown"])
        pixels = damaged_hud()
        attack(pixels, 1890, 510, "9")
        attack(pixels, 1890, 650, "4")
        self.assertEqual(detect_combat(pixels).enemy_intents[0].description, "unknown")
