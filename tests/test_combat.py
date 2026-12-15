import unittest

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from src.vision.combat import annotate, detect_combat
from src.vision.numbers import read_fraction, spans


def hud():
    pixels = np.zeros((720, 1280, 3), dtype=np.uint8)
    pixels[560:630, 75:140] = (30, 90, 210)
    pixels[570:620, 1080:1200] = (76, 65, 40)
    pixels[580:590, 1100:1160] = (200, 240, 250)
    return pixels


def bar(pixels, x, y, *, text=True):
    pixels[y:y + 4, x:x + 50] = (60, 54, 240)
    pixels[y:y + 4, x + 100:x + 150] = (60, 54, 240)
    if text:
        pixels[y - 4:y + 8, x + 57:x + 92:4] = (224, 246, 255)


def draw_number(pixels, center, value, font_size=32):
    image = Image.new("L", (240, 80))
    ImageDraw.Draw(image).text((5, 5), value, font=ImageFont.load_default(font_size), fill=255)
    mask = np.asarray(image.crop(image.getbbox())) > 120
    height, width = mask.shape
    x, y = center[0] - width // 2, center[1] - height // 2
    pixels[y:y + height, x:x + width][mask] = (226, 246, 255)


def damaged_hud():
    pixels = hud().repeat(2, 0).repeat(2, 1)
    for x, hp in [(640, "17/80"), (1920, "0/39")]:
        pixels[996:1017, x - 140:x + 140] = (38, 41, 20)
        pixels[999:1014, x - 140:x + 140] = (21, 24, 12)
        if x == 640:
            pixels[1000:1012, x - 140:x - 81] = (62, 55, 241)
        pixels[990:1020, x - 55:x + 55] = (0, 0, 144)
        draw_number(pixels, (x, 1006), hp)
    draw_number(pixels, (216, 1188), "0/3", 48)
    return pixels


def cost(pixels, x, y, value):
    pixels[y - 30:y + 30, x - 30:x + 30] = (40, 53, 215)
    draw_number(pixels, (x, y), value, 34)


class NumberTests(unittest.TestCase):
    def test_digits_and_three_digit_values(self):
        for value in ["1/2", "3/4", "5/6", "7/8", "9/10", "123/456"]:
            with self.subTest(value=value):
                crop = np.zeros((40, 170, 3), dtype=np.uint8)
                draw_number(crop, (85, 20), value)
                self.assertEqual(read_fraction(crop), tuple(map(int, value.split("/"))))

    def test_reject_invalid_or_incomplete_values(self):
        for value in ["12", "1/0", "00/3", "2/03", "3//4", "3/4/", "12/"]:
            with self.subTest(value=value):
                crop = np.zeros((40, 170, 3), dtype=np.uint8)
                draw_number(crop, (85, 20), value)
                self.assertIsNone(read_fraction(crop))

    def test_hidden_digit_must_not_change_a_fraction(self):
        crop = np.zeros((40, 170, 3), dtype=np.uint8)
        draw_number(crop, (85, 20), "80/80")
        self.assertEqual(read_fraction(crop), (80, 80))
        columns = spans(crop.any(axis=(0, 2)))
        self.assertEqual(len(columns), 5)
        self.assertIsNone(read_fraction(crop[:, columns[0][0] + 2:]))
        for start, end in columns:
            with self.subTest(start=start):
                covered = crop.copy()
                covered[:, start:end] = 0
                self.assertIsNone(read_fraction(covered))


class CombatTests(unittest.TestCase):
    def test_read_visible_slots_without_filling_in_missing_labels(self):
        pixels = damaged_hud()
        for x, label in [(650, "1"), (900, None), (1150, "3"), (1400, "5")]:
            cost(pixels, x, 1200, "2")
            if label:
                draw_number(pixels, (x + 142, 1140), label, 42)
        hints = detect_combat(pixels)
        self.assertEqual([c.value for c in hints.costs], [2, 2, 2, 2])
        self.assertEqual([c.slot for c in hints.costs], [1, None, 3, 5])

    def test_conflicting_slots_and_missing_labels_are_not_keys(self):
        for labels in [("2", "1"), ("1", "1"), ("0", "X"), (None, None), (None, "1")]:
            with self.subTest(labels=labels):
                pixels = damaged_hud()
                for x, label in zip((820, 1060), labels, strict=True):
                    cost(pixels, x, 1210, "1")
                    if label:
                        draw_number(pixels, (x + 137, 1160), label, 42)
                self.assertEqual([c.slot for c in detect_combat(pixels).costs], [None, None])

    def test_adjacent_badge_cannot_be_a_slot_label(self):
        pixels = damaged_hud()
        cost(pixels, 720, 1250, "2")
        cost(pixels, 861, 1190, "4")
        cards = detect_combat(pixels).costs
        self.assertEqual([(c.slot, c.value) for c in cards], [(None, 2), (None, 4)])

    def test_cost_candidates_in_order_preserve_duplicates_and_unknown(self):
        pixels = damaged_hud()
        markers = [(650, 1270, "0"), (902, 1210, "X"), (1120, 1160, "3"), (1320, 1190, "3")]
        for x, y, value in markers:
            cost(pixels, x, y, value)
        draw_number(pixels, (1620, 1220), "2")  # No red badge.
        cost(pixels, 1120, 500, "7")  # Outside hand.
        hints = detect_combat(pixels)
        self.assertEqual([item.value for item in hints.costs], [0, None, 3, 3])
        for item, (x, y, _) in zip(hints.costs, markers, strict=True):
            self.assertAlmostEqual(item.center[0], x, delta=2)
            self.assertAlmostEqual(item.center[1], y, delta=2)

    def test_missing_costs_do_not_imply_an_empty_hand(self):
        pixels = damaged_hud()
        pixels[1180:1240, 600:660] = (40, 53, 215)
        self.assertEqual(detect_combat(pixels).costs, ())

    def test_depleted_bar_and_empty_bar_with_visible_numbers(self):
        hints = detect_combat(damaged_hud())
        self.assertIsNotNone(hints)
        self.assertEqual(hints.player_hp, (17, 80))
        self.assertEqual(hints.enemy_hp, ((0, 39),))
        self.assertEqual(hints.energy, (0, 3))

    def test_irregular_track_and_fill_are_one_bar(self):
        pixels = damaged_hud()
        pixels[996, 695:715] = 0
        pixels[1000:1012, 500:585] = (62, 55, 241)
        pixels[1000:1012, 695:780] = (62, 55, 241)
        hints = detect_combat(pixels)
        self.assertEqual(hints.player_bar, (500, 996, 780, 1017))
        self.assertEqual(hints.player_hp, (17, 80))

    def test_keep_unknown_enemy_in_order_and_allow_excess_energy(self):
        pixels = damaged_hud()
        pixels[796:827, 1360:1640] = pixels[990:1021, 1780:2060]
        pixels[796:827, 1445:1555] = 0
        draw_number(pixels, (1500, 812), "90/80")
        pixels[1150:1220, 155:275] = (30, 90, 210)
        draw_number(pixels, (216, 1188), "6/3", 48)
        hints = detect_combat(pixels)
        self.assertEqual(len(hints.enemy_bars), 2)
        self.assertEqual(hints.enemy_hp, (None, (0, 39)))
        self.assertEqual(hints.energy, (6, 3))

    def test_missing_number_and_covered_controls(self):
        pixels = damaged_hud()
        pixels[990:1020, 1865:1975] = 0
        self.assertIsNone(detect_combat(pixels))
        pixels = damaged_hud()
        pixels[1090:, 2100:] = 0
        self.assertIsNone(detect_combat(pixels))

    def test_unreadable_numbers_are_not_zero(self):
        pixels = hud()
        bar(pixels, 240, 500)
        bar(pixels, 900, 500)
        hints = detect_combat(pixels)
        self.assertIsNone(hints.player_hp)
        self.assertEqual(hints.enemy_hp, (None,))
        self.assertIsNone(hints.energy)

    def test_visible_candidates_are_ordered_left_to_right(self):
        image = hud()
        bar(image, 245, 500)
        bar(image, 1010, 430)
        bar(image, 680, 500)
        hints = detect_combat(image)
        self.assertEqual(hints.player_bar, (245, 500, 395, 504))
        self.assertEqual(hints.enemy_bars, ((680, 500, 830, 504), (1010, 430, 1160, 434)))

    def test_separate_bars_can_share_a_horizontal_center(self):
        image = hud()
        bar(image, 245, 500)
        bar(image, 760, 450)
        bar(image, 760, 320)
        bar(image, 1010, 430)
        hints = detect_combat(image)
        self.assertEqual(
            hints.enemy_bars,
            ((760, 320, 910, 324), (760, 450, 910, 454), (1010, 430, 1160, 434)),
        )

    def test_scaled_layout_preserves_pixel_coordinates(self):
        image = hud()
        bar(image, 245, 500)
        bar(image, 880, 501)
        large = image.repeat(2, 0).repeat(2, 1)
        self.assertEqual(detect_combat(large).enemy_bars, ((1760, 1002, 2060, 1010),))
        self.assertIsNone(detect_combat(image[:, :1120]))

    def test_missing_evidence_returns_unknown(self):
        image = hud()
        self.assertIsNone(detect_combat(image))
        bar(image, 245, 500)
        bar(image, 880, 500, text=False)
        self.assertIsNone(detect_combat(image))
        bar(image, 880, 500)
        for left, right in [(0, 150), (1080, 1280), (240, 400)]:
            with self.subTest(left=left):
                hidden = image.copy()
                hidden[:, left:right] = 0
                self.assertIsNone(detect_combat(hidden))
        bar(image, 25, 450)
        self.assertIsNone(detect_combat(image))

    def test_annotation_does_not_modify_input(self):
        pixels = hud()
        bar(pixels, 240, 500)
        bar(pixels, 900, 500)
        image = Image.fromarray(pixels[:, :, ::-1])
        before = image.tobytes()
        result = annotate(image, detect_combat(pixels))
        self.assertEqual(image.tobytes(), before)
        self.assertEqual(result.getpixel((900, 500)), (255, 202, 40))
        self.assertEqual(result.getpixel((240, 500)), (41, 238, 247))
        digits = (950, 492, 1000, 513)
        self.assertEqual(result.crop(digits).tobytes(), image.crop(digits).tobytes())
