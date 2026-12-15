import unittest

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from src.vision.opener import read_offers


TITLES = ("Lead Paperweight", "Precise Scissors", "Silver Crucible")


def offers(names=TITLES, *, x=736, spacing=128, color=(255, 202, 64)):
    image = Image.new("RGB", (2560, 1440))
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default(32)
    for i, name in enumerate(names):
        draw.text((x, 1031 + spacing * i), name, color, font, anchor="lt")
    return np.array(image)[:, :, ::-1]


class OpenerTests(unittest.TestCase):
    def test_order_comes_from_pixels(self):
        swapped = (TITLES[2], TITLES[1], TITLES[0])
        for order in (TITLES, swapped):
            with self.subTest(order=order):
                pixels = offers(order)
                pixels.flags.writeable = False
                self.assertEqual(read_offers(pixels, TITLES), order)

    def test_unknown_duplicate_or_incomplete_abstains(self):
        for middle in (
            "Precise Scepters", "Precise Scissars", "Precise Scissers",
            "Precise ScissOrs", "Precise Scissor", "", TITLES[0],
        ):
            with self.subTest(middle=middle):
                self.assertIsNone(read_offers(offers((TITLES[0], middle, TITLES[2])), TITLES))
        pixels = offers()
        pixels[1150:1190, 846:862] = 0  # Cover the capital S in Scissors.
        self.assertIsNone(read_offers(pixels, TITLES))

    def test_wrong_color_layout_or_size_abstains(self):
        self.assertIsNone(read_offers(offers(color=(255, 255, 255)), TITLES))
        self.assertIsNone(read_offers(offers(x=780), TITLES))
        self.assertIsNone(read_offers(offers(spacing=100), TITLES))
        self.assertIsNone(read_offers(offers()[:, :2100], TITLES))
        self.assertIsNone(read_offers(offers()[::3, ::3], TITLES))
        self.assertIsNone(read_offers(offers(()), TITLES))

    def test_requires_three_distinct_candidates(self):
        pixels = offers()
        for names in ((), TITLES[:2], TITLES + ("Another Offer",), (TITLES[0],) * 3):
            with self.subTest(names=names):
                self.assertIsNone(read_offers(pixels, names))
