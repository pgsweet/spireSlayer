"""Read the three gold, two-word headings in the saved opening layout."""

from functools import cache
import re
from string import ascii_letters

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .numbers import spans
from .titles import _normalize


@cache
def _templates():
    fonts = [ImageFont.load_default(32)]
    for filename, size in (("cambria.ttc", 36), ("georgiab.ttf", 32)):
        try:
            fonts.append(ImageFont.truetype(filename, size))
        except OSError:
            continue
    return np.array([
        [sample for font in fonts for stroke in (0, 1) for sample in _render(c, font, stroke)]
        for c in ascii_letters
    ])


def _glyph(mask):
    y, x = np.nonzero(mask)
    return _normalize(mask[y.min():y.max() + 1, x.min():x.max() + 1])


def _render(letter, font, stroke):
    image = Image.new("L", (64, 64))
    ImageDraw.Draw(image).text((5, 5), letter, 255, font, stroke_width=stroke)
    for threshold in (115, 165):
        yield _glyph(np.asarray(image) > threshold)


def _read_row(crop, scale, titles):
    blue, green, red = crop.transpose(2, 0, 1)
    ink = (red > 165) & (green > 130) & (blue < 135) & (red > green)
    rows = spans(ink.any(axis=1))
    if len(rows) != 1:
        return None
    top, bottom = rows[0]
    columns = spans(ink.any(axis=0))
    left, right = columns[0][0], columns[-1][1]
    if not (6 * scale <= top <= 17 * scale and 10 * scale <= left <= 23 * scale):
        return None
    if bottom == len(ink) or not 20 * scale <= bottom - top <= 37 * scale:
        return None
    if not 185 * scale <= right - left <= 300 * scale:
        return None

    # Require separate letters and the word break, then check even the weakest
    # letter so a familiar prefix can't stand in for an obscured second word.
    gaps = [b - a for (_, a), (b, _) in zip(columns, columns[1:])]
    breaks = [i for i, gap in enumerate(gaps, 1) if gap >= 7 * scale]
    matches = []
    for title in titles:
        letters = title.replace(" ", "")
        if len(letters) != len(columns) or breaks != [title.index(" ")]:
            continue
        scores = []
        for letter, (start, end) in zip(letters, columns, strict=True):
            mask = ink[:, start:end]
            # Check x-height before normalizing away the size of e.g. o versus O.
            if letter in "acemnorsuvwxz" and not 13 * scale <= mask.any(axis=1).sum() <= 20 * scale:
                break
            glyph = _glyph(mask)
            correlations = (_templates() * glyph).sum(axis=(2, 3)).max(axis=1)
            score = correlations[ascii_letters.index(letter)]
            # Tight cropping removes the baseline that distinguishes P from p.
            rivals = correlations[:26] if letter.islower() else correlations[26:]
            if score < 0.60 or rivals.max() - score > 0.18:
                break
            scores.append(score)
        if len(scores) == len(letters) and np.mean(scores) >= 0.76:
            matches.append(title)
    return matches[0] if len(matches) == 1 else None


def read_offers(bgr: np.ndarray, titles: tuple[str, ...]) -> tuple[str, ...] | None:
    """Return all three distinct offers top to bottom, or abstain as a unit."""
    height, width = bgr.shape[:2]
    if height < 720 or width != round(height * 16 / 9):
        return None
    if len(titles) != 3 or len(set(titles)) != 3:
        return None
    if any(not re.fullmatch(r"[A-Za-z]+ [A-Za-z]+", t) for t in titles):
        return None

    scale = height / 1440
    offers = []
    for y in (1020, 1148, 1276):
        crop = bgr[round(y * scale):round((y + 50) * scale),
                   round(720 * scale):round(1100 * scale)]
        title = _read_row(crop, scale, titles)
        if title is None or title in offers:
            return None
        offers.append(title)
    return tuple(offers)
