"""Read light HUD digits using Pillow's bundled font, without external OCR."""

from functools import cache
import re

import numpy as np
from PIL import Image, ImageDraw, ImageFont


Fraction = tuple[int, int]
_SYMBOLS = "0123456789/"


def spans(mask: np.ndarray) -> list[tuple[int, int]]:
    """Contiguous true intervals with exclusive ends."""
    edges = np.flatnonzero(np.diff(mask.astype(np.int8), prepend=0, append=0))
    return [(int(start), int(end)) for start, end in edges.reshape(-1, 2)]


def light_ink(bgr: np.ndarray) -> np.ndarray:
    blue, green, red = bgr.transpose(2, 0, 1)
    return (red > 165) & (green > 130) & (blue > 150)


def _normalize(mask: np.ndarray) -> np.ndarray:
    image = Image.fromarray(mask.astype(np.uint8) * 255)
    resized = image.resize((16, 24), Image.Resampling.BILINEAR)
    return np.asarray(resized, dtype=np.float32) / 255


def _glyphs(stroke: int):
    font = ImageFont.load_default(48)
    glyphs = []
    for symbol in _SYMBOLS:
        image = Image.new("L", (80, 80))
        ImageDraw.Draw(image).text((5, 5), symbol, 255, font, stroke_width=stroke)
        glyphs.append(image)
    # The HUD's 1 has a horizontal foot absent from the default font.
    one = glyphs[1].copy()
    left, _, right, bottom = one.getbbox()
    ImageDraw.Draw(one).rectangle((left, bottom - 4 - stroke, right + 4, bottom - 1), 255)
    return glyphs, one


def _template(glyph: Image.Image, angle: int) -> np.ndarray:
    mask = np.asarray(glyph.rotate(angle, Image.Resampling.BILINEAR)) > 110
    return _normalize(mask[mask.any(axis=1)][:, mask.any(axis=0)])


@cache
def _templates(tilted: bool) -> np.ndarray:
    samples = []
    for stroke in (0, 1):
        glyphs, one = _glyphs(stroke)
        for angle in ((-12, -6, 0, 6, 12) if tilted else (0,)):
            row = [_template(glyph, angle) for glyph in glyphs]
            samples.append(row)
            alternate = row.copy()
            alternate[1] = _template(one, angle)
            samples.append(alternate)
    return np.asarray(samples)


def _read_symbol(mask: np.ndarray, *, tilted: bool = False) -> str | None:
    height, width = mask.shape
    if height < 9 or not 0.30 <= width / height <= 0.95:
        return None
    # Take each symbol's best match and require a clear lead over the runner-up.
    errors = np.abs(_templates(tilted) - _normalize(mask)).mean(axis=(2, 3)).min(axis=0)
    best, second = errors.argsort()[:2]
    if errors[best] > 0.24 or errors[second] - errors[best] < 0.025:
        return None
    return _SYMBOLS[best]


def read_card_digit(ink: np.ndarray) -> int | None:
    """Read one tilted cost or slot digit, rejecting clipped or split ink."""
    rows, columns = spans(ink.any(axis=1)), spans(ink.any(axis=0))
    if len(rows) != 1 or len(columns) != 1:
        return None
    (top, bottom), (left, right) = rows[0], columns[0]
    if top == 0 or left == 0 or bottom == ink.shape[0] or right == ink.shape[1]:
        return None
    symbol = _read_symbol(ink[top:bottom, left:right], tilted=True)
    return int(symbol) if symbol is not None and symbol.isdigit() else None


def _read_line(ink: np.ndarray, min_symbols: int, max_symbols: int) -> str | None:
    columns = spans(ink.any(axis=0))
    if not min_symbols <= len(columns) <= max_symbols or len(spans(ink.any(axis=1))) != 1:
        return None
    if ink[[0, -1]].any() or ink[:, [0, -1]].any():
        return None
    # A missing digit may leave valid syntax but a wide gap or shifted center.
    for (_, end), (start, _) in zip(columns, columns[1:]):
        if start - end > len(ink) * 0.30:
            return None
    left_margin = columns[0][0]
    right_margin = ink.shape[1] - columns[-1][1]
    if abs(left_margin - right_margin) > len(ink) * 0.25:
        return None
    symbols = []
    for start, end in columns:
        glyph = ink[:, start:end]
        rows = spans(glyph.any(axis=1))
        if len(rows) != 1:
            return None
        top, bottom = rows[0]
        if bottom - top < len(ink) * 0.40:
            return None
        symbol = _read_symbol(glyph[top:bottom])
        if symbol is None:
            return None
        symbols.append(symbol)

    return "".join(symbols)


def read_damage(crop: np.ndarray) -> int | None:
    """Read one or two bright digits. Multi-hit expressions are unsupported."""
    blue, green, red = crop.transpose(2, 0, 1)
    ink = (red > 190) & (green > 190) & (blue > 160)
    if ink.any(axis=1).sum() > len(ink) * 0.80:
        return None
    value = _read_line(ink, 1, 2)
    if value is None or not re.fullmatch(r"0|[1-9][0-9]?", value):
        return None
    # A dim separator or suffix can vanish at the bright threshold. Require
    # one light-ink span per bright digit, without reclassifying softer edges.
    columns = spans(light_ink(crop).any(axis=0))
    if len(columns) != len(value) or any(not ink[:, start:end].any() for start, end in columns):
        return None
    return int(value)


def read_fraction(crop: np.ndarray) -> Fraction | None:
    """Read a centered current/maximum value from a bounded BGR crop."""
    value = _read_line(light_ink(crop), 3, 7)
    if value is None or not re.fullmatch(r"(0|[1-9][0-9]{0,2})/[1-9][0-9]{0,2}", value):
        return None
    current, maximum = map(int, value.split("/"))
    return current, maximum
