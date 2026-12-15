"""Small-vocabulary English title reader anchored to a visible cost badge."""

from functools import lru_cache

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from .numbers import spans


# Similar shapes can beat an absolute score threshold, especially for short
# titles. Include competitors without ever returning an unsupported name.
_LOOKALIKES = ("Dash", "Rush", "Base", "Bane", "Clash", "Stripe", "Strike?", "Wound", "Dazed")


def _normalize(mask: np.ndarray) -> np.ndarray:
    image = Image.fromarray(mask.astype(np.uint8) * 255)
    image = image.resize((60, 16), Image.Resampling.BILINEAR).filter(ImageFilter.GaussianBlur(0.8))
    # Normalize contrast so shared blank space between tilted words doesn't
    # count as evidence for matching letters.
    pixels = np.asarray(image, dtype=np.float32)[1:-1, 1:-1]
    centered = pixels - pixels.mean()
    return centered / max(float(np.linalg.norm(centered)), 1e-6)


def _render(title, font, stroke):
    image = Image.new("L", (300, 130))
    ImageDraw.Draw(image).text((150, 65), title, 255, font, anchor="mm", stroke_width=stroke)
    for angle in range(-10, 11, 2):
        mask = np.asarray(image.rotate(angle, Image.Resampling.BILINEAR)) > 100
        y, x = np.nonzero(mask)
        yield _normalize(mask[y.min():y.max() + 1, x.min():x.max() + 1])


@lru_cache(maxsize=2)
def _templates(names: tuple[str, ...]) -> np.ndarray:
    fonts = [ImageFont.load_default(36)]
    # Different serif weights handle thin strokes lost when downsampling.
    for filename, size in (("cambria.ttc", 36), ("georgiab.ttf", 32)):
        try:
            fonts.append(ImageFont.truetype(filename, size))
        except OSError:
            continue  # Keep the portable Pillow font when a system font is absent.
    return np.array([
        [mask for font in fonts for stroke in (0, 1) for mask in _render(name, font, stroke)]
        for name in names
    ])


def _match(mask: np.ndarray, titles: tuple[str, ...], upgraded: bool) -> str | None:
    names = tuple(dict.fromkeys(titles + _LOOKALIKES))
    scores = (_templates(names) * _normalize(mask)).sum(axis=(2, 3)).max(axis=1)
    best, second = (-scores).argsort()[:2]
    name = names[best]
    if name not in titles or name.endswith("+") != upgraded:
        return None
    if scores[best] < 0.70 or scores[best] - scores[second] < 0.05:
        return None
    return name


def read_title(bgr: np.ndarray, center: tuple[int, int], titles: tuple[str, ...]) -> str | None:
    """Match one complete centered title. Neither cost nor slot is an input."""
    if not titles:
        return None
    x, y = center
    scale = len(bgr) / 1440
    crop = bgr[
        y - round(25 * scale):y + round(65 * scale),
        x + round(72 * scale):x + round(213 * scale),
    ]
    blue, green, red = crop.transpose(2, 0, 1)
    normal = (red > 190) & (green > 180) & (blue > 155) & (red >= green) & (green > blue)
    upgraded = (green > 185) & (red < 170) & (blue < 160)
    ink = normal | upgraded
    candidates = []
    for top, bottom in spans(ink.any(axis=1)):
        if top == 0 or bottom == len(ink) or not 15 * scale <= bottom - top <= 35 * scale:
            continue
        columns = spans(ink[top:bottom].any(axis=0))
        left, right = columns[0][0], columns[-1][1]
        if not 48 * scale <= right - left <= 115 * scale:
            continue
        if abs(left + right - ink.shape[1]) > 15 * scale:
            continue
        if any(start - end > 8 * scale for (_, end), (start, _) in zip(columns, columns[1:])):
            continue
        mask = ink[top:bottom, left:right]
        green_ratio = upgraded[top:bottom, left:right].sum() / mask.sum()
        if 0.05 < green_ratio < 0.95:
            return None
        candidates.append((mask, green_ratio >= 0.95))
    if len(candidates) != 1:
        return None
    mask, is_upgrade = candidates[0]
    return _match(mask, titles, is_upgrade)
