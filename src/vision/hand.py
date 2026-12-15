"""Candidate hand entries anchored on visible cost markers."""

from dataclasses import dataclass, replace

import numpy as np

from .numbers import light_ink, read_card_digit, spans
from .titles import read_title


@dataclass(frozen=True)
class CostHint:
    center: tuple[int, int]
    value: int | None
    slot: int | None = None
    title: str | None = None


def _red_badge(bgr: np.ndarray) -> np.ndarray:
    blue, green, red = bgr.transpose(2, 0, 1)
    return (red >= 160) & (green < 137) & (blue < 83)


def _slot(bgr: np.ndarray, x: int, y: int) -> int | None:
    # Labels are above the title, to the right of the cost. The fan changes
    # their vertical offset. Ignore shorter rows from the title underneath.
    height = len(bgr)
    crop = bgr[
        y - round(height * 0.070):y - round(height * 0.011),
        x + round(height * 0.072):x + round(height * 0.126),
    ]
    ink = light_ink(crop)
    rows = [
        (a, b) for a, b in spans(ink.any(axis=1)) if 0.016 * height <= b - a <= 0.025 * height
    ]
    if len(rows) != 1:
        return None
    top, bottom = rows[0]
    if top == 0 or bottom == len(ink) or _red_badge(crop[top:bottom]).mean() > 0.25:
        return None
    value = read_card_digit(ink[top - 1:bottom + 1])
    return value if value else None  # Tenth-card labeling is unverified.


def detect_costs(bgr: np.ndarray, *, titles: tuple[str, ...] = ()) -> tuple[CostHint, ...]:
    """Find visible light digits surrounded by red in the Ironclad hand area."""
    height, width = bgr.shape[:2]
    left, top = round(width * 0.145), round(height * 0.75)
    band = bgr[top:, left:round(width * 0.84)]
    badge = _red_badge(band)
    ink = light_ink(band)
    # Require red on both sides of the digit, then check the surrounding area.
    d = round(height * 0.013)
    centers = ink[:, d:-d] & badge[:, :-2 * d] & badge[:, 2 * d:]
    radius = round(height * 0.02)
    half = round(height * 0.0115)
    costs = []
    for x0, x1 in spans(centers.any(axis=0)):
        if not height * 0.003 <= x1 - x0 <= height * 0.018:
            continue
        x = (x0 + x1) // 2 + d
        for y0, y1 in spans(centers[:, x0:x1].any(axis=1)):
            if not height * 0.012 <= y1 - y0 <= height * 0.022:
                continue
            y = (y0 + y1) // 2
            if not (radius <= x <= band.shape[1] - radius and radius <= y <= len(band) - radius):
                continue
            if badge[y - radius:y + radius, x - radius:x + radius].mean() < 0.55:
                continue
            value = read_card_digit(ink[y - half:y + half, x - half:x + half])
            center = (x + left, y + top)
            costs.append(CostHint(center, value, _slot(bgr, *center), read_title(bgr, center, titles)))
    # A missed badge can increase the offset, but visible slots cannot go
    # backwards or leave too few positions for the intervening cards.
    minimum = 1
    for card in costs:
        if card.slot is not None and card.slot < minimum:
            return tuple(replace(c, slot=None) for c in costs)
        minimum = (card.slot or minimum) + 1
    return tuple(costs)
