"""Visible enemy intent markers, not a prediction of the turn's outcome."""

from dataclasses import dataclass

import numpy as np

from .numbers import read_damage, spans


Box = tuple[int, int, int, int]  # image-local, exclusive right and bottom


@dataclass(frozen=True)
class IntentHint:
    attack_box: Box | None = None
    damage: int | None = None
    debuff_box: Box | None = None

    @property
    def description(self) -> str:
        parts = []
        if self.attack_box is not None:
            parts.append(f"attack {self.damage if self.damage is not None else '?'}")
        if self.debuff_box is not None:
            parts.append("debuff")
        return " + ".join(parts) or "unknown"


def _shape(mask: np.ndarray) -> str | None:
    height, width = mask.shape
    density = mask.mean()
    # The attack marker has a broad diagonal and a short crossing stroke.
    rows, cols = np.nonzero(mask)
    x, y = cols / width, rows / height
    if 0.14 <= density <= 0.36 and (np.abs(x - y) < 0.16).mean() > 0.62:
        if ((x - y > 0.25) & (x > 0.70)).any() and ((y - x > 0.25) & (y > 0.70)).any():
            return "attack"
    # The debuff outline is hollow, widening at the shoulders and tapering below.
    if not 0.09 <= density <= 0.25 or mask[:height // 4].sum(axis=1).max() < width * 0.4:
        return None
    if mask[height // 3:height * 2 // 3, width * 2 // 5:width * 3 // 5].any():
        return None
    upper = x[y < 0.35]
    shoulders = x[(y > 0.4) & (y < 0.7)]
    tip = x[y > 0.88]
    if (
        upper.min() > 0.08 and upper.max() < 0.92 and np.ptp(upper) > 0.35
        and np.ptp(shoulders) > 0.85 and tip.min() > 0.17 and tip.max() < 0.83
    ):
        return "debuff"
    return None


def _markers(bgr: np.ndarray, area: Box):
    height = len(bgr)
    left, top, right, bottom = area
    blue, green, red = bgr[top:bottom, left:right].transpose(2, 0, 1)
    mask = (red > 156) & (green < 135) & (blue < 135)
    # Split rows first, then separate neighboring icons even when they bob
    # at slightly different heights. Trim each to its own vertical extent.
    for y0, y1 in spans(mask.any(axis=1)):
        if not height * 0.029 <= y1 - y0 <= height * 0.065:
            continue
        for x0, x1 in spans(mask[y0:y1].any(axis=0)):
            if not height * 0.026 <= x1 - x0 <= height * 0.05:
                continue
            rows = spans(mask[y0:y1, x0:x1].any(axis=1))
            if len(rows) != 1:
                continue
            start, end = rows[0]
            if not height * 0.029 <= end - start <= height * 0.05:
                continue
            if not 0.72 <= (x1 - x0) / (end - start) <= 1.14:
                continue
            kind = _shape(mask[y0 + start:y0 + end, x0:x1])
            if kind:
                yield kind, (left + x0, top + y0 + start, left + x1, top + y0 + end)


def _damage(bgr: np.ndarray, box: Box) -> int | None:
    # Damage sits at the lower left of the attack icon, not at the bar center.
    height, width = bgr.shape[:2]
    x = box[0] - round(height * 0.003)
    y = box[3] - round(height * 0.001)
    dx, dy = round(height * 0.032), round(height * 0.013)
    if x < dx or x + dx > width or y < dy or y + dy > height:
        return None
    return read_damage(bgr[y - dy:y + dy, x - dx:x + dx])


def detect_intents(bgr: np.ndarray, enemy_bars: tuple[Box, ...]) -> tuple[IntentHint, ...]:
    height, width = bgr.shape[:2]
    areas = []
    for left, top, right, _ in enemy_bars:
        x = (left + right) // 2
        radius = round(height * 0.075)
        areas.append((
            max(0, x - radius), max(round(height * 0.1), top - round(height * 0.5)),
            min(width, x + radius), top - round(height * 0.11),
        ))

    intents = []
    for area in areas:
        found = {}
        for kind, box in _markers(bgr, area):
            x, y = (box[0] + box[2]) // 2, (box[1] + box[3]) // 2
            owners = sum(l <= x < r and t <= y < b for l, t, r, b in areas)
            if owners != 1 or kind in found:
                found.clear()
                break
            found[kind] = box
        attack, debuff = found.get("attack"), found.get("debuff")
        if attack and debuff and abs(attack[1] - debuff[1]) > height * 0.02:
            intents.append(IntentHint())
            continue
        damage = _damage(bgr, attack) if attack else None
        intents.append(IntentHint(attack, damage, debuff))
    return tuple(intents)
