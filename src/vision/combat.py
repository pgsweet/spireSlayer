"""Experimental Ironclad HUD landmarks. These are never action permissions."""

from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .hand import CostHint, detect_costs
from .intent import Box, IntentHint, detect_intents
from .numbers import Fraction, read_fraction, spans


@dataclass(frozen=True)
class CombatHints:
    player_bar: Box
    enemy_bars: tuple[Box, ...]
    player_hp: Fraction | None
    enemy_hp: tuple[Fraction | None, ...]  # Same left-to-right order as enemy_bars.
    energy: Fraction | None
    costs: tuple[CostHint, ...]
    enemy_intents: tuple[IntentHint, ...]  # Same order as enemy_bars.


def _has_controls(bgr: np.ndarray) -> bool:
    height, width = bgr.shape[:2]
    # The red/orange energy orb and the blue button with light lettering.
    y = slice(round(height * 0.77), round(height * 0.88))
    orb = bgr[y, round(width * 0.05):round(width * 0.12)]
    blue, green, red = orb.transpose(2, 0, 1)
    if ((red > 160) & (green < 150) & (blue < 85)).mean() < 0.3:
        return False
    button = bgr[
        round(height * 0.79):round(height * 0.86),
        round(width * 0.84):round(width * 0.94),
    ]
    blue, green, red = button.transpose(2, 0, 1)
    surface = (red < 70) & (green > 50) & (green < 94) & (blue > 65) & (blue < 105)
    letters = (red > 230) & (green > 211) & (blue > 170)
    return surface.mean() > 0.25 and letters.mean() > 0.025


def _paired_strips(mask: np.ndarray, text: np.ndarray, top: int, height: int, min_rows: float):
    width = mask.shape[1]
    # Use outer edges: the text gap can be uneven, and bars can overlap in Y.
    groups = []
    latest = {}
    for y in np.flatnonzero(mask.sum(axis=1) >= width * 0.035):
        strips = [
            (x0, x1) for x0, x1 in spans(mask[y])
            if width * 0.015 <= x1 - x0 <= width * 0.08
        ]
        for (left, gap_start), (gap_end, right) in zip(strips, strips[1:]):
            if not width * 0.018 <= gap_end - gap_start <= width * 0.06:
                continue
            if abs((gap_start - left) - (right - gap_end)) > width * 0.012:
                continue
            if text[y, gap_start:gap_end].mean() < 0.05:
                continue
            center = (left + right) // 2
            key = next((k for k in latest if abs(k - center) <= width * 0.003), center)
            # Start a new bar only beyond the height of a single track. Broken
            # rows closer together still fail the continuity check below.
            if key not in latest or y - latest[key][-1][0] > height * 0.02:
                latest[key] = []
                groups.append(latest[key])
            latest[key].append((int(y), left, right))

    for rows in groups:
        y0, y1 = rows[0][0], rows[-1][0] + 1
        if min_rows <= y1 - y0 <= height * 0.012 and len(rows) == y1 - y0:
            yield min(r[1] for r in rows), top + y0, max(r[2] for r in rows), top + y1


def _health_bars(bgr: np.ndarray):
    height, width = bgr.shape[:2]
    top = round(height * 0.30)
    blue, green, red = bgr[top:round(height * 0.75)].transpose(2, 0, 1)
    text = (red > 230) & (green > 215) & (blue > 180)
    # The upper and lower rims persist when the red fill recedes. Test their
    # intersection against text halfway between them, even at one-pixel scale.
    rim = (
        (red < 42) & (green >= 26) & (green < 65) & (blue >= 22) & (blue < 65)
        & (green >= red + 10) & (blue >= red + 6)
    )
    offset = round(height / 80)
    paired = rim[:-offset] & rim[offset:]
    mid = offset // 2
    tracks = [
        (left, y, right, bottom + offset)
        for left, y, right, bottom in _paired_strips(paired, text[mid:], top, height, min_rows=1)
    ]
    yield from tracks

    # Retain the high-HP fallback without counting a visible track twice.
    fill = (red > 220) & (green > 35) & (green < 80) & (blue > 40) & (blue < 88)
    for box in _paired_strips(fill, text, top, height, min_rows=height * 0.002):
        x = (box[0] + box[2]) // 2
        y = (box[1] + box[3]) // 2
        if not any(left <= x < right and top <= y < bottom for left, top, right, bottom in tracks):
            yield box


def _read_hp(bgr: np.ndarray, box: Box) -> Fraction | None:
    height, width = bgr.shape[:2]
    left, top, right, bottom = box
    x, y = (left + right) // 2, (top + bottom) // 2
    dx, dy = min((right - left) // 2, round(width * 0.032)), round(height * 0.014)
    hp = read_fraction(bgr[y - dy:y + dy, x - dx:x + dx])
    return hp if hp is not None and hp[0] <= hp[1] else None


def detect_combat(bgr: np.ndarray, *, titles: tuple[str, ...] = ()) -> CombatHints | None:
    """Return HUD hints on a 16:9 layout, optionally matching known titles."""
    height, width = bgr.shape[:2]
    if height < 720 or abs(width - height * 16 / 9) > 1 or not _has_controls(bgr):
        return None
    bars = list(_health_bars(bgr))
    player = [box for box in bars if box[2] <= width / 2]
    enemies = tuple(sorted(box for box in bars if box[0] >= width / 2))
    if len(player) != 1 or not enemies or len(bars) != len(enemies) + 1:
        return None
    energy = read_fraction(bgr[
        round(height * 0.804):round(height * 0.846),
        round(width * 0.059):round(width * 0.110),
    ])
    return CombatHints(
        player_bar=player[0],
        enemy_bars=enemies,
        player_hp=_read_hp(bgr, player[0]),
        enemy_hp=tuple(_read_hp(bgr, box) for box in enemies),
        energy=energy,
        costs=detect_costs(bgr, titles=titles),
        enemy_intents=detect_intents(bgr, enemies),
    )


def format_fraction(value: Fraction | None) -> str:
    return "unknown" if value is None else f"{value[0]}/{value[1]}"


def annotate(image: Image.Image, hints: CombatHints | None) -> Image.Image:
    result = image.copy()
    draw = ImageDraw.Draw(result)
    size = max(14, image.height // 60)
    font = ImageFont.load_default(size=size)
    if hints is None:
        draw.text((15, 15), "Unknown", font=font, fill="white", stroke_fill="black", stroke_width=2)
        return result
    for index, (x, y, right, bottom) in enumerate((hints.player_bar, *hints.enemy_bars)):
        if index:
            label = f"Enemy {index} HP {format_fraction(hints.enemy_hp[index - 1])}"
        else:
            label = f"Player HP {format_fraction(hints.player_hp)}"
        color = "#ffca28" if index else "#29eef7"
        # Leave the HP digits visible for comparison with the unmarked capture.
        draw.rectangle((x, y - size, right - 1, bottom - 1 + size), outline=color, width=2)
        draw.text(
            (x, y - size * 3), label, font=font, fill=color, stroke_fill="black", stroke_width=2
        )
    draw.text(
        (round(image.width * 0.05), round(image.height * 0.74)),
        f"Energy {format_fraction(hints.energy)}", font=font, fill="#29eef7",
        stroke_fill="black", stroke_width=2,
    )
    for index, intent in enumerate(hints.enemy_intents, 1):
        boxes = [box for box in (intent.attack_box, intent.debuff_box) if box]
        if not boxes:
            continue
        x = min(box[0] for box in boxes) - size * 2
        y = min(box[1] for box in boxes) - size // 2
        right = max(box[2] for box in boxes) + size // 2
        bottom = max(box[3] for box in boxes) + size
        draw.rectangle((x, y, right, bottom), outline="#ffca28", width=2)
        draw.text(
            (x, y - size * 2), f"Enemy {index}: {intent.description}", font=font,
            fill="#ffca28", stroke_fill="black", stroke_width=2,
        )
    for hint in hints.costs:
        x, y = hint.center
        radius = round(image.height * 0.022)
        color = "#a1ff83"
        draw.ellipse((x - radius, y - radius, x + radius, y + radius), outline=color, width=2)
        label = "?" if hint.value is None else str(hint.value)
        if hint.title:
            label = f"{hint.title} ({label})"
        if hint.slot is not None:
            label = f"#{hint.slot}: {label}"
        draw.text(
            (x, y - radius - size), label,
            anchor="mm", font=font, fill=color, stroke_fill="black", stroke_width=2,
        )
    return result
