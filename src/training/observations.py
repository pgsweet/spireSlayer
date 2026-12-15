"""Encode one decoded --json record, using only visible combat readings.

Layout: player HP and energy (known, current, maximum), then left-to-right
enemy rows (present, HP triple, attack seen, debuff seen, damage known, damage)
and card rows (present, cost known, cost, one-hot title in TITLES order).
All-zero title bits mean unreadable; all-zero rows are padding. A zero marker
bit means not seen, not that the enemy cannot perform that action.
To keep typical HUD values from saturating the policy's tanh layer, encode
HP in hundreds and energy, displayed damage and cost in tens. Never clip.
"""

import numpy as np

from src.knowledge.cards import TITLES


# Storage bounds, not inferred game rules: room for a group and a ten-card hand.
MAX_ENEMIES = 5
MAX_CARDS = 10
_CARD_START = 6 + MAX_ENEMIES * 8
OBSERVATION_SIZE = _CARD_START + MAX_CARDS * (3 + len(TITLES))


def _field(obj, key):
    if not isinstance(obj, dict) or key not in obj:
        raise ValueError(f"Missing field: {key}")
    return obj[key]


def _entries(combat, key, limit):
    entries = _field(combat, key)
    if not isinstance(entries, list) or len(entries) > limit:
        raise ValueError(f"{key} must be a list of at most {limit} entries")
    return entries


def _number(value, limit):
    # Match the digit widths in vision.numbers, excluding JSON booleans.
    if type(value) is not int or not 0 <= value <= limit:
        raise ValueError(f"Expected a displayed integer from 0 to {limit}")
    return value


def _reading(value, limit):
    return (0, 0) if value is None else (1, _number(value, limit) / 10)


def _fraction(value, *, energy=False):
    if value is None:
        return 0, 0, 0
    if not isinstance(value, list) or len(value) != 2:
        raise ValueError("Expected [current, maximum] or null")
    current, maximum = (_number(n, 999) for n in value)
    if not maximum or (not energy and current > maximum):
        raise ValueError("Invalid HP or energy reading")
    scale = 10 if energy else 100
    return 1, current / scale, maximum / scale


def encode_observation(record: dict) -> np.ndarray:
    """Return a fresh flat float32 vector or raise ValueError for unsupported input."""
    combat = _field(record, "combat")
    if combat is None:
        raise ValueError("No combat observation")
    enemies = _entries(combat, "visible_enemies", MAX_ENEMIES)
    cards = _entries(combat, "visible_cards", MAX_CARDS)
    vector = np.zeros(OBSERVATION_SIZE, dtype=np.float32)
    vector[:3] = _fraction(_field(combat, "player_hp"))
    vector[3:6] = _fraction(_field(combat, "energy"), energy=True)

    enemy_rows = vector[6:_CARD_START].reshape(MAX_ENEMIES, 8)
    for i, enemy in enumerate(enemies):
        hp = _fraction(_field(enemy, "hp"))
        markers = _field(enemy, "visible_intents")
        damage = _field(enemy, "displayed_damage")
        if not isinstance(markers, list) or any(m not in ("attack", "debuff") for m in markers):
            raise ValueError("Invalid visible_intents")
        attack = "attack" in markers
        if len(set(markers)) != len(markers) or (damage is not None and not attack):
            raise ValueError("Duplicate marker or damage without an attack marker")
        enemy_rows[i] = (1, *hp, attack, "debuff" in markers, *_reading(damage, 99))

    card_rows = vector[_CARD_START:].reshape(MAX_CARDS, -1)
    for i, card in enumerate(cards):
        card_rows[i, :3] = (1, *_reading(_field(card, "displayed_cost"), 9))
        definition = _field(card, "definition")
        if definition is not None:
            title = _field(definition, "title")
            if title not in TITLES:
                raise ValueError("Unsupported card title")
            card_rows[i, 3 + TITLES.index(title)] = 1
    return vector
