"""Ironclad starting cards. See notes/plan.md for the reference data."""

from dataclasses import dataclass
from typing import Literal


CATALOG_BUILD = "v0.111.1"
STARTER_DECK = ("Strike",) * 5 + ("Defend",) * 4 + ("Bash",)


@dataclass(frozen=True)
class Effect:
    kind: Literal["damage", "block", "vulnerable"]
    amount: int  # Points of damage/block, or turns of Vulnerable.


@dataclass(frozen=True)
class Card:
    title: str
    kind: Literal["attack", "skill"]
    printed_cost: int
    target: Literal["one_enemy", "self"]
    effects: tuple[Effect, ...]  # Resolve in order against the card's target.
    character: str = "Ironclad"

    @property
    def upgraded(self) -> bool:
        return self.title.endswith("+")


_CARDS = (
    Card("Strike", "attack", 1, "one_enemy", (Effect("damage", 6),)),
    Card("Strike+", "attack", 1, "one_enemy", (Effect("damage", 9),)),
    Card("Defend", "skill", 1, "self", (Effect("block", 5),)),
    Card("Defend+", "skill", 1, "self", (Effect("block", 8),)),
    Card("Bash", "attack", 2, "one_enemy", (Effect("damage", 8), Effect("vulnerable", 2))),
    Card("Bash+", "attack", 2, "one_enemy", (Effect("damage", 10), Effect("vulnerable", 3))),
)
_BY_TITLE = {card.title: card for card in _CARDS}
TITLES = tuple(_BY_TITLE)


def lookup(title: str | None) -> Card | None:
    """Resolve an exact English title. An unreadable variant is unknown."""
    return _BY_TITLE.get(title)
