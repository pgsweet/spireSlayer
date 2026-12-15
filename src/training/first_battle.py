"""One offline single-enemy battle, optionally preceded by an act opener.

The caller supplies complete legal masks and transitions. Returned indices
refer to this prompt only; they are neither keys nor desktop coordinates.
"""

import numpy as np

from src.knowledge.offers import OFFER_TITLES
from .observations import MAX_CARDS, OBSERVATION_SIZE, encode_observation
from .policy import NeuralPolicy


OFFER_COUNT = 3
# Act, prompt type, visible offer identities, chosen identity, combat/card rows.
INPUTS = 1 + 3 + (OFFER_COUNT + 1) * len(OFFER_TITLES) + OBSERVATION_SIZE
ACTIONS = MAX_CARDS + 1  # The final network output is reserved for End Turn.


class FirstBattle:
    def __init__(self, policy: NeuralPolicy, *, act: int, rng: np.random.Generator):
        if type(act) is not int or not 1 <= act <= 99:
            raise ValueError("Expected a positive one- or two-digit act number")
        self.policy = policy
        self.act = act
        self.rng = rng
        self._selected = None
        self._combat_only = False
        self._in_combat = False
        self._finished = False

    @classmethod
    def combat_only(cls, policy: NeuralPolicy, *, act: int, rng: np.random.Generator) -> "FirstBattle":
        """Start an isolated battle with no opening prompts or selected offer."""
        battle = cls(policy, act=act, rng=rng)
        battle._combat_only = True
        return battle

    def _input(self, phase: int) -> np.ndarray:
        vector = np.zeros(INPUTS, dtype=np.float32)
        vector[0] = self.act
        vector[1 + phase] = 1
        if self._selected is not None:
            vector[4 + OFFER_COUNT * len(OFFER_TITLES) + self._selected] = 1
        return vector

    def _choose(self, vector, legal, count, *, combat=False) -> int:
        # Compact external mask: one flag per visible option, then End Turn
        # in combat. Do not grant actions for padded slots.
        allowed = np.asarray(legal)
        if (np.ma.isMaskedArray(legal) or allowed.dtype != np.bool_
                or allowed.shape != (count + int(combat),) or not allowed.any()):
            raise ValueError("Expected a complete boolean mask with a legal choice")
        mask = np.zeros(ACTIONS, dtype=bool)
        mask[:count] = allowed[:count]
        if combat:
            mask[-1] = allowed[-1]
        probabilities = self.policy.probabilities(vector, mask)
        choice = int(self.rng.choice(ACTIONS, p=probabilities))
        return count if choice == MAX_CARDS else choice

    def offer(self, record: dict, legal: list[bool]) -> int:
        """Select an act-opening offer in the order shown, starting at zero."""
        if self._combat_only:
            raise ValueError("Combat-only battles have no opening choice")
        if self._selected is not None:
            raise ValueError("Opening choice already made")
        offers = record.get("offers")
        if (record.get("combat") is not None or not isinstance(offers, list)
                or len(offers) != OFFER_COUNT or any(t not in OFFER_TITLES for t in offers)
                or len(set(offers)) != OFFER_COUNT):
            raise ValueError("Expected three distinct known offers")
        vector = self._input(0)
        indices = [OFFER_TITLES.index(t) for t in offers]
        for row, identity in enumerate(indices):
            vector[4 + row * len(OFFER_TITLES) + identity] = 1
        choice = self._choose(vector, legal, len(offers))
        self._selected = indices[choice]
        return choice

    def follow_up(self, titles: list[str], legal: list[bool]) -> int:
        """Select a known card from an opening prompt, preserving duplicates."""
        if self._selected is None or self._in_combat or not titles:
            raise ValueError("Expected a card prompt between opening and combat")
        cards = [{"definition": {"title": t}, "displayed_cost": None} for t in titles]
        vector = self._input(1)
        vector[-OBSERVATION_SIZE:] = encode_observation({"combat": {
            "player_hp": None, "energy": None, "visible_enemies": [], "visible_cards": cards,
        }})
        return self._choose(vector, legal, len(cards))

    def play(self, record: dict, legal: list[bool]) -> int:
        """Return a hand index, or the hand length for End Turn."""
        if ((self._selected is None and not self._combat_only)
                or self._finished or record.get("offers") is not None):
            raise ValueError("Expected combat after the opening and before the result")
        vector = self._input(2)
        vector[-OBSERVATION_SIZE:] = encode_observation(record)
        combat = record["combat"]
        cards = combat["visible_cards"]
        if len(combat["visible_enemies"]) != 1 or any(c["definition"] is None for c in cards):
            raise ValueError("Expected a single enemy and identified cards")
        choice = self._choose(vector, legal, len(cards), combat=True)
        self._in_combat = True
        return choice

    def finish(self, *, won: bool) -> bool:
        """Accept only a confirmed first-battle outcome, exactly once."""
        if not self._in_combat or self._finished or type(won) is not bool:
            raise ValueError("Expected a confirmed first battle result")
        self._finished = True
        return won
