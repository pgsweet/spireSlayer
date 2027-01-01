"""Evolvable card and relic vectors for the open-ended simulator vocabulary."""

from functools import lru_cache
from hashlib import sha256
from math import prod

import numpy as np

from .policy import NeuralPolicy
from .two_fights import _name


VERSION = 3
WIDTH = 32
_BLOCKS = 8
_SHAPE = (2, _BLOCKS * 256, WIDTH // _BLOCKS)
PARAMETERS = prod(_SHAPE)
CARD, RELIC = range(2)


@lru_cache(maxsize=2048)
def _indices(name):
    # Each byte selects one four-value row in its own block. Unseen items
    # require neither a vocabulary update nor encounter-order allocation.
    key = sha256(_name(name).encode()).digest()[:_BLOCKS]
    return np.array([256 * i + byte for i, byte in enumerate(key)], dtype=np.intp)


@lru_cache(maxsize=64)
def _inventory_indices(cards, relics):
    # Cache only positions. The values in those rows vary between networks.
    deck = np.array([_indices(name) for name, _ in cards])
    upgrades = np.array([level for _, level in cards], dtype=np.float64)
    items = np.array([_indices(name) for name in relics], dtype=np.intp)
    return deck, upgrades, items


def _inventory(table, cards, relics):
    indices, levels, items = _inventory_indices(cards, relics)
    deck = table[CARD, indices].reshape(-1, WIDTH)
    owned = table[RELIC, items].reshape(-1, WIDTH)
    return deck.sum(axis=0) / 10, (deck * levels[:, None]).sum(axis=0) / 10, owned.sum(axis=0) / 5


@lru_cache(maxsize=1)
def _frozen_lookups(payload):
    """Keep one worker table, keyed by immutable bytes. Never pin a whole network."""
    table = np.ndarray(_SHAPE, dtype=np.float64, buffer=payload)

    @lru_cache(maxsize=128)
    def embedding(kind, name):
        return np.frombuffer(table[kind, _indices(name)].tobytes(), dtype=np.float64)

    @lru_cache(maxsize=16)
    def inventory(cards, relics):
        return tuple(np.frombuffer(v.tobytes(), dtype=np.float64) for v in _inventory(table, cards, relics))

    return embedding, inventory, payload


class EmbeddingPolicy(NeuralPolicy):
    """Same decision network with two additional tables of heritable weights."""

    def __init__(self, input_size, action_count, *, seed, hidden_size):
        super().__init__(input_size, action_count, seed=seed, hidden_size=hidden_size)
        rng = np.random.default_rng([seed, VERSION])
        self._embeddings = rng.standard_normal(_SHAPE)

    def _parameters(self):
        return (*super()._parameters(), self._embeddings)

    def _topology(self):
        if type(self._embeddings) is not np.ndarray or self._embeddings.shape != _SHAPE:
            raise ValueError("Invalid embedding tables")
        return super()._topology()

    @classmethod
    def from_flat(cls, values, inputs, hidden, actions):
        model = super().from_flat(values[:-PARAMETERS], inputs, hidden, actions)
        tables = values[-PARAMETERS:]
        if not np.isfinite(tables).all():
            raise ValueError("Invalid embedding weights")
        model._embeddings = tables.astype(np.float64, copy=True).reshape(_SHAPE)
        return model

    def freeze_embeddings(self):
        """Opt worker copies into lookup reuse. Cloning restores writable, uncached arrays."""
        # Replicas of one actor share the exact bytes key, so a cache hit on
        # each hand card doesn't compare the entire table again.
        _, _, payload = _frozen_lookups(self._embeddings.tobytes())
        self._embeddings = np.ndarray(_SHAPE, dtype=np.float64, buffer=payload)

    def embedding(self, kind, name):
        if type(self._embeddings.base) is bytes:
            return _frozen_lookups(self._embeddings.base)[0](kind, name)
        return self._embeddings[kind, _indices(name)].reshape(WIDTH)

    def inventory(self, cards, relics):
        if type(self._embeddings.base) is bytes:
            return _frozen_lookups(self._embeddings.base)[1](cards, relics)
        return _inventory(self._embeddings, cards, relics)
