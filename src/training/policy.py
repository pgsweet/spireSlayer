"""Offline categorical policy with independent cloning and REINFORCE updates."""

from copy import deepcopy
from functools import lru_cache
from math import isfinite, sqrt
from numbers import Integral, Real

import numpy as np


@lru_cache(maxsize=8)
def _same_reduction(rows, width, stop):
    # BLAS kernels can change accumulation order with the matrix width.
    # Fall back to dense inference on runtimes where padding changes rounding.
    rng = np.random.default_rng(0)
    matrix = rng.standard_normal((rows, width))
    vector = np.zeros(width, dtype=np.float32)
    vector[:stop] = rng.standard_normal(stop)
    return np.array_equal(matrix @ vector, matrix[:, :stop] @ vector[:stop])


def _integer(value: int) -> bool:
    return isinstance(value, Integral) and not isinstance(value, bool)


def _scalar(value: float) -> bool:
    return isinstance(value, Real) and not isinstance(value, bool) and isfinite(value)


def _validate_mutation(rng: np.random.Generator, rate: float, strength: float) -> None:
    if not isinstance(rng, np.random.Generator):
        raise ValueError("Expected a NumPy random generator")
    if not _scalar(rate) or not 0 <= rate <= 1:
        raise ValueError("Mutation rate must be in [0, 1]")
    if not _scalar(strength) or strength < 0:
        raise ValueError("Mutation strength must be finite and nonnegative")


class NeuralPolicy:
    def __init__(
        self, input_size: int, action_count: int, *, seed: int, hidden_size: int = 32
    ):
        if any(not _integer(n) or n < 1 for n in (input_size, action_count, hidden_size)):
            raise ValueError("Layer sizes must be positive integers")
        if not _integer(seed) or seed < 0:
            raise ValueError("Seed must be a nonnegative integer")

        rng = np.random.default_rng(seed)
        self._w1 = rng.normal(0, 1 / sqrt(input_size), (hidden_size, input_size))
        self._b1 = np.zeros(hidden_size)
        self._w2 = rng.normal(0, 1 / sqrt(hidden_size), (action_count, hidden_size))
        self._b2 = np.zeros(action_count)

    def _parameters(self) -> tuple[np.ndarray, ...]:
        return self._w1, self._b1, self._w2, self._b2

    @classmethod
    def from_flat(cls, values, inputs, hidden, actions):
        """Restore owned float64 parameters without drawing a throwaway random network."""
        if not all(_integer(n) and n > 0 for n in (inputs, hidden, actions)):
            raise ValueError("Invalid layer dimensions")
        a = inputs * hidden
        b = a + hidden
        c = b + actions * hidden
        if (type(values) is not np.ndarray or values.dtype != np.dtype("<f8")
                or values.shape != (c + actions,) or not np.isfinite(values).all()):
            raise ValueError("Invalid flat policy")
        data = values.astype(np.float64, copy=True)
        model = cls.__new__(cls)
        model._w1 = data[:a].reshape(hidden, inputs)
        model._b1 = data[a:b]
        model._w2 = data[b:c].reshape(actions, hidden)
        model._b2 = data[c:]
        return model

    def _topology(self) -> tuple[int, int, int]:
        for p in self._parameters():
            if (
                not isinstance(p, np.ndarray) or np.ma.isMaskedArray(p)
                or p.dtype.kind != "f" or not p.size or not np.isfinite(p).all()
            ):
                raise ValueError("Expected finite floating-point parameters")
        hidden, inputs = self._w1.shape
        actions = self._b2.size
        if (self._b1.shape != (hidden,) or self._w2.shape != (actions, hidden)
                or self._b2.shape != (actions,)):
            raise ValueError("Inconsistent policy layer shapes")
        return inputs, hidden, actions

    def clone(
        self, *, rng: np.random.Generator, mutation_rate: float = 0.0,
        mutation_strength: float = 0.1,
    ) -> "NeuralPolicy":
        """Copy independently, adding Gaussian noise to each selected weight or bias."""
        _validate_mutation(rng, mutation_rate, mutation_strength)
        child = deepcopy(self)
        if mutation_rate and mutation_strength:
            with np.errstate(over="ignore", invalid="ignore"):
                for p in child._parameters():
                    # Gather and scatter the same sparse indices in C order.
                    indices = np.flatnonzero(rng.random(p.shape) < mutation_rate)
                    p.flat[indices] += rng.normal(0, mutation_strength, indices.size)
        child._topology()
        return child

    def _validate_input(self, observation, legal_mask):
        if (
            not isinstance(observation, np.ndarray)
            or observation.shape != (self._w1.shape[1],)
            or observation.dtype.kind not in "iuf"
            or not np.isfinite(observation).all()
        ):
            raise ValueError("Expected a finite real vector of length input_size")
        if (
            not isinstance(legal_mask, np.ndarray)
            or legal_mask.shape != self._b2.shape
            or legal_mask.dtype != np.bool_
            or not legal_mask.any()
        ):
            raise ValueError("Expected a boolean vector with at least one legal action")

    def _forward(
        self, observation: np.ndarray, legal_mask: np.ndarray, *, prefix=None
    ) -> tuple[np.ndarray, np.ndarray]:
        self._validate_input(observation, legal_mask)
        matrix = self._w1
        if prefix is not None:
            # Leave a full SIMD block boundary before the omitted zero tail.
            stop = (prefix + 63) // 64 * 64
            if (0 < stop < observation.size and observation.dtype == np.float32
                    and matrix.dtype == np.float64 and matrix.flags.c_contiguous
                    and not observation[stop:].any()
                    and _same_reduction(*matrix.shape, stop)):
                matrix = matrix[:, :stop]
                observation = observation[:stop]
        with np.errstate(over="ignore", invalid="ignore", under="ignore"):
            hidden = np.tanh(matrix @ observation + self._b1)
            logits = self._w2[legal_mask] @ hidden + self._b2[legal_mask]
            if not np.isfinite(logits).all():
                raise ValueError("Nonfinite legal logits")
            weights = np.exp(logits - logits.max())
            probs = np.zeros_like(self._b2)
            probs[legal_mask] = weights / weights.sum()
        return hidden, probs

    def probabilities(
        self, observation: np.ndarray, legal_mask: np.ndarray, *, prefix=None
    ) -> np.ndarray:
        """A prefix hints where zero padding begins; never assume it is empty."""
        return self._forward(observation, legal_mask, prefix=prefix)[1]

    def update(
        self,
        observation: np.ndarray,
        legal_mask: np.ndarray,
        action: int,
        advantage: float,
        *,
        learning_rate: float = 0.01,
    ) -> None:
        """Take one REINFORCE ascent step on advantage * log pi(action)."""
        hidden, probs = self._forward(observation, legal_mask)
        if not _integer(action) or not 0 <= action < probs.size or not legal_mask[action]:
            raise ValueError("Expected a legal action index")
        if not _scalar(advantage) or not _scalar(learning_rate) or learning_rate < 0:
            raise ValueError("Expected finite advantage and finite nonnegative learning rate")

        # The masked log-softmax gradient is zero outside the legal set.
        delta = -probs
        delta[action] += 1
        step = float(learning_rate) * float(advantage)
        with np.errstate(over="ignore", invalid="ignore"):
            backprop = (self._w2.T @ delta) * (1 - hidden**2)
            w1 = self._w1 + step * np.outer(backprop, observation)
            b1 = self._b1 + step * backprop
            w2 = self._w2 + step * np.outer(delta, hidden)
            b2 = self._b2 + step * delta
        if not all(np.isfinite(p).all() for p in (w1, b1, w2, b2)):
            raise ValueError("Update would produce nonfinite parameters")
        self._w1, self._b1, self._w2, self._b2 = w1, b1, w2, b2
