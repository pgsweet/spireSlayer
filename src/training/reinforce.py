"""Paired campaign REINFORCE on the v4 output weights only."""

from copy import deepcopy
from dataclasses import dataclass, field
from math import tanh

import numpy as np

from . import act_policy as act
from .act_one import _require

SHAPE = (act.ACTIONS, act._HIDDEN + 1)  # One bias column after the weights.
MAX_STEP = 0.05


@dataclass
class Gradient:
    """Sum of sampled log-probability derivatives for one frozen trajectory."""

    values: np.ndarray = field(default_factory=lambda: np.zeros(SHAPE))
    decisions: int = 0

    def record(self, hidden, probs, mask, index):
        """Accumulate a nonforced decision using the exact forward pass sampled."""
        slots = np.flatnonzero(mask)
        delta = -probs[slots]
        delta[slots == index] += 1
        if hidden.ndim == 2:
            # All menu candidates share one readout. There is no bias in its logits.
            self.values[act.MENU, :-1] += delta @ hidden
        else:
            self.values[slots, :-1] += delta[:, None] * hidden
            self.values[slots, -1] += delta
        self.decisions += 1

    def validate(self):
        # tanh features are bounded by one. A selected feature minus its
        # expectation can change a coordinate by at most two per decision.
        _require(type(self.decisions) is int and self.decisions >= 0
                 and type(self.values) is np.ndarray and self.values.dtype == np.float64
                 and self.values.shape == SHAPE and np.isfinite(self.values).all()
                 and np.abs(self.values).max() <= 2 * self.decisions, "Invalid practice gradient")


def adapt(model, first, second, fitness_a, fitness_b):
    """Apply one clipped ascent step to a copy after both campaigns are verified.

    Each trial provides a baseline for the other. Fitness is in tenths.
    Clip the pair together to preserve the direction of the gradient, even
    when trajectories have different lengths. Ties leave the copy unchanged.
    """
    _require(type(model) is act.MenuPolicy and model._topology() == (act.MENU_INPUTS, act._HIDDEN, act.ACTIONS)
             and all(p.dtype == np.float64 for p in model._parameters()), "Expected a v4 practice policy")
    _require(all(type(g) is Gradient for g in (first, second))
             and all(type(f) is int and f >= 0 for f in (fitness_a, fitness_b)), "Invalid practice pair")
    first.validate()
    second.validate()
    child = deepcopy(model)
    if fitness_a == fitness_b:
        return child
    direction = first.values - second.values
    norm = np.sqrt(np.sum(direction * direction))
    advantage = tanh((fitness_a - fitness_b) / 1000)
    direction *= MAX_STEP * advantage / max(1.0, norm)
    child._w2 += direction[:, :-1]
    child._b2 += direction[:, -1]
    _require(np.isfinite(child._w2).all() and np.isfinite(child._b2).all(), "Invalid practice update")
    return child
