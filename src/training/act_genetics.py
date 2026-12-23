"""Act-only reproduction. Callers verify complete trials and supply score pairs.

For generation n, pass schedule(history_through_n)[0] and a fresh
np.random.default_rng([run_id, n]) to breed. The first draw matches the
champion tie shuffle. Outputs are generation n+1, in zero-based slot order.
Neither diversity nor origin influences selection.
"""

import numpy as np

from . import evolution
from .act_embeddings import EmbeddingPolicy
from .policy import NeuralPolicy, _integer, _scalar


_SLOTS = ("elite",) * 3 + ("small",) * 10 + ("large",) * 5 + ("crossover",) * 4 + ("random",) * 3
_MUTATIONS = {"small": (0.05, 0.02), "large": (0.15, 0.06)}
_PARENTS = 6
SCHEDULE = ((100, 2), (300, 5), (600, 10), (1000, 20))
WIDTHS = tuple(width for _, width in SCHEDULE)
ARCHIVE_SCHEDULE = ((100, 2), (250, 3), (400, 5), (1000, 10))
CAMPAIGN_WIDTHS = frozenset(WIDTHS).union(width for _, width in ARCHIVE_SCHEDULE)


def comparable_score(row):
    """Scale per-map rates to a common integer denominator for exact comparisons."""
    if "qualification" in row:
        # Every candidate has exactly 20 shared maps.
        result = row["qualification"]
        return result["fitness"], result["clears"]
    width = len(row["cases"]) if "cases" in row else 2
    if width not in WIDTHS:
        raise ValueError("Unexpected champion trial count")
    scale = WIDTHS[-1] // width
    return row["clears"] * scale, row["fitness"] * scale


def origin(generation: int, slot: int) -> str:
    """Return the birth operator, not a persistent network identity."""
    if (not _integer(generation) or generation < 1
            or not _integer(slot) or not 0 <= slot < len(_SLOTS)):
        raise ValueError("Expected a positive generation and a slot in 0..24")
    return "random" if generation == 1 else _SLOTS[slot]


def _valid_score(clears, fitness):
    return _integer(clears) and clears >= 0 and _integer(fitness)


def schedule(history: list[dict], *, start=1) -> tuple[float, int]:
    """Replay champions from generation 1, comparing (clears, integer tenths).

    The first sets the baseline. Cool 20% on each new record, reheat 50%
    every five consecutive non-records, and bound the multiplier to [0.5, 2].
    """
    best = None
    temperature, stagnation = 1.0, 0
    if not _integer(start) or start < 1:
        raise ValueError("Expected positive generation")
    for n, row in enumerate(history, start):
        if (not isinstance(row, dict) or not _integer(row.get("generation"))
                or row["generation"] != n
                or not _valid_score(row.get("clears"), row.get("fitness"))):
            raise ValueError("Expected ordered Act champions with integer clears and fitness")
        score = comparable_score(row)
        if best is None or score > best:
            if best is not None:
                temperature = max(0.5, temperature * 0.8)
            best, stagnation = score, 0
        else:
            stagnation += 1
            if stagnation % 5 == 0:
                temperature = min(2.0, temperature * 1.5)
    return temperature, stagnation


def _topology(population):
    if not population or not all(isinstance(p, NeuralPolicy) for p in population):
        raise ValueError("Expected a nonempty population of neural policies")
    shapes = {p._topology() for p in population}
    if len(shapes) != 1 or len({type(p) for p in population}) != 1:
        raise ValueError("All policies must have the same topology")
    return shapes.pop()


def _crossover(first, second, rng):
    # Keep each feature detector and its contributions to every logit together.
    child = first.clone(rng=rng)
    hidden = child._b1.size
    units = rng.choice(hidden, size=hidden // 2, replace=False)
    child._w1[units] = second._w1[units]
    child._b1[units] = second._b1[units]
    child._w2[:, units] = second._w2[:, units]
    child._b2 = first._b2 * 0.5 + second._b2 * 0.5
    if isinstance(child, EmbeddingPolicy):
        # Inherit whole rows, never a mix of values within an embedding block.
        take = rng.random(child._embeddings.shape[:2]) < 0.5
        child._embeddings[take] = second._embeddings[take]
    return child


def breed(population: list[NeuralPolicy], scores: list[tuple[int, int]], *,
          rng: np.random.Generator, temperature: float) -> list[NeuralPolicy]:
    """Clone three elites, mutate 10 small and 5 large, cross four, seed three.

    Select uniformly from the top six. Temperature scales Gaussian standard
    deviations only. New networks use independent seeds drawn from rng.
    """
    if len(population) != len(_SLOTS) or len(scores) != len(population):
        raise ValueError("Expected 25 policies and one score per policy")
    if not all(isinstance(s, tuple) and len(s) == 2 and _valid_score(*s) for s in scores):
        raise ValueError("Expected (clears, fitness) integer pairs")
    if not isinstance(rng, np.random.Generator) or not _scalar(temperature) or temperature <= 0:
        raise ValueError("Expected a NumPy generator and a finite positive temperature")
    inputs, hidden, actions = _topology(population)
    ranked = evolution._rank(scores, rng)
    parents = [population[i] for i in ranked[:_PARENTS]]
    children = []
    for slot, kind in enumerate(_SLOTS):
        if kind == "elite":
            child = parents[slot].clone(rng=rng)
        elif kind in _MUTATIONS:
            rate, strength = _MUTATIONS[kind]
            parent = parents[rng.integers(_PARENTS)]
            child = parent.clone(rng=rng, mutation_rate=rate,
                                 mutation_strength=strength * temperature)
        elif kind == "crossover":
            a, b = rng.choice(_PARENTS, size=2, replace=False)
            child = _crossover(parents[a], parents[b], rng)
        else:
            child = type(parents[0])(inputs, actions, hidden_size=hidden, seed=int(rng.integers(2**63)))
        children.append(child)
    return children


def diversity(population: list[NeuralPolicy]) -> float:
    """Fraction of sampled parameter energy due to between-policy variance.

    Sample up to 1024 evenly spaced entries per tensor. Zero means identical
    samples; one means a zero centroid with nonzero spread. No pairwise matrix.
    """
    _topology(population)
    samples = []
    for tensors in zip(*(p._parameters() for p in population), strict=True):
        size = tensors[0].size
        indices = np.linspace(0, size - 1, min(size, 1024), dtype=int)
        samples.append(np.stack([a.flat[indices] for a in tensors]))
    values = np.concatenate(samples, axis=1)
    scale = np.max(np.abs(values))
    if scale == 0:
        return 0.0
    values /= scale
    # Subtract a reference before variance so identical rows give exactly zero.
    spread = np.var(values - values[0], axis=0).sum()
    energy = np.mean(values ** 2, axis=0).sum()
    return min(1.0, float(spread / energy))
