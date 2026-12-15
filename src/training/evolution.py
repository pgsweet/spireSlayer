"""Offline selection using only completed win/loss trials."""

import numpy as np

from .policy import NeuralPolicy, _integer, _validate_mutation


DEFAULT_ELITES = 5
DEFAULT_PARENTS = 20
DEFAULT_MUTATION_RATE = 0.05
DEFAULT_MUTATION_STRENGTH = 0.1


def next_generation(
    population: list[NeuralPolicy],
    wins: np.ndarray,
    *,
    rng: np.random.Generator,
    elites: int = DEFAULT_ELITES,
    parents: int = DEFAULT_PARENTS,
    mutation_rate: float = DEFAULT_MUTATION_RATE,
    mutation_strength: float = DEFAULT_MUTATION_STRENGTH,
) -> list[NeuralPolicy]:
    """Keep top elites and sample the top parents uniformly with replacement."""
    if not isinstance(population, list) or not population or not all(
        isinstance(p, NeuralPolicy) for p in population
    ):
        raise ValueError("Expected a nonempty list of neural policies")
    size = len(population)
    if (
        not isinstance(wins, np.ndarray)
        or np.ma.isMaskedArray(wins)
        or wins.dtype != np.bool_
        or wins.ndim != 2
        or wins.shape[0] != size
        or wins.shape[1] == 0
    ):
        raise ValueError("Expected one complete boolean row per policy and at least one trial")
    if (not _integer(elites) or not _integer(parents)
            or not 0 <= elites <= parents <= size or parents == 0):
        raise ValueError("Expected 0 <= elites <= parents <= population size and parents > 0")
    _validate_mutation(rng, mutation_rate, mutation_strength)
    if len({p._topology() for p in population}) != 1:
        raise ValueError("All policies must have the same topology")

    # A stable sort preserves the random order only within tied win counts.
    counts = np.count_nonzero(wins, axis=1)
    order = rng.permutation(size)
    ranked = order[np.argsort(-counts[order], kind="stable")]
    result = [population[i].clone(rng=rng) for i in ranked[:elites]]
    for i in rng.choice(ranked[:parents], size=size - int(elites)):
        result.append(population[i].clone(
            rng=rng, mutation_rate=mutation_rate, mutation_strength=mutation_strength,
        ))
    return result
