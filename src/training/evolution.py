"""Selection from completed synthetic, linked two-room or Act 1 trials."""

import numpy as np

from .policy import NeuralPolicy, _integer, _validate_mutation
from .rewards import ActOneTrial, act_scores


DEFAULT_ELITES = 5
DEFAULT_PARENTS = 20
DEFAULT_MUTATION_RATE = 0.05
DEFAULT_MUTATION_STRENGTH = 0.1


def next_generation(
    population: list[NeuralPolicy],
    wins: np.ndarray | None = None,
    *,
    act_trials: list[dict[str, ActOneTrial]] | None = None,
    rng: np.random.Generator,
    elites: int = DEFAULT_ELITES,
    parents: int = DEFAULT_PARENTS,
    mutation_rate: float = DEFAULT_MUTATION_RATE,
    mutation_strength: float = DEFAULT_MUTATION_STRENGTH,
) -> list[NeuralPolicy]:
    """Rank by Act 1 clears then enemy points, or by wins for synthetic tasks."""
    if not isinstance(population, list) or not population or not all(
        isinstance(p, NeuralPolicy) for p in population
    ):
        raise ValueError("Expected a nonempty list of neural policies")
    size = len(population)
    if act_trials is not None:
        if wins is not None:
            raise ValueError("Do not mix synthetic wins and Act 1 trials")
        scores = act_scores(act_trials, size)
    elif (
        not isinstance(wins, np.ndarray)
        or np.ma.isMaskedArray(wins)
        or wins.dtype != np.bool_
        or wins.ndim != 2
        or wins.shape[0] != size
        or wins.shape[1] == 0
    ):
        raise ValueError("Expected one complete boolean row per policy and at least one trial")
    else:
        scores = [(int(count), 0) for count in np.count_nonzero(wins, axis=1)]
    return _breed(population, scores, rng=rng, elites=elites, parents=parents,
                  mutation_rate=mutation_rate, mutation_strength=mutation_strength)


def _rank(scores, rng):
    # Stable sorting preserves the random order only for exact fitness ties.
    return sorted(rng.permutation(len(scores)), key=scores.__getitem__, reverse=True)


def _breed(population, scores, *, rng, elites, parents, mutation_rate, mutation_strength):
    """Clone by verified fitness. Callers own scenario completeness and scoring."""
    size = len(population)
    if len(scores) != size:
        raise ValueError("Expected one score per network")
    if (not _integer(elites) or not _integer(parents)
            or not 0 <= elites <= parents <= size or parents == 0):
        raise ValueError("Expected 0 <= elites <= parents <= population size and parents > 0")
    _validate_mutation(rng, mutation_rate, mutation_strength)
    if len({p._topology() for p in population}) != 1:
        raise ValueError("All policies must have the same topology")

    ranked = _rank(scores, rng)
    result = [population[i].clone(rng=rng) for i in ranked[:elites]]
    for i in rng.choice(ranked[:parents], size=size - int(elites)):
        result.append(population[i].clone(
            rng=rng, mutation_rate=mutation_rate, mutation_strength=mutation_strength,
        ))
    return result
