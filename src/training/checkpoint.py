"""Atomic, pickle-free checkpoints for offline first-battle populations."""

import json
from pathlib import Path
from zipfile import BadZipFile

import numpy as np

from src.knowledge.cards import TITLES
from src.knowledge.offers import OFFER_TITLES
from .first_battle import ACTIONS, INPUTS
from .policy import NeuralPolicy
from .storage import atomic_output


# Bump for changes to encoding, scaling, action mapping or parameter layout.
_VERSION = 1
_PARAMETERS = ("w1", "b1", "w2", "b2")


def _metadata(size: int, hidden: int, generation: int, state: dict) -> str:
    if type(generation) is not int or generation < 0:
        raise ValueError("Expected a nonnegative integer generation")
    if any(type(n) is not int or n < 1 for n in (size, hidden)):
        raise ValueError("Expected positive population and hidden layer sizes")
    data = dict(version=_VERSION, inputs=INPUTS, actions=ACTIONS, titles=list(TITLES),
                offer_titles=list(OFFER_TITLES), size=size, hidden=hidden,
                generation=generation, state=state)
    try:
        encoded = json.dumps(data, allow_nan=False, sort_keys=True)
    except (TypeError, ValueError, RecursionError) as exc:
        raise ValueError("Expected finite JSON metadata") from exc
    if not isinstance(state, dict) or json.loads(encoded)["state"] != state:
        raise ValueError("Expected a JSON object with string keys")
    return encoded


def save_checkpoint(
    path: Path, population: list[NeuralPolicy], generation: int, state: dict,
) -> None:
    """Replace path only after validating and writing the entire population."""
    if not isinstance(population, list) or not population or not all(
        isinstance(p, NeuralPolicy) for p in population
    ):
        raise ValueError("Expected a nonempty list of neural policies")
    topologies = {p._topology() for p in population}
    inputs, hidden, actions = next(iter(topologies))
    if len(topologies) != 1 or (inputs, actions) != (INPUTS, ACTIONS):
        raise ValueError("Expected a common first-battle topology")
    metadata = _metadata(len(population), hidden, generation, state)
    rows = [p._parameters() for p in population]
    if any(a.dtype != np.float64 for row in rows for a in row):
        raise ValueError("Expected float64 policy parameters")
    groups = zip(*rows, strict=True)
    arrays = {name: np.stack(group) for name, group in zip(_PARAMETERS, groups, strict=True)}

    # Older NumPy versions store an allow_pickle keyword as an extra array.
    # We only write a JSON string and validated float64 arrays, never objects.
    with atomic_output(path) as temp:
        np.savez(temp, metadata=metadata, **arrays)


def _read_archive(archive):
    if sorted(archive.files) != sorted(("metadata", *_PARAMETERS)):
        raise ValueError("Unexpected checkpoint members")
    raw = archive["metadata"]
    if not isinstance(raw, np.ndarray) or raw.shape or raw.dtype.kind != "U":
        raise ValueError("Expected scalar JSON metadata")
    meta = json.loads(raw.item())
    size, hidden = meta["size"], meta["hidden"]
    generation, state = meta["generation"], meta["state"]
    # Require the writer's canonical encoding, including exact field types.
    if raw.item() != _metadata(size, hidden, generation, state):
        raise ValueError("Incompatible checkpoint schema")
    shapes = ((hidden, INPUTS), (hidden,), (ACTIONS, hidden), (ACTIONS,))
    arrays = []
    for name, shape in zip(_PARAMETERS, shapes, strict=True):
        a = archive[name]
        if (not isinstance(a, np.ndarray) or a.dtype != np.float64
                or a.shape != (size, *shape) or not np.isfinite(a).all()):
            raise ValueError(f"Invalid checkpoint parameter: {name}")
        arrays.append(a)
    return arrays, hidden, generation, state


def load_checkpoint(path: Path) -> tuple[list[NeuralPolicy], int, dict]:
    """Validate the complete archive before allocating independent policies."""
    try:
        with path.open("rb") as file:
            archive = np.load(file, allow_pickle=False)
            if isinstance(archive, np.ndarray):
                raise ValueError("Expected an NPZ checkpoint")
            with archive:
                arrays, hidden, generation, state = _read_archive(archive)
    except (BadZipFile, EOFError, KeyError, TypeError, RecursionError, OverflowError) as exc:
        raise ValueError("Corrupt checkpoint") from exc

    population = []
    for row in zip(*arrays, strict=True):
        policy = NeuralPolicy(INPUTS, ACTIONS, seed=0, hidden_size=hidden)
        for dest, source in zip(policy._parameters(), row, strict=True):
            np.copyto(dest, source, casting="no")
        population.append(policy)
    return population, generation, state
