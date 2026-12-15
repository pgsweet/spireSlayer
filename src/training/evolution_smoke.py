"""Synthetic delayed-feedback check. No game mechanics, saves or input."""

import argparse
from collections.abc import Callable
from itertools import permutations
from pathlib import Path
from typing import NamedTuple

import numpy as np

from src.knowledge.cards import TITLES
from src.knowledge.offers import OFFER_TITLES
from .checkpoint import load_checkpoint, save_checkpoint
from .evolution import (
    DEFAULT_ELITES, DEFAULT_MUTATION_RATE, DEFAULT_MUTATION_STRENGTH,
    DEFAULT_PARENTS, next_generation,
)
from .first_battle import ACTIONS, INPUTS, FirstBattle
from .policy import NeuralPolicy


EXPERIMENT = "synthetic-pair-v1"
DEFAULT_SEED = 42
POPULATION = 100
TRIALS = 20
HIDDEN = 32


def model_config() -> dict:
    """Describe one network and the synthetic training settings."""
    return {
        "population": POPULATION,
        "trials": TRIALS,
        "inputs": INPUTS,
        "hidden": HIDDEN,
        "outputs": ACTIONS,
        "parameters": (INPUTS + 1) * HIDDEN + (HIDDEN + 1) * ACTIONS,
        "mutation_rate": DEFAULT_MUTATION_RATE,
        "mutation_strength": DEFAULT_MUTATION_STRENGTH,
        "elites": DEFAULT_ELITES,
        "parents": DEFAULT_PARENTS,
        "experiment": EXPERIMENT,
    }


class Rates(NamedTuple):
    opening: float
    joint: float


def _evaluate(population, trials, goal):
    # Treat names as symbols only. The hidden combination is randomly drawn
    # once per experiment, not an assessment of any actual offer or card.
    combat = {"combat": {
        "player_hp": [50, 60], "energy": [2, 3],
        "visible_enemies": [{"hp": [20, 20], "visible_intents": [], "displayed_damage": None}],
        "visible_cards": [{"definition": {"title": t}, "displayed_cost": 1} for t in TITLES[:2]],
    }}
    wins = np.empty((len(population), len(trials)), dtype=bool)
    opening_hits = 0
    for column, (offers, seed) in enumerate(trials):
        for row, policy in enumerate(population):
            episode = FirstBattle(policy, act=1, rng=np.random.default_rng(seed))
            first = episode.offer({"combat": None, "offers": offers}, [True] * 3)
            second = episode.play(combat, [True] * 3)
            success = (offers[first], second) == goal
            wins[row, column] = episode.finish(won=success)
            opening_hits += int(offers[first] == goal[0])
    return wins, Rates(opening_hits / wins.size, float(wins.mean()))


def run_experiment(
    *, generations: int = 30, checkpoint: Path | None = None, resume: Path | None = None,
    report: Callable[[dict], None] | None = None, seed: int = DEFAULT_SEED,
) -> tuple[Rates, Rates]:
    """Compare starting and ending populations at an absolute generation target.

    After breeding and any checkpoint save, report the training results of
    the population that produced this generation, in its original order.
    The seed controls task, breeding and evaluation draws, not initial weights.
    Resume with the same seed.
    """
    if type(generations) is not int or generations < 0:
        raise ValueError("Expected a nonnegative number of generations")
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("Expected an integer seed in [0, 2**32 - 1]")
    if checkpoint is not None and resume is not None:
        raise ValueError("Choose either a new checkpoint or an existing one to resume")
    path = resume or checkpoint
    if path is not None and path.suffix.lower() != ".npz":
        raise ValueError("Use a .npz checkpoint")
    if checkpoint is not None and checkpoint.exists():
        raise FileExistsError(f"{checkpoint} already exists; use --resume")

    # Recreate the fixed task and evaluation draws, never advance them on resume.
    env, evolution, evaluation = [
        np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(3)
    ]
    goal = (str(env.choice(OFFER_TITLES)), int(env.integers(3)))
    identity = {"experiment": EXPERIMENT, "numpy": np.__version__, "goal": list(goal)}
    # Existing checkpoints implicitly use seed 42.
    if seed != DEFAULT_SEED:
        identity["seed"] = seed
    if resume is not None:
        population, completed, state = load_checkpoint(resume)
        if (len(population) != POPULATION or population[0]._topology() != (INPUTS, HIDDEN, ACTIONS)
                or state.get("identity") != identity):
            raise ValueError("Incompatible synthetic experiment or NumPy version")
        if generations < completed:
            raise ValueError(f"Checkpoint is already at generation {completed}")
        try:
            env.bit_generator.state = state["environment"]
            evolution.bit_generator.state = state["evolution"]
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            raise ValueError("Invalid checkpoint random state") from exc
    else:
        population = [NeuralPolicy(INPUTS, ACTIONS, seed=i, hidden_size=HIDDEN)
                      for i in range(POPULATION)]
        completed = 0
        if checkpoint is not None:
            checkpoint.parent.mkdir(parents=True, exist_ok=True)

    check = [(list(order), evaluation.integers(2**32))
             for order in permutations(OFFER_TITLES) for _ in range(10)]
    _, before = _evaluate(population, check, goal)
    for generation in range(completed + 1, generations + 1):
        trials = [(env.permutation(OFFER_TITLES).tolist(), env.integers(2**32))
                  for _ in range(TRIALS)]
        # Opening hits are diagnostic only. Only the joint result selects parents.
        wins, rates = _evaluate(population, trials, goal)
        population = next_generation(population, wins, rng=evolution)
        if path is not None:
            save_checkpoint(path, population, generation, {
                "identity": identity,
                "environment": env.bit_generator.state,
                "evolution": evolution.bit_generator.state,
            })
        if report is not None:
            outcomes = ["".join("1" if won else "0" for won in row) for row in wins]
            report({
                "generation": generation,
                "trials": len(trials),
                "hits": [row.count("1") for row in outcomes],
                "opening": rates.opening,
                "outcomes": outcomes,
            })
    _, after = _evaluate(population, check, goal)
    return before, after


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--generations", type=int, default=30, help="total target generation (default 30)")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--checkpoint", type=Path, help="new .npz file saved after each generation")
    mode.add_argument("--resume", type=Path, help="continue an existing .npz in place")
    args = parser.parse_args(argv)
    if args.generations < 1:
        parser.error("Target generation must be positive")
    try:
        start, end = run_experiment(**vars(args))
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(f"Synthetic task only, population mean from start of this run to generation {args.generations}:")
    print(f"Opening match (diagnostic): {start.opening:.1%} -> {end.opening:.1%}")
    print(f"Both choices match: {start.joint:.1%} -> {end.joint:.1%}")


if __name__ == "__main__":
    main()
