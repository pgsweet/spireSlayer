"""Synthetic delayed-feedback check. No game mechanics, saves or input."""

from itertools import permutations
from typing import NamedTuple

import numpy as np

from src.knowledge.cards import TITLES
from src.knowledge.offers import OFFER_TITLES
from .evolution import next_generation
from .first_battle import ACTIONS, INPUTS, FirstBattle
from .policy import NeuralPolicy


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


def run_experiment(*, generations: int = 30) -> tuple[Rates, Rates]:
    """Compare population means on common, separate evaluation draws."""
    if type(generations) is not int or generations < 0:
        raise ValueError("Expected a nonnegative number of generations")
    env, evolution, evaluation = [
        np.random.default_rng(s) for s in np.random.SeedSequence(42).spawn(3)
    ]
    goal = (env.choice(OFFER_TITLES), int(env.integers(3)))

    population = [NeuralPolicy(INPUTS, ACTIONS, seed=i) for i in range(100)]
    check = [(list(order), evaluation.integers(2**32))
             for order in permutations(OFFER_TITLES) for _ in range(10)]
    _, before = _evaluate(population, check, goal)
    for _ in range(generations):
        trials = [(env.permutation(OFFER_TITLES).tolist(), env.integers(2**32))
                  for _ in range(20)]
        # Opening hits are diagnostic only. Only the joint result selects parents.
        wins, _ = _evaluate(population, trials, goal)
        population = next_generation(population, wins, rng=evolution)
    _, after = _evaluate(population, check, goal)
    return before, after


if __name__ == "__main__":
    start, end = run_experiment()
    print("Synthetic task only, population mean before and after evolution:")
    print(f"Opening match (diagnostic): {start.opening:.1%} -> {end.opening:.1%}")
    print(f"Both choices match: {start.joint:.1%} -> {end.joint:.1%}")
