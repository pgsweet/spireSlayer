"""One-step learning check with synthetic observations and abstract actions."""

import numpy as np

from src.knowledge.cards import TITLES

from .observations import encode_observation
from .policy import NeuralPolicy


def _context(title: str) -> np.ndarray:
    # Two title IDs serve as distinct symbols, with no card rules or effects.
    return encode_observation({
        "combat": {
            "player_hp": [71, 80],
            "energy": [2, 3],
            "visible_enemies": [
                {"hp": [30, 45], "visible_intents": ["attack"], "displayed_damage": 9}
            ],
            "visible_cards": [{"definition": {"title": title}, "displayed_cost": 1}],
        }
    })


def run_trial(*, reverse: bool, episodes: int = 1000) -> np.ndarray:
    """Return the learned probability of a positive outcome in each context."""
    if episodes < 0:
        raise ValueError("episodes must be nonnegative")
    contexts = [_context(title) for title in TITLES[:2]]
    legal = np.array([True, False, True])
    policy = NeuralPolicy(contexts[0].size, legal.size, seed=7)
    rng = np.random.default_rng(42)

    # The environment alone sees this random payoff assignment. Reversing
    # it leaves both the observations and initial weights unchanged.
    winning_arms = rng.permutation(np.flatnonzero(legal))
    if reverse:
        winning_arms = winning_arms[::-1]
    for _ in range(episodes):
        index = rng.integers(len(contexts))
        observation = contexts[index]
        probabilities = policy.probabilities(observation, legal)
        action = int(rng.choice(legal.size, p=probabilities))
        outcome = 1.0 if action == winning_arms[index] else -1.0
        policy.update(observation, legal, action, outcome)

    return np.array([
        policy.probabilities(observation, legal)[arm]
        for observation, arm in zip(contexts, winning_arms, strict=True)
    ])


if __name__ == "__main__":
    print("Synthetic only: probability of +1 in each context")
    for reverse in (False, True):
        scores = run_trial(reverse=reverse)
        label = "Reversed" if reverse else "Original"
        print(f"{label}: {scores[0]:.1%}, {scores[1]:.1%}")
