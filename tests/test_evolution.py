import unittest
from itertools import combinations

import numpy as np

from src.training.evolution import next_generation
from src.training.policy import NeuralPolicy


def parameters(p):
    return p._w1, p._b1, p._w2, p._b2


class EvolutionTests(unittest.TestCase):
    def setUp(self):
        self.population = [NeuralPolicy(4, 3, seed=i, hidden_size=8) for i in range(6)]
        self.wins = np.arange(5) < np.array([1, 4, 0, 5, 3, 2])[:, None]

    def evolve(self, seed=42, **changes):
        args = dict(population=self.population, wins=self.wins,
                    rng=np.random.default_rng(seed), elites=2, parents=2)
        return next_generation(**(args | changes))

    def assertSamePolicy(self, a, b):
        for x, y in zip(parameters(a), parameters(b)):
            np.testing.assert_array_equal(x, y)

    def test_rank_by_total_wins_and_clone_only_top_parents(self):
        ranked = self.evolve(elites=6, parents=6)
        for elite, index in zip(ranked, (3, 1, 4, 5, 0, 2), strict=True):
            self.assertSamePolicy(elite, self.population[index])

        selected = set()
        for seed in range(5):
            generation = self.evolve(seed, elites=1, parents=2, mutation_rate=0)
            self.assertEqual(len(generation), len(self.population))
            self.assertSamePolicy(generation[0], self.population[3])
            for child in generation[1:]:
                index = 3 if np.array_equal(child._w1, self.population[3]._w1) else 1
                self.assertSamePolicy(child, self.population[index])
                selected.add(index)
        self.assertEqual(selected, {1, 3})

    def test_ties_are_random_and_reproducible_regardless_of_trial_order(self):
        wins = np.eye(6, dtype=bool)
        winners = set()
        for seed in range(10):
            first = self.evolve(seed, wins=wins)
            second = self.evolve(seed, wins=wins[:, ::-1])
            for a, b in zip(first, second, strict=True):
                self.assertSamePolicy(a, b)
            winners.add(first[0]._w1.tobytes())
        self.assertGreater(len(winners), 1)

    def test_mutation_preserves_parents_and_elites_and_shares_no_arrays(self):
        before = [[x.copy() for x in parameters(p)] for p in self.population]
        generation = self.evolve(elites=1, parents=1, mutation_rate=1)
        self.assertSamePolicy(generation[0], self.population[3])
        for child in generation[1:]:
            for x, y in zip(parameters(child), before[3]):
                self.assertTrue(np.isfinite(x).all())
                self.assertTrue((x != y).all())
        for policy, snapshot in zip(self.population, before, strict=True):
            for x, y in zip(parameters(policy), snapshot):
                np.testing.assert_array_equal(x, y)
        arrays = [x for p in self.population + generation for x in parameters(p)]
        for x, y in combinations(arrays, 2):
            self.assertFalse(np.shares_memory(x, y))

    def test_independent_mutation_mask_and_gaussian_scale(self):
        parent = self.population[0]
        rng = np.random.default_rng(19)
        child = parent.clone(rng=np.random.default_rng(19), mutation_rate=0.4,
                             mutation_strength=0.25)
        for x, y in zip(parameters(parent), parameters(child)):
            expected = x.copy()
            mask = rng.random(x.shape) < 0.4
            expected[mask] += rng.normal(0, 0.25, mask.sum())
            np.testing.assert_array_equal(y, expected)

    def test_reject_incomplete_or_nonboolean_results(self):
        masked = np.ma.array(self.wins)
        masked[2, 0] = np.ma.masked
        for wins in (self.wins.tolist(), self.wins.astype(int), self.wins.astype(float),
                     self.wins[0], self.wins[:, :, None], self.wins[:-1],
                     self.wins[:, :0], masked, np.full(self.wins.shape, np.nan)):
            with self.subTest(wins=wins), self.assertRaises(ValueError):
                self.evolve(wins=wins)

    def test_reject_invalid_population_including_unselected_networks(self):
        with self.assertRaises(ValueError):
            self.evolve(population=[], wins=np.empty((0, 1), bool))
        for invalid in (None, NeuralPolicy(5, 3, seed=1, hidden_size=8),
                        NeuralPolicy(4, 2, seed=1, hidden_size=8),
                        NeuralPolicy(4, 3, seed=1, hidden_size=9)):
            with self.subTest(policy=invalid), self.assertRaises(ValueError):
                self.evolve(population=self.population[:-1] + [invalid])
        for bias in (np.zeros(2), np.zeros(3, int), np.array([0, np.inf, 0]),
                     np.ma.array([0., 0., 0.], mask=[False, True, False])):
            self.population[2]._b2 = bias
            with self.subTest(bias=bias), self.assertRaises(ValueError):
                self.evolve()

    def test_reject_invalid_configuration_and_overflow(self):
        for key, values in {
            "elites": (-1, True, 1.5, 3),
            "parents": (0, False, 2.5, 7),
            "mutation_rate": (-0.1, 1.1, True, np.nan, np.inf),
            "mutation_strength": (-1, False, np.nan, np.inf),
            "rng": (None, 42),
        }.items():
            for value in values:
                with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                    self.evolve(**{key: value})
        with self.assertRaises(ValueError):
            self.evolve(mutation_rate=1, mutation_strength=np.finfo(float).max)
