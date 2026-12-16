"""Offline Act breeding checks. No game state or worker required."""

from itertools import combinations
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from src.training import act_genetics as genetics, evolution
from src.training.policy import NeuralPolicy


def history(*scores):
    return [dict(generation=i, clears=c, fitness=f)
            for i, (c, f) in enumerate(scores, 1)]


class ScheduleTests(TestCase):
    def test_slot_layout_and_initial_population(self):
        layout = ["elite"] * 3 + ["small"] * 10 + ["large"] * 5 + ["crossover"] * 4 + ["random"] * 3
        for generation in (1, 2, 100):
            self.assertEqual([genetics.origin(generation, i) for i in range(25)],
                             ["random"] * 25 if generation == 1 else layout)
        for args in ((0, 0), (1, -1), (2, 25), (True, 0), (1, 1.5)):
            with self.assertRaises(ValueError):
                genetics.origin(*args)

    def test_next_temperature_uses_strict_records_not_previous_winner(self):
        self.assertEqual(genetics.schedule([]), (1.0, 0))
        scores = [(0, 101), (0, 99), (0, 100), (0, 101), (0, 90)]
        self.assertEqual(genetics.schedule(history(*scores)), (1.0, 4))
        scores.append((0, 101))
        self.assertEqual(genetics.schedule(history(*scores)), (1.5, 5))
        scores.append((0, 102))
        temperature, stale = genetics.schedule(history(*scores))
        self.assertAlmostEqual(temperature, 1.2)
        self.assertEqual(stale, 0)
        self.assertEqual(genetics.schedule(history((0, 999), (1, 0), (0, 1000))), (0.8, 1))

    def test_bounds_and_invalid_history(self):
        self.assertEqual(genetics.schedule(history(*[(0, 0)] * 50)), (2.0, 49))
        self.assertEqual(genetics.schedule(history(*[(0, i) for i in range(50)])), (0.5, 0))
        for bad in (dict(generation=1, clears=0), dict(generation=1, clears=0, fitness=1.2),
                    dict(generation=1, clears=True, fitness=1), dict(generation=2, clears=0, fitness=1)):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                genetics.schedule([bad])


class BreedingTests(TestCase):
    def setUp(self):
        self.parents = [NeuralPolicy(128, 4, hidden_size=8, seed=i) for i in range(25)]
        self.scores = [(0, i) for i in range(25)]

    def breed(self, **changes):
        args = dict(population=self.parents, scores=self.scores,
                    rng=np.random.default_rng([73, 5]), temperature=1.0)
        return genetics.breed(**(args | changes))

    def assertSame(self, left, right):
        for a, b in zip(left._parameters(), right._parameters(), strict=True):
            np.testing.assert_array_equal(a, b)

    def test_single_rank_first_draw_exact_replay_and_independent_storage(self):
        self.scores = [(1, 0)] * 10 + [(0, 999)] * 15
        expected = evolution._rank(self.scores, np.random.default_rng([73, 5]))
        with patch.object(evolution, "_rank", wraps=evolution._rank) as rank:
            children = self.breed()
            rank.assert_called_once()
        self.assertEqual(len(children), 25)
        for child, index in zip(children[:3], expected[:3], strict=True):
            self.assertSame(child, self.parents[index])
        for i, parent in enumerate(self.parents):
            self.assertSame(parent, NeuralPolicy(128, 4, hidden_size=8, seed=i))
        for child, replay in zip(children, self.breed(), strict=True):
            self.assertSame(child, replay)
        arrays = [a for p in self.parents + children for a in p._parameters()]
        self.assertFalse(any(np.shares_memory(x, y) for x, y in combinations(arrays, 2)))

    def test_mutation_matches_seeded_top_six_clones_and_only_scales_noise(self):
        rng = np.random.default_rng([73, 5])
        top = evolution._rank(self.scores, rng)[:6]
        children = self.breed()
        hot = self.breed(temperature=2.0)
        for i in range(3, 18):
            parent = self.parents[rng.choice(top)]
            rate, strength = (0.05, 0.02) if i < 13 else (0.15, 0.06)
            expected = parent.clone(rng=rng, mutation_rate=rate, mutation_strength=strength)
            self.assertSame(children[i], expected)
            np.testing.assert_allclose(hot[i]._w1 - parent._w1,
                                       2 * (expected._w1 - parent._w1), atol=1e-14)
        for i in (*range(3), *range(18, 25)):
            self.assertSame(children[i], hot[i])

    def test_whole_neurons_and_fresh_initialization(self):
        for i, parent in enumerate(self.parents):
            for array in parent._parameters():
                array.fill(i)
        children = self.breed()
        for child in children[18:22]:
            tags, counts = np.unique(child._b1, return_counts=True)
            self.assertEqual(counts.tolist(), [4, 4])
            self.assertTrue(set(tags) <= set(range(19, 25)))
            np.testing.assert_equal(child._b2, tags.mean())
            for j, tag in enumerate(child._b1):
                np.testing.assert_equal(child._w1[j], tag)
                np.testing.assert_equal(child._w2[:, j], tag)
        self.assertEqual(len({c._w1.tobytes() for c in children[22:]}), 3)
        for child in children[22:]:
            self.assertEqual(child._topology(), self.parents[0]._topology())
            np.testing.assert_equal(child._b1, 0)
            np.testing.assert_equal(child._b2, 0)
            self.assertGreater(child._w1.std(), 0)

    def test_reject_invalid_before_rng_or_parent_changes(self):
        rng = np.random.default_rng(42)
        before = rng.bit_generator.state
        for change in (dict(scores=self.scores[:-1]), dict(scores=[(0, None)] * 25),
                       dict(population=self.parents[:-1]),
                       dict(population=[NeuralPolicy(1, 1, seed=1), *self.parents[1:]]),
                       *(dict(temperature=t) for t in (0, -1, True, np.nan, np.inf))):
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.breed(rng=rng, **change)
            self.assertEqual(rng.bit_generator.state, before)
        self.parents[0]._b1[0] = np.nan
        with self.assertRaises(ValueError):
            self.breed(rng=rng)
        self.assertEqual(rng.bit_generator.state, before)

    def test_diversity_is_normalized_reproducible_and_includes_biases(self):
        measure = genetics.diversity
        score = measure(self.parents)
        self.assertIsInstance(score, float)
        self.assertTrue(0 < score <= 1)
        self.assertEqual(score, measure(self.parents))
        self.assertAlmostEqual(score, measure(self.parents[::-1]))
        self.assertEqual(measure([self.parents[0]] * 25), 0.0)
        for parent in self.parents:
            for array in parent._parameters():
                array.fill(0)
        self.assertEqual(measure(self.parents), 0.0)
        self.parents[0]._b2[0] = 1
        self.parents[1]._b2[0] = -1
        self.assertAlmostEqual(measure(self.parents), 1.0)
