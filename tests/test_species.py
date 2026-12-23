"""Dynamic campaign breeding on offline outcomes. No simulator or run files."""

from copy import deepcopy
import json
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from src.training import champion_archive, evolution, species
from src.training.act_embeddings import EmbeddingPolicy
from src.training.policy import NeuralPolicy


def population(size=25, cls=NeuralPolicy):
    return [cls(24, 4, seed=i, hidden_size=8) for i in range(size)]


def step(models, scores, n=1, previous=None, width=2):
    return species.evolve(models, scores, rng=np.random.default_rng([7, n]),
                          generation=n, width=width, previous=previous)


def weights(policy):
    return tuple(a.tobytes() for a in policy._parameters())


class SpeciesTests(TestCase):
    def test_breakthrough_applies_once_to_small_mutations_in_winning_family(self):
        history = [dict(_model_hash=str(i), generation=i, fitness=i*10, clears=0) for i in range(1, 11)]
        winner = dict(generation=11, _model_hash="new", clears=0)
        for score, bonus in ((101, 4), (99, 2), (81, 2), (79, 1.5), (11, 1.5), (10, 1)):
            self.assertEqual(champion_archive.breakthrough(history, dict(winner, fitness=score)), bonus)
        self.assertEqual(champion_archive.breakthrough(history, dict(winner, fitness=102, _model_hash="1")), 1)
        self.assertEqual(champion_archive.breakthrough(history[:-1], dict(winner, fitness=101)), 1)
        models = population()
        with patch.object(species, "_child", wraps=species._child) as child:
            species.evolve(models, [(0, i) for i in range(25)], rng=np.random.default_rng(3),
                           generation=1, width=2, bonus=4)
        self.assertEqual({c.kwargs["bonus"] for c in child.call_args_list}, {1, 4})
        for c in child.call_args_list:
            self.assertEqual(c.kwargs["bonus"], 4 if c.args[1][0] == 24 else 1)
        with patch("numpy.random.default_rng") as mock:
            rng = mock.return_value
            rng.random.return_value = 0.5
            rng.choice.return_value = 0
            with patch.object(models[0], "clone", return_value=models[0]):
                species._child(models, list(range(5)), 1, rng, bonus=4)
            np.testing.assert_array_equal(rng.choice.call_args.kwargs["p"], [.5, .125, .125, .125, .125])

    def test_top_half_only_first_draw_champion_and_immutable_parents(self):
        models = population(50)
        scores = [(i % 2, (50 - i) // 6) for i in range(50)]
        before = [weights(p) for p in models]
        ranked = evolution._rank(scores, np.random.default_rng([7, 1]))
        with patch.object(species, "_child", wraps=species._child) as child:
            children, state = step(models, scores)
        self.assertEqual(before, [weights(p) for p in models])
        self.assertEqual(weights(children[0]), before[ranked[0]])
        self.assertEqual(state["origins"], ["random"] * 50)
        self.assertGreater(len(state["groups"]), 1)
        calls = iter(child.call_args_list)
        offset = 0
        for group in state["groups"]:
            family = [s for s in ranked if state["members"][s] == group["id"]]
            self.assertEqual(weights(children[offset]), before[family[0]])
            expected = family[:(len(family) + 1) // 2]
            for _ in range(group["offspring"] - 1):
                self.assertEqual(next(calls).args[1], expected)
            offset += group["offspring"]
        self.assertEqual(offset, 50)
        self.assertIsNone(next(calls, None))

    def test_no_forced_species_then_split_by_divergence_and_replay_from_json(self):
        models = population()
        scores = [(0, 20)] * len(models)
        previous = None
        for n in range(1, 11):
            # Mutant noise alone isn't enough to bypass the protection period.
            models, previous = step([models[0]] * 25, scores, n, previous)
            self.assertEqual(set(previous["members"]), {1})
        for model in models[-6:]:
            model._w1 += 10
        frozen = json.dumps(previous)
        kids, now = step(models, scores, 11, previous)
        self.assertEqual(now["members"], [1] * 19 + [2] * 6)
        new = next(g for g in now["groups"] if g["id"] == 2)
        self.assertEqual((new["parent"], new["born"], new["temperature"]), (1, 11, 1.0))
        # The two families have equal shared performance despite different sizes.
        self.assertEqual(sorted(g["offspring"] for g in now["groups"]), [12, 13])
        self.assertEqual(json.dumps(previous), frozen)
        replay, restored = step(models, scores, 11, json.loads(frozen))
        self.assertEqual(now, restored)
        self.assertEqual(list(map(weights, kids)), list(map(weights, replay)))
        new["parent"] = None
        with self.assertRaises(ValueError):
            species.validate(now, 25, 11, previous)

    def test_poor_family_protected_then_extinct_champion_and_temperatures_independent(self):
        models = population()
        for p in models:
            for a in p._parameters():
                a.fill(0)
        models[-1]._w1.fill(10)
        state = None
        for n in range(1, 13):
            scores = [(0, int(m._w1.mean() < 5)) for m in models]
            models, state = step(models, scores, n, state)
            poor = next((g for g in state["groups"] if g["id"] == 2), None)
            if n <= 10:
                self.assertGreaterEqual(poor["offspring"], 2)
                self.assertGreater(state["groups"][0]["offspring"], poor["offspring"])
            elif n == 11:
                self.assertEqual(poor["offspring"], 0)
            else:
                self.assertIsNone(poor)
        rising = dict(born=1, temperature=1.0, ranks=[20] * 5 + [30] * 4)
        falling = dict(rising, ranks=[30] * 5 + [20] * 4)
        self.assertEqual(species._advance(rising, 30, 10)[1], 0.8)
        self.assertEqual(species._advance(falling, 20, 10)[1], 1.25)

    def test_persistent_ids_count_conservation_and_adaptive_widths_over_many_generations(self):
        for size in (25, 50, 100):
            with self.subTest(size=size):
                models, previous = population(size), None
                alive, expired = set(), set()
                weak = 1
                for n in range(1, 121):
                    # Keep one family consistently below the others long enough
                    # to test expiration, then change which family struggles.
                    scores = [(int(i == n % size), 1 + (i * n) % 31) for i in range(size)]
                    if previous:
                        if n % 20 == 0:
                            weak = previous["groups"][-1]["id"]
                        sources = [g["id"] for g in previous["groups"] for _ in range(g["offspring"])]
                        for i, source in enumerate(sources):
                            if source == weak:
                                scores[i] = (0, 0)
                    models, state = step(models, scores, n, previous, (2, 5, 10, 20)[n % 4])
                    self.assertEqual(len(models), size)
                    self.assertEqual(sum(g["size"] for g in state["groups"]), size)
                    self.assertEqual(sum(g["offspring"] for g in state["groups"]), size)
                    self.assertLessEqual(len(state["groups"]), size // 2)
                    now = set(state["members"])
                    self.assertFalse(expired & now)
                    expired.update(alive - now)
                    alive, previous = now, json.loads(json.dumps(state))
                self.assertTrue(expired)

    def test_embedding_tables_survive_cloning_and_replay(self):
        models = population(25, EmbeddingPolicy)
        scores = [(0, i) for i in range(len(models))]
        kids, state = step(models, scores)
        self.assertEqual(weights(kids[0]), weights(models[-1]))
        self.assertFalse(np.shares_memory(kids[0]._embeddings, models[-1]._embeddings))
        self.assertIn("crossover", state["next_origins"])
        replay, restored = step(models, scores)
        self.assertEqual(list(map(weights, kids)), list(map(weights, replay)))
        self.assertEqual(state, restored)

    def test_reject_partial_matrices_malformed_state_and_tampered_lineage(self):
        models = population()
        scores = [(0, 5)] * 25
        for population_, scores_, generation, width in (
            (models, scores[:-1], 1, 2), (models[:-1], scores[:-1], 1, 2),
            (models, scores, 1, 3), (models, scores, 2, 2),
            (models, scores[:-1] + [(False, 0)], 1, 2),
        ):
            with self.assertRaises(ValueError):
                step(population_, scores_, n=generation, width=width)
        models, first = step(models, scores)
        _, second = step(models, scores, 2, first)
        for field, value in (("generation", 3), ("next_id", 25), ("members", [True] * 25),
                             ("origins", ["small"] * 25), ("next_origins", ["elite"] * 25)):
            with self.assertRaises(ValueError):
                species.validate(dict(second, **{field: value}), 25, 2, first)
        for field, value in (("id", True), ("size", 25), ("parent", 1), ("born", 2),
                             ("ranks", [10001, 1]), ("temperature", 2.0), ("offspring", 100)):
            bad = deepcopy(second)
            bad["groups"][0][field] = value
            with self.assertRaises(ValueError):
                species.validate(bad, 25, 2, first)
