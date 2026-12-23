"""Deterministic archive migration with small offline policies and no simulator."""

from collections import Counter
from copy import deepcopy
from unittest import TestCase
from unittest.mock import Mock

import numpy as np

from src.training import archive_breeding as archive, species
from src.training.act_embeddings import EmbeddingPolicy
from tests.test_species import population, weights


def row(n, fitness, *, identity=None, clears=0):
    return dict(generation=n, _model_hash=identity or str(n), species_id=999,
                qualification=dict(maps=20, fitness=fitness, clears=clears))


def history():
    return [row(n, n * 10) for n in range(1, 11)]


def counts(rows, size=50):
    return Counter(r["generation"] for r in archive._parents(rows, size))


def generation(size, cls=EmbeddingPolicy):
    models = population(size, cls)
    scores = [(i, 0) for i in range(size)]
    previous = None
    for n in range(1, 12):
        models, previous = species.evolve(models, scores, rng=np.random.default_rng(n),
                                          generation=n, width=3, previous=previous, archive=True)
    return models, previous


class ArchiveBreedingTests(TestCase):
    def test_strict_entries_and_ten_percent_boundary_include_exact_copy(self):
        prior = history()
        self.assertFalse(counts(prior[:-1]))
        self.assertEqual(counts(prior), Counter(range(1, 11)))
        for score, guaranteed in ((11, 3), (80, 3), (81, 5), (100, 5), (101, 7), (109, 7), (110, 12)):
            with self.subTest(score=score):
                self.assertEqual(counts(prior + [row(11, score)])[11] + 1, guaranteed)
        self.assertEqual(counts(prior + [row(11, 100, clears=1)])[11] + 1, 7)
        self.assertNotIn(11, counts(prior + [row(11, 10)]))
        self.assertNotIn(11, counts(prior + [row(11, 100, identity="10")]))

    def test_guarantees_decay_with_no_reset_and_stop_on_eviction(self):
        rows = history() + [row(11, 110)]
        self.assertEqual(counts(rows + [row(12, 110, identity="11")])[11] + 1, 6)
        for n, expected in ((12, 6), (13, 3), (14, 1)):
            rows.append(row(n, 1))
            self.assertEqual(counts(rows)[11], expected)
        self.assertNotIn(11, counts(history() + [row(11, 11), row(12, 12)]))
        overlap = counts(history() + [row(11, 110), row(12, 121)])
        self.assertEqual(overlap, Counter({12: 11}))

    def test_scaled_seats_preserve_all_elites_and_replay_after_migration(self):
        for size in species.SIZES:
            with self.subTest(size=size):
                kids, record = generation(size)
                before = deepcopy(record)
                original = list(map(weights, kids))
                rows = history() + [row(11, 110)]
                result, lineage = archive.apply(kids, record, rows, rng=np.random.default_rng(8), load=self.fail)
                self.assertEqual(record, before)
                self.assertEqual(list(map(weights, kids)), original)
                self.assertEqual(lineage["groups"], before["groups"])
                labels = lineage["next_origins"]
                self.assertEqual(labels.count("explore"), (size + 5) // 10)
                self.assertEqual(labels.count("archive tiny") + labels.count("archive small") + 1,
                                 size * 12 // 50)
                for i, kind in enumerate(record["next_origins"]):
                    if kind == "elite":
                        self.assertEqual(weights(result[i]), original[i])
                        self.assertEqual(labels[i], "elite")
                with self.assertRaises(ValueError):
                    species.validate(lineage, size, 11)
                _, following = species.evolve(result, [(i, 0) for i in range(size)], generation=12,
                                               width=3, previous=lineage, rng=np.random.default_rng(9),
                                               archive=True)
                self.assertEqual(following["origins"], labels)

    def test_verified_historical_load_once_per_parent_even_for_extinct_species(self):
        kids, record = generation(50)
        parents = population(25, EmbeddingPolicy)
        for model in parents:
            model._w1.fill(100)
        rows = history() + [row(11, 1)]
        load = Mock(side_effect=parents.__getitem__)
        result, lineage = archive.apply(kids, record, rows, rng=np.random.default_rng(3), load=load)
        self.assertEqual(Counter(c.args[0] for c in load.call_args_list), Counter(range(1, 11)))
        for i, kind in enumerate(lineage["next_origins"]):
            self.assertEqual(result[i]._w1.mean() > 99, kind.startswith("archive "))
        replay, again = archive.apply(kids, record, rows, rng=np.random.default_rng(3), load=load)
        self.assertEqual(lineage, again)
        self.assertEqual(list(map(weights, result)), list(map(weights, replay)))
        self.assertTrue(all((model._w1 == 100).all() for model in parents))
        # A repeated parent must be read only once across multiple reserved slots.
        load.reset_mock()
        rows = history() + [row(11, 101), row(12, 1)]
        kids, record = species.evolve(kids, [(i, 0) for i in range(50)], generation=12,
                                     width=3, previous=record, rng=np.random.default_rng(1), archive=True)
        archive.apply(kids, record, rows, rng=np.random.default_rng(3), load=load)
        self.assertEqual(counts(rows)[11], 4)
        self.assertEqual([c.args[0] for c in load.call_args_list].count(11), 1)

    def test_bad_archive_load_does_not_change_existing_offspring(self):
        kids, record = generation(25)
        initial = list(map(weights, kids)), deepcopy(record)
        with self.assertRaises(ValueError):
            archive.apply(kids, record, history() + [row(11, 0)], rng=np.random.default_rng(7),
                          load=lambda _: population(1)[0])
        self.assertEqual((list(map(weights, kids)), record), initial)
