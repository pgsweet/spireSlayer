import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from src.training.checkpoint import load_checkpoint, save_checkpoint
from src.training.first_battle import ACTIONS, INPUTS
from src.training.policy import NeuralPolicy


class CheckpointTests(unittest.TestCase):
    def setUp(self):
        self.path = Path(self.enterContext(TemporaryDirectory())) / "population.npz"
        self.population = [
            NeuralPolicy(INPUTS, ACTIONS, seed=i, hidden_size=5) for i in range(2)
        ]
        self.population[1]._b2[0] = 0.25
        self.state = {"rng": np.random.default_rng(7).bit_generator.state,
                      "other": [None, True, -1.5, "text"]}
        save_checkpoint(self.path, self.population, 0, self.state)

    def test_round_trip_and_replace(self):
        policies, generation, state = load_checkpoint(self.path)
        self.assertEqual((generation, state), (0, self.state))
        for old, new in zip(self.population, policies, strict=True):
            self.assertEqual(new._topology(), old._topology())
            for a, b in zip(old._parameters(), new._parameters(), strict=True):
                np.testing.assert_array_equal(a, b)
                self.assertFalse(np.shares_memory(a, b))
        policies[0]._b2[0] = 9
        self.assertEqual(policies[1]._b2[0], 0.25)
        save_checkpoint(self.path, policies, 3, {})
        restored, generation, state = load_checkpoint(self.path)
        self.assertEqual((generation, state), (3, {}))
        self.assertEqual(restored[0]._b2[0], 9)

    def test_failed_save_preserves_existing_checkpoint_and_cleans_up(self):
        original = self.path.read_bytes()
        for target in ("src.training.checkpoint.np.savez", "os.fsync", "os.replace"):
            with self.subTest(target=target), patch(target, side_effect=OSError):
                with self.assertRaises(OSError):
                    save_checkpoint(self.path, self.population, 1, {})
                self.assertEqual(self.path.read_bytes(), original)
                self.assertEqual(list(self.path.parent.iterdir()), [self.path])

    def test_reject_invalid_save(self):
        original = self.path.read_bytes()
        for state in ([], {1: "key"}, {"v": [np.nan]}, {"v": np.inf}, {"v": object()}):
            with self.subTest(state=state), self.assertRaises(ValueError):
                save_checkpoint(self.path, self.population, 1, state)
        for generation in (-1, True, 2.5):
            with self.subTest(generation=generation), self.assertRaises(ValueError):
                save_checkpoint(self.path, self.population, generation, {})
        bad = NeuralPolicy(INPUTS, ACTIONS, seed=1)
        bad._w1[0, 0] = np.nan
        mixed = NeuralPolicy(INPUTS, ACTIONS, seed=2, hidden_size=5)
        mixed._b1 = mixed._b1.astype(np.float32)
        for population in ([], [None], [bad], [NeuralPolicy(1, ACTIONS, seed=1)],
                           self.population + [mixed],
                           self.population + [NeuralPolicy(INPUTS, ACTIONS, seed=1)]):
            with self.subTest(population=population), self.assertRaises(ValueError):
                save_checkpoint(self.path, population, 1, {})
        self.assertEqual(self.path.read_bytes(), original)

    def test_reject_schema_and_metadata_changes(self):
        with np.load(self.path, allow_pickle=False) as archive:
            arrays = dict(archive)
        meta = json.loads(arrays["metadata"].item())
        for key, value in (
            ("version", 2), ("inputs", INPUTS + 1), ("actions", ACTIONS + 1),
            ("titles", meta["titles"][::-1]), ("offer_titles", meta["offer_titles"][::-1]),
            ("size", 1), ("hidden", 1), ("generation", False),
            ("state", []), ("state", {"bad": [np.inf]}),
        ):
            with self.subTest(key=key):
                arrays["metadata"] = json.dumps(meta | {key: value})
                np.savez(self.path, **arrays)
                with self.assertRaises(ValueError):
                    load_checkpoint(self.path)

    def test_reject_corrupt_archive_and_invalid_parameters(self):
        with np.load(self.path, allow_pickle=False) as archive:
            arrays = dict(archive)
        self.path.write_bytes(self.path.read_bytes()[:40])
        with self.assertRaises(ValueError):
            load_checkpoint(self.path)
        w1 = arrays.pop("w1")
        for change in ({}, {"w1": w1[:, :1]}, {"w1": np.full_like(w1, np.inf)},
                       {"w1": w1.astype(int)}, {"w1": w1, "extra": 0},
                       {"w1": w1, "metadata": "{"}):
            with self.subTest(keys=list(change)):
                np.savez(self.path, **(arrays | change))
                with self.assertRaises(ValueError):
                    load_checkpoint(self.path)
