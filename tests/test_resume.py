import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from src.training import evolution_smoke as experiment
from src.training.checkpoint import load_checkpoint, save_checkpoint


class ResumeTests(unittest.TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(TemporaryDirectory()))
        self.path = self.folder / "run.npz"

    def test_interrupt_then_resume_matches_uninterrupted_population(self):
        reference = self.folder / "reference.npz"
        _, expected = experiment.run_experiment(generations=2, checkpoint=reference)
        breed = experiment.next_generation
        calls = 0

        def interrupt(*args, **kwargs):
            nonlocal calls
            calls += 1
            if calls == 2:
                raise KeyboardInterrupt
            return breed(*args, **kwargs)

        with patch.object(experiment, "next_generation", side_effect=interrupt):
            with self.assertRaises(KeyboardInterrupt):
                experiment.run_experiment(generations=2, checkpoint=self.path)
        self.assertEqual(load_checkpoint(self.path)[1], 1)
        _, actual = experiment.run_experiment(generations=2, resume=self.path)
        self.assertEqual(actual, expected)
        full, generation, state = load_checkpoint(reference)
        resumed, number, restored = load_checkpoint(self.path)
        self.assertEqual((number, generation), (2, 2))
        self.assertEqual(restored, state)
        for a, b in zip(full, resumed, strict=True):
            for x, y in zip(a._parameters(), b._parameters(), strict=True):
                np.testing.assert_array_equal(x, y)

    def test_reject_wrong_experiment_or_random_state_before_replacing(self):
        experiment.run_experiment(generations=1, checkpoint=self.path)
        population, generation, state = load_checkpoint(self.path)
        for change in ({"identity": {}}, {"environment": {}}, {"evolution": None}):
            save_checkpoint(self.path, population, generation, state | change)
            before = self.path.read_bytes()
            with self.subTest(change=change), self.assertRaises(ValueError):
                experiment.run_experiment(generations=2, resume=self.path)
            self.assertEqual(self.path.read_bytes(), before)

    def test_reject_accidental_overwrite_and_bad_resume(self):
        self.path.write_bytes(b"unrelated file")
        with self.assertRaises(FileExistsError):
            experiment.run_experiment(generations=1, checkpoint=self.path)
        with self.assertRaises(ValueError):
            experiment.run_experiment(generations=1, resume=self.path)
        self.assertEqual(self.path.read_bytes(), b"unrelated file")
        with self.assertRaises(FileNotFoundError):
            experiment.run_experiment(resume=self.folder / "missing.npz")
        with self.assertRaises(ValueError):
            experiment.run_experiment(checkpoint=self.path, resume=self.path)
