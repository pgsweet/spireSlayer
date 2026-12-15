import unittest
from inspect import signature
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from src.training import evolution_smoke as experiment
from src.training.checkpoint import load_checkpoint


class TelemetryTests(unittest.TestCase):
    def assertSamePopulation(self, left, right):
        for a, b in zip(left, right, strict=True):
            for x, y in zip(a._parameters(), b._parameters(), strict=True):
                np.testing.assert_array_equal(x, y)

    def test_config_matches_policy_and_breeding_defaults(self):
        policy = experiment.NeuralPolicy(experiment.INPUTS, experiment.ACTIONS, seed=0)
        inputs, hidden, outputs = policy._topology()
        defaults = signature(experiment.next_generation).parameters
        self.assertEqual(experiment.model_config(), {
            "population": experiment.POPULATION,
            "trials": 20,
            "inputs": inputs,
            "hidden": hidden,
            "outputs": outputs,
            "parameters": sum(p.size for p in policy._parameters()),
            "experiment": experiment.EXPERIMENT,
            **{key: defaults[key].default for key in
               ("mutation_rate", "mutation_strength", "elites", "parents")},
        })

    def test_reports_actual_training_rows_in_original_order(self):
        evaluate = experiment._evaluate
        evaluations = []
        reports = []

        def observe(*args):
            result = evaluate(*args)
            evaluations.append(result)
            return result

        with (patch.object(experiment, "_evaluate", side_effect=observe),
              patch.object(experiment, "next_generation", wraps=experiment.next_generation) as breed):
            experiment.run_experiment(generations=2, report=reports.append)

        self.assertEqual(len(evaluations), 4)  # Includes two held-out checks.
        self.assertEqual(len(reports), 2)
        config = experiment.model_config()
        for generation, (data, (wins, rates), call) in enumerate(
            zip(reports, evaluations[1:-1], breed.call_args_list, strict=True), start=1
        ):
            np.testing.assert_array_equal(wins, call.args[1])
            self.assertEqual(wins.shape, (config["population"], config["trials"]))
            self.assertIs(type(data["generation"]), int)
            self.assertIs(type(data["trials"]), int)
            self.assertIs(type(data["opening"]), float)
            self.assertTrue(all(type(n) is int for n in data["hits"]))
            self.assertEqual(data, {
                "generation": generation,
                "trials": wins.shape[1],
                "hits": wins.sum(axis=1).tolist(),
                "opening": rates.opening,
                "outcomes": ["".join(map(str, row)) for row in wins.astype(int)],
            })

    def test_reporting_and_resume_preserve_results_and_random_states(self):
        folder = Path(self.enterContext(TemporaryDirectory()))
        reference, split = folder / "reference.npz", folder / "split.npz"
        baseline = experiment.run_experiment(generations=2, checkpoint=reference)
        reports = []
        self.assertEqual(experiment.run_experiment(generations=2, seed=42, report=reports.append),
                         baseline)

        resumed = []

        def interrupt(data):
            resumed.append(data)
            raise KeyboardInterrupt

        with self.assertRaises(KeyboardInterrupt):
            experiment.run_experiment(generations=2, checkpoint=split, report=interrupt)
        self.assertEqual(load_checkpoint(split)[1], 1)
        _, end = experiment.run_experiment(generations=2, resume=split, report=resumed.append)
        self.assertEqual(end, baseline[1])
        self.assertEqual(resumed, reports)
        full, generation, state = load_checkpoint(reference)
        self.assertEqual(set(state["identity"]), {"experiment", "numpy", "goal"})
        restored, number, random_state = load_checkpoint(split)
        self.assertEqual((number, random_state), (generation, state))
        self.assertSamePopulation(full, restored)

    def test_seed_changes_draws_but_not_initial_networks(self):
        def sample(seed):
            with (patch.object(experiment, "_evaluate", wraps=experiment._evaluate) as evaluate,
                  patch.object(experiment, "next_generation", wraps=experiment.next_generation) as breed):
                experiment.run_experiment(generations=1, seed=seed)
            population, check, _ = evaluate.call_args_list[0].args
            trials = evaluate.call_args_list[1].args[1]
            return population, check, trials, breed.call_args.kwargs["rng"].bit_generator.state

        initial, check, trials, evolution = sample(0)
        other, other_check, other_trials, other_evolution = sample(2**32 - 1)
        self.assertSamePopulation(initial, other)
        self.assertNotEqual(check, other_check)
        self.assertNotEqual(trials, other_trials)
        self.assertNotEqual(evolution, other_evolution)

    def test_nondefault_seed_required_on_resume(self):
        path = Path(self.enterContext(TemporaryDirectory())) / "seeded.npz"
        reports = []
        experiment.run_experiment(generations=1, seed=0, checkpoint=path, report=reports.append)
        self.assertEqual(load_checkpoint(path)[2]["identity"]["seed"], 0)
        before = path.read_bytes()
        with self.assertRaises(ValueError):
            experiment.run_experiment(generations=2, resume=path, report=reports.append)
        self.assertEqual(path.read_bytes(), before)
        _, end = experiment.run_experiment(generations=2, seed=0, resume=path, report=reports.append)
        expected = []
        _, full_end = experiment.run_experiment(generations=2, seed=0, report=expected.append)
        self.assertEqual((reports, end), (expected, full_end))

    def test_reject_invalid_seed_before_training(self):
        with patch.object(experiment, "_evaluate") as evaluate:
            for seed in (-1, 2**32, True, False, 42.0, "42", None):
                with self.subTest(seed=seed), self.assertRaises(ValueError):
                    experiment.run_experiment(generations=1, seed=seed)
            evaluate.assert_not_called()

    def test_no_report_without_a_completed_generation(self):
        reports = []
        experiment.run_experiment(generations=0, report=reports.append)
        with (patch.object(experiment, "next_generation", side_effect=KeyboardInterrupt),
              self.assertRaises(KeyboardInterrupt)):
            experiment.run_experiment(generations=1, report=reports.append)
        self.assertEqual(reports, [])
