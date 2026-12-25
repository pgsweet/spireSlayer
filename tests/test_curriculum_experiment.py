"""In-memory paired pilot with tiny real policies and synthetic worker responses."""

from contextlib import nullcontext
from unittest import TestCase
from unittest.mock import patch

from src.training.policy import NeuralPolicy
from tests import check_curriculum as pilot
from tests.test_adaptive_campaign import matrix


class ExperimentTests(TestCase):
    def setUp(self):
        self.calls = []
        self.enterContext(patch.object(pilot.worker, "prepared",
                                       side_effect=lambda root, campaign=False: nullcontext(campaign)))
        self.enterContext(patch.object(pilot.act_policy, "policy",
                                       side_effect=lambda seed: NeuralPolicy(3, 2, seed=seed, hidden_size=4)))
        self.enterContext(patch.object(pilot.worker, "pack_policy", side_effect=lambda p: p._w1.tobytes()))
        self.population = self.enterContext(patch.object(pilot.worker, "run_population", side_effect=self.panel))
        self.compare = self.enterContext(patch.object(pilot.holdout, "compare", side_effect=self.assess))

    def panel(self, lanes, parents, draw, progress, cancelled, *, seeds):
        self.assertTrue(lanes)
        self.assertEqual(len(parents), 25)
        self.calls.append((draw, seeds, [p._w1.tobytes() for p in parents]))
        rows = matrix(seeds, draw)
        for row in rows:
            bonus = pilot.worker.TRAINING_POOL.index(row["seed"]) + int(row["network"] == 8)
            row["damage_bonus"] = row["acts"][0]["damage_bonus"] = bonus
            row["fitness"] += bonus
        return rows

    def assess(self, lanes, models, draw):
        self.assertFalse(lanes)
        self.assertEqual(len(self.calls), 32)
        self.assertEqual(draw, pilot.HOLDOUT_DRAW)
        rows = []
        for i, (info, _, data) in enumerate(models):
            self.assertEqual(info["network"], 8)
            self.assertEqual(data, self.calls[20 + 11 * i][2][8])
            for j, seed in enumerate(pilot.worker.HOLDOUTS):
                outcome = "invalid" if j == i else "boss_clear" if j < 2 else "death"
                rows.append(dict(info, seed=seed, outcome=outcome, hp=1, floor=1, kills=1, boss=False))
        return rows

    def test_shared_start_matched_draws_exposure_endpoints_and_valid_pairs_only(self):
        result = pilot.experiment(None, 7)
        left, right = self.calls[10:21], self.calls[21:]
        self.assertEqual(left[0][2], right[0][2])
        self.assertEqual([r[0] for r in left], [r[0] for r in right])
        self.assertEqual(left[-1][:2], right[-1][:2])
        self.assertEqual(left[-1][:2], (20021, pilot.worker.TRAINING_POOL))
        self.assertNotEqual(left[0][1], right[0][1])
        for arm in (left, right):
            self.assertCountEqual(sum((r[1] for r in arm[:-1]), ()), pilot.worker.TRAINING_POOL)
        self.assertEqual(result["act1_holdout"]["paired"], 48)
        for arm in pilot.ARMS:
            self.assertEqual(result["act1_holdout"]["scores"][arm]["wins"], 0)
        self.assertGreater(result["seconds"]["total"], 0)

    def test_failed_batch_aborts_without_retry_or_assessment(self):
        self.population.side_effect = RuntimeError("worker stopped")
        with self.assertRaisesRegex(RuntimeError, "worker stopped"):
            pilot.experiment(None, 7)
        self.population.assert_called_once()
        self.compare.assert_not_called()

    def test_incomplete_assessment_rejected(self):
        rows = [dict(generation=arm, seed=s, outcome="invalid")
                for arm in pilot.ARMS for s in pilot.worker.HOLDOUTS]
        for bad in (rows, rows[:-1], rows + [rows[0]]):
            with self.assertRaises(ValueError):
                pilot._paired(bad)
