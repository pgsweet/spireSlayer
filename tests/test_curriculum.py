"""Offline training schedules with synthetic terminal campaign matrices."""

from unittest import TestCase

from src import act_training as training, act_worker
from src.training import curriculum
from src.training.curriculum import paired_block
from tests.test_adaptive_campaign import matrix


class CurriculumTests(TestCase):
    def setUp(self):
        self.history = [matrix(training.seed_pair(7, n), 20000 + n) for n in range(1, 11)]

    def test_equal_exposure_and_easy_first_from_all_networks(self):
        pool = act_worker.TRAINING_POOL
        for cases in self.history:
            for case in cases:
                index = pool.index(case["seed"])
                bonus = 19 - index if case["network"] == 0 else index
                case["damage_bonus"] = case["acts"][0]["damage_bonus"] = bonus
                case["fitness"] += bonus
        for start in (11, 21, 991):
            baseline, curriculum = paired_block(7, start, self.history)
            self.assertEqual(baseline, tuple(training.seed_pair(7, n) for n in range(start, start + 10)))
            self.assertCountEqual(sum(baseline, ()), pool)
            self.assertEqual(tuple(map(len, curriculum)), (2,) * 10)
            self.assertEqual(sum(curriculum, ()), pool[::-1])

    def test_ties_preserve_shuffle_and_retry_does_not_reroll(self):
        expected = paired_block(7, 11, self.history)
        self.assertEqual(expected[0], expected[1])
        for cases in self.history:
            cases.reverse()
            for case in cases:
                case["draw"] += training.LIMIT
        self.assertEqual(expected, paired_block(7, 11, self.history))

    def test_rejects_unmatched_or_invalid_calibration(self):
        for start in (1, 12, 1001):
            with self.assertRaises(ValueError):
                paired_block(7, start, self.history)
        for history in (self.history[:-1], self.history[::-1]):
            with self.assertRaises(ValueError):
                paired_block(7, 11, history)
        cases = self.history[-1]
        first = cases[0]
        for replacement in (cases[1], dict(first, seed=act_worker.HOLDOUTS[0]),
                            dict(first, fitness=999), dict(first, draw=20011)):
            cases[0] = replacement
            with self.assertRaises(ValueError):
                paired_block(7, 11, self.history)
        cases.pop(0)
        with self.assertRaises(ValueError):
            paired_block(7, 11, self.history)


class RewardCurriculumTests(TestCase):
    pool = act_worker.TRAINING_POOL

    def setUp(self):
        self.batches = [matrix(training.seed_pair(7, n), 20000 + n) for n in range(1, 11)]
        for cases in self.batches:
            for case in cases:
                case["metrics"]["reward_fights"] = int(case["network"] < self.pool.index(case["seed"]))

    def test_counts_every_network_ignores_order_draw_and_fitness(self):
        counts = curriculum.calibrate(7, self.batches, size=25)
        self.assertEqual(counts, tuple(range(20)))
        for cases in self.batches:
            cases.reverse()
            for case in cases:
                case["draw"] += training.LIMIT
                bonus = 19 - self.pool.index(case["seed"])
                case["fitness"] += bonus
                case["damage_bonus"] = case["acts"][0]["damage_bonus"] = bonus
        self.assertEqual(curriculum.calibrate(7, self.batches, size=25), counts)

    def test_larger_populations_include_every_trial(self):
        for size in (50, 100):
            batches = [[dict(case, network=case["network"] + start)
                        for start in range(0, size, 25) for case in cases] for cases in self.batches]
            self.assertEqual(curriculum.calibrate(7, batches, size=size),
                             tuple(i * (size // 25) for i in range(20)))

    def test_six_cycles_repeat_rich_half_then_cover_all_training_maps(self):
        counts = curriculum.calibrate(7, self.batches, size=25)
        orders = set()
        for start in range(11, 101, 15):
            pairs = [curriculum.reward_pair(7, n, counts) for n in range(start, start + 15)]
            self.assertEqual(pairs, [curriculum.reward_pair(7, n, list(counts))
                                     for n in range(start, start + 15)])
            self.assertTrue(all(len(p) == len(set(p)) == 2 for p in pairs))
            self.assertCountEqual(sum(pairs[:5], ()), self.pool[10:])
            self.assertCountEqual(sum(pairs[5:], ()), self.pool)
            orders.add(tuple(pairs[:5]))
        self.assertGreater(len(orders), 1)

    def test_ties_use_the_run_shuffle(self):
        for n in range(11, 101):
            for count in (0, 2):
                self.assertEqual(curriculum.reward_pair(7, n, (count,) * 20), training.seed_pair(7, n))
        counts = (2,) + (1,) * 18 + (0,)
        groups = []
        for run in (7, 8):
            chosen = {seed for n in range(11, 16) for seed in curriculum.reward_pair(run, n, counts)}
            self.assertEqual(len(chosen), 10)
            self.assertIn(self.pool[0], chosen)
            self.assertNotIn(self.pool[-1], chosen)
            groups.append(chosen)
        self.assertNotEqual(*groups)

    def test_invalid_calibration_is_not_a_zero_exposure(self):
        for batch in (self.batches[:-1], self.batches[::-1]):
            with self.assertRaises(ValueError):
                curriculum.calibrate(7, batch, size=25)
        with self.assertRaises(ValueError):
            curriculum.calibrate(7, self.batches, size=50)
        cases = self.batches[-1]
        first = cases[0]
        for bad in (cases[1], dict(first, seed=act_worker.HOLDOUTS[0]), dict(first, network=False),
                    dict(first, metrics={}), dict(first, metrics=None),
                    *(dict(first, metrics={"reward_fights": v}) for v in (True, -1, 1.5, first["fights"] + 1))):
            cases[0] = bad
            with self.assertRaises(ValueError):
                curriculum.calibrate(7, self.batches, size=25)
        cases.pop(0)
        with self.assertRaises(ValueError):
            curriculum.calibrate(7, self.batches, size=25)

    def test_rejects_unscheduled_generations_and_malformed_totals(self):
        counts = [0] * 20
        for n in (10, 101, 15.0):
            with self.assertRaises(ValueError):
                curriculum.reward_pair(7, n, counts)
        for bad in (None, counts[:-1], counts + [1], [True] + counts[1:], [-1] + counts[1:]):
            with self.assertRaises(ValueError):
                curriculum.reward_pair(7, 11, bad)
