"""Disjoint V10 development maps in dedicated, returning-player evaluation pools."""

from threading import Event
from unittest import TestCase
from unittest.mock import patch

from src import act_worker as worker, ppo_checkpoint as store
from src.training import act_policy as act
from tests.test_act_speed import campaign_case
from tests.test_ppo_evaluation import boss_case


class RotationTests(TestCase):
    def setUp(self):
        self.model = act.V10Policy(23)
        self.lanes = self.enterContext(worker._Lanes(("host-a", "host-b"), 16, campaign=True, mixed=True))

    def test_disjoint_balanced_rotation_up_to_run_limit(self):
        groups = [worker.evaluation_panel(self.model, group=g, per_group=1000) for g in worker.PPO_GROUP_IDS]
        excluded = set(worker.ACTION_POOL + worker.COMBAT_HOLDOUTS + worker.FRESH_MAPS)
        seen = set()
        for n in range(100, store.LIMIT + 1, 100):
            panel = store.rotating_panel(n)
            self.assertEqual(len(set(panel)), 50)
            self.assertTrue(seen.isdisjoint(panel) and excluded.isdisjoint(panel))
            for group in groups:
                self.assertEqual(len(set(group[200:450]).intersection(panel)), 10)
            seen.update(panel)
        for n in (0, True, 99, 101, store.LIMIT + 100):
            with self.assertRaises(ValueError):
                store.rotating_panel(n)

    def collect(self):
        seen, counts = [], []
        def run(lanes, models, draw, report, cancelled, seeds, **options):
            self.assertEqual(options, dict(ppo_eval=True, independent=True))
            self.assertEqual(models, {0: self.model})
            self.assertFalse(lanes.mixed)
            seen.append((lanes.runtime, lanes.returning_area))
            rows = []
            for i, seed in enumerate(seeds):
                row = campaign_case(seed, draw, 0)
                if i == 0:
                    row = boss_case(seed, draw, win=lanes.returning_area == "overgrowth")
                if i == 1 and lanes.returning_area == "underdocks":
                    row = dict(seed=seed, draw=draw, outcome="invalid", reason="worker_exchange")
                rows.append(row)
                report(i+1, len(seeds), row)
            return rows[::-1]
        with patch.object(worker, "_run_trials", side_effect=run):
            rows = worker.run_generalization(self.lanes, self.model, store.rotating_panel(100),
                                             lambda done, total, _: counts.append((done, total)), Event())
        self.assertEqual(seen, [("host-a", "overgrowth"), ("host-b", "underdocks")])
        self.assertEqual(counts, [(i, 100) for i in range(1, 101)])
        return rows

    def test_matched_areas_exclude_invalid_and_preserve_boss_counts(self):
        rows = self.collect()
        result = store.generalization_summary(100, rows)
        self.assertEqual([result[k] for k in ("update", "valid", "invalid", "clears", "act3", "boss3", "victories")],
                         [100, 99, 1, 2, 2, 2, 1])
        self.assertEqual(result["areas"]["underdocks"]["invalid"], 1)
        self.assertEqual(result["areas"]["overgrowth"]["victories"], 1)
        with self.assertRaises(ValueError):
            store.generalization_summary(200, rows)
        for bad in (dict(draw=73002), dict(seed=worker.FRESH_MAPS[0]), dict(reason="arbitrary"), dict(network=0)):
            damaged = dict(rows, underdocks=list(rows["underdocks"]))
            damaged["underdocks"][1] = rows["underdocks"][1] | bad
            with self.assertRaises(ValueError):
                store.generalization_summary(100, damaged)
        for invalid in (dict(rows, overgrowth=rows["overgrowth"][:-1]), dict(rows, extra=[])):
            with self.assertRaises(ValueError):
                store.generalization_summary(100, invalid)

    def test_stop_or_incomplete_area_does_not_launch_second_area(self):
        stop = Event()
        with patch.object(worker, "_run_trials", return_value=[]) as collect:
            with self.assertRaises(ValueError):
                worker.run_generalization(self.lanes, self.model, store.rotating_panel(100), self.fail, stop)
            stop.set()
            with self.assertRaises(InterruptedError):
                worker.run_generalization(self.lanes, self.model, store.rotating_panel(100), self.fail, stop)
            self.assertEqual(collect.call_count, 1)
