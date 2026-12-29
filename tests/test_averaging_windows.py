"""Offline tests for historical Focused averaging and matched reporting."""

from contextlib import nullcontext
from unittest import TestCase
from unittest.mock import Mock

from src.training import act_policy, ppo
from tests.check_averaging_windows import compare, windows


class WindowTests(TestCase):
    def test_windows_have_no_overlap_and_must_end_at_verified_source(self):
        actor = act_policy.V10Policy(9)
        db = Mock()
        snapshots = []
        for i in range(1, 9):
            actor.gauge_query.fill(i)
            snapshots.append((100 + i * 25, act_policy.pack(actor)))
        db.execute.return_value = snapshots
        history = [dict(focused=True) for _ in range(300)]
        assessments = [dict(update=300)]
        checkpoints = Mock()
        state = ppo.initialize(actor)
        checkpoints._snapshot.side_effect = lambda: nullcontext((db, (13, state, history, assessments)))
        models = windows(checkpoints, 13, 300)
        for key, expected in (("previous", 4), ("previous-average", 2.5), ("source", 8), ("average", 6.5)):
            self.assertTrue((models[key].gauge_query == expected).all())
        self.assertEqual(act_policy.pack(state.actor), snapshots[-1][1])

        for run, end in ((14, 300), (13, 100), (13, 200), (13, 275)):
            with self.assertRaises(ValueError):
                windows(checkpoints, run, end)
        history[100]["focused"] = False
        with self.assertRaisesRegex(ValueError, "Wrong Focused"):
            windows(checkpoints, 13, 300)
        history[100]["focused"] = True
        db.execute.return_value = snapshots[1:]
        with self.assertRaisesRegex(ValueError, "Missing retained"):
            windows(checkpoints, 13, 300)
        db.execute.return_value = snapshots
        state.actor.gauge_query.fill(9)
        with self.assertRaisesRegex(ValueError, "Missing retained"):
            windows(checkpoints, 13, 300)

    def test_unmatched_maps_excluded_for_all_actors_and_areas(self):
        stage = dict(route=[dict(point_type="Boss")], boss="Boss", cleared=True)
        win = dict(outcome="victory", acts=[stage] * 3)
        loss = dict(outcome="death", acts=[dict(stage, cleared=False)])
        first = {("overgrowth", "a"): win, ("underdocks", "a"): loss, ("underdocks", "b"): win}
        second = {("overgrowth", "a"): loss, ("underdocks", "a"): win}
        rows = compare(dict(first=first, second=second))
        self.assertEqual(rows["all"]["first"], dict(matched=2, bosses=[2, 1, 1], clears=[1, 1, 1]))
        self.assertEqual(rows["all"]["first"], rows["all"]["second"])
        self.assertEqual(rows["underdocks"]["first"]["clears"], [0, 0, 0])
        self.assertEqual(rows["underdocks"]["second"]["clears"], [1, 1, 1])
        del second["overgrowth", "a"]
        with self.assertRaisesRegex(ValueError, "No matched"):
            compare(dict(first=first, second=second))
