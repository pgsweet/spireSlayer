"""Check that the average is an independent, evaluation-only V10 policy."""

from contextlib import nullcontext
from unittest import TestCase
from unittest.mock import Mock

import numpy as np

from src.training import act_policy, ppo
from tests.check_focused_continuation import average, frozen


class AveragingTests(TestCase):
    def test_every_actor_parameter_is_averaged_without_mutating_inputs(self):
        actors = [act_policy.V10Policy(i) for i in range(4)]
        for i, actor in enumerate(actors):
            actor.gauge_query.fill(i)
            for param in actor._parameters():
                param.flags.writeable = False
        before = list(map(act_policy.pack, actors))
        result = average(actors)
        for value, *inputs in zip(result._parameters(), *(a._parameters() for a in actors), strict=True):
            np.testing.assert_allclose(value, np.mean(inputs, axis=0), rtol=1.e-14, atol=1.e-14)
            self.assertFalse(any(np.shares_memory(value, p) for p in inputs))
        self.assertEqual(list(map(act_policy.pack, actors)), before)
        for bad in (actors[:3], [*actors[:3], act_policy.ActionPolicy(10)]):
            with self.assertRaises(ValueError):
                average(bad)

    def test_require_exact_complete_same_run_and_verified_state(self):
        state = ppo.initialize(act_policy.V10Policy(7))
        payload = ppo.pack(state)
        db = Mock()
        snapshot = Mock()
        snapshot._snapshot.side_effect = lambda: nullcontext((db, (83, state, [dict(focused=True)] * 200,
                                                                     [dict(update=200)])))
        checkpoints = [(n, act_policy.pack(state.actor)) for n in (125, 150, 175, 200)]
        db.execute.return_value = checkpoints
        current, mean = frozen(snapshot, 83, 100, payload)
        self.assertEqual(act_policy.pack(current), act_policy.pack(mean))
        for run, start, expected in ((82, 100, payload), (83, 75, payload), (83, 100, b"wrong")):
            with self.assertRaises(ValueError):
                frozen(snapshot, run, start, expected)
        db.execute.return_value = checkpoints[1:]
        with self.assertRaisesRegex(ValueError, "retained"):
            frozen(snapshot, 83, 100, payload)

    def test_development_panels_avoid_training_rotating_and_reserved_maps(self):
        from src import act_worker as worker, ppo_checkpoint as store
        from tests.check_v10 import panel

        actor = act_policy.V10Policy(8)
        primary = panel(actor)
        secondary = panel(actor, secondary=True)
        third = panel(actor, third=True)
        self.assertEqual(primary, tuple(s for g in worker.PPO_GROUP_IDS for s in worker.evaluation_group(g)[950:]))
        self.assertEqual(secondary, tuple(s for g in worker.PPO_GROUP_IDS
                                          for s in worker.evaluation_group(g)[900:950]))
        self.assertEqual(third, tuple(s for g in worker.PPO_GROUP_IDS for s in worker.evaluation_group(g)[850:900]))
        self.assertEqual(len(set(primary + secondary + third)), 750)
        with self.assertRaises(ValueError):
            panel(actor, secondary=True, third=True)
        for maps in (worker.ACTION_POOL, worker.FRESH_MAPS, worker.COMBAT_HOLDOUTS):
            self.assertTrue(set(primary + secondary + third).isdisjoint(maps))
        for n in range(store.CAMPAIGN_INTERVAL, store.LIMIT + 1, store.CAMPAIGN_INTERVAL):
            self.assertTrue(set(primary + secondary + third).isdisjoint(store.rotating_panel(n)))

    def test_confirm_verifies_all_frozen_actors_before_evaluation(self):
        from hashlib import sha256
        import json
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import patch
        from tests import check_focused_continuation as study

        state = ppo.initialize(act_policy.V10Policy(9))
        raw = act_policy.pack(state.actor)
        models = {name: dict(sha256=sha256(raw).hexdigest()) for name in ("source", "last", "average")}
        db = Mock()
        db.execute.return_value.fetchone.return_value = (raw,)
        with TemporaryDirectory() as folder, patch.object(study.store, "Checkpoints") as checkpoints, \
                patch.object(study, "evaluate") as evaluate:
            history = Path(folder)
            checkpoints.return_value._snapshot.side_effect = lambda: nullcontext(
                (db, (92, state, [dict(focused=True)] * 200, [dict(update=200)])))
            for valid in (False, True):
                summary = dict(run=92, start=100, end=200, models=models)
                if not valid:
                    summary["models"] = dict(models, average=dict(sha256="0" * 64))
                (history / "summary.json").write_text(json.dumps(summary))
                if valid:
                    study.confirm(None, history, None, 92, 100)
                    evaluate.assert_called_once()
                    self.assertTrue(evaluate.call_args.kwargs["secondary"])
                else:
                    with self.assertRaisesRegex(ValueError, "Changed frozen"):
                        study.confirm(None, history, None, 92, 100)
                    evaluate.assert_not_called()
