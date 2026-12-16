from unittest import TestCase
from unittest.mock import Mock, patch

from src import act_worker, holdout
from tests.test_act_training import batch


class HoldoutTests(TestCase):
    def test_evaluation_seed_is_rejected_by_training(self):
        case = dict(batch(20001)[0], seed=act_worker.HOLDOUTS[0])
        act_worker.validate_case(case, holdout=True)
        with self.assertRaises(ValueError):
            act_worker.validate_case(case)
        with self.assertRaises(ValueError):
            act_worker.validate_case(dict(case, seed="SPIREVAL50"), holdout=True)
        self.assertTrue(set(act_worker.SEEDS).isdisjoint(act_worker.HOLDOUTS))

    def test_worker_failure_is_not_a_loss_or_a_replacement_map(self):
        lanes = Mock(runtime=(None, None, {}), workers=1)
        seed, other = act_worker.HOLDOUTS[:2]
        case = dict(batch(20001)[0], seed=other)
        lanes.send.side_effect = [RuntimeError("closed"), (case, "digest")]
        info = dict(network=case["network"], generation=1)
        with (patch.object(act_worker, "HOLDOUTS", (seed, other)),
              patch.object(act_worker.bridge, "verify_sources"),
              patch.object(act_worker.bridge, "_host_digest", return_value={})):
            rows = holdout.compare(lanes, [(info, "digest", b"")], 20001)
            lanes.recycle.assert_called_once()
            result = holdout.leaderboard(dict(run_id=1, trials=rows), [info])
            score = result["scores"][0]
            self.assertEqual((score["invalid"], score["valid"], score["floor"]), (1, 1, len(case["route"])))
            with self.assertRaises(ValueError):
                holdout.leaderboard(dict(run_id=1, trials=[rows[0]] * 2), [info])

    def test_no_valid_trials_have_no_means(self):
        score = holdout.summarize([dict(outcome="invalid")])
        self.assertEqual(score, dict(invalid=1, valid=0, bosses=0, wins=0, floor=None, kills=None, win_hp=None))
