"""PPO-only maps and frozen campaign evaluation, using in-memory worker replies."""

from hashlib import sha256
from io import BytesIO
import json
from threading import Event
from unittest import TestCase
from unittest.mock import Mock, patch

from src import act_training, act_worker as worker, benchmark_worker as bridge, campaign, ppo_profile
from src.training import act_policy as act, rollout
from tests.check_linked_build import PRE_PPO_MAPS_CAMPAIGN
from tests.test_act_policy import card_prompt
from tests.test_act_speed import campaign_case
from tests.test_act_worker import result


class MapTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = act.policy(42, embeddings=True, shared_menu=True)
        cls.weights = act.pack(cls.model)
        cls.digest = sha256(cls.weights).hexdigest()

    def setUp(self):
        self.lanes = self.enterContext(worker._Lanes(("root", "build", "pin"), 2, campaign=True))
        self.enterContext(patch.object(bridge, "verify_sources"))
        self.enterContext(patch.object(bridge, "_host_digest", return_value="pin"))
        self.send = self.enterContext(patch.object(self.lanes, "send"))

    def test_seed_pools_and_campaign_evidence_are_separate(self):
        old, new, panel = worker.TRAINING_POOL, worker.PPO_POOL, worker.PPO_HOLDOUTS
        self.assertEqual((len(old), len(new), len(panel)), (20, 500, 50))
        self.assertEqual(len(set(old + new + panel + worker.HOLDOUTS)), 620)
        for seed in (old[0], new[0], new[-1], panel[0], panel[-1], worker.HOLDOUTS[0],
                     "SPIREP500", "SPIREX050", "SPIREP01", "SPIREP400\n"):
            case = campaign_case(seed, 1, 0, track=True)
            for flags, seeds in (({}, old), ({"ppo": True}, old + new), ({"ppo_eval": True}, panel)):
                with self.subTest(seed=seed, flags=flags):
                    if seed in seeds:
                        worker.validate_case(case, **flags)
                    else:
                        with self.assertRaises(ValueError):
                            worker.validate_case(case, **flags)
        for bad in (result(new[0], 1, 0), campaign_case(new[0], 1, 1)):
            with self.assertRaises(ValueError):
                worker.validate_case(bad, ppo=True)
        with self.assertRaises(ValueError):
            worker.validate_case(campaign_case(panel[0], 1, 0), ppo_eval=True, ppo=True)

    def test_v10_pilot_uses_a_disjoint_panel_for_every_model(self):
        from tests.check_v10 import panel
        source = act.ActionPolicy(1)
        seeds = panel(source)
        self.assertEqual(len(seeds), 250)
        self.assertEqual(len(set(seeds)), 250)
        self.assertEqual(panel(act.V10Policy(2)), seeds)
        for other in (worker.FRESH_MAPS, worker.ACTION_POOL, worker.COMBAT_HOLDOUTS, worker.COMBAT_TEST_MAPS):
            self.assertTrue(set(seeds).isdisjoint(other))
        for group in worker.PPO_GROUP_IDS:
            prefix = worker.evaluation_panel(source, group=group, per_group=200)
            self.assertTrue(set(seeds).isdisjoint(prefix))

    def test_previous_campaign_host_still_loads_the_same_hybrid_config(self):
        current = act_training.campaign_spec(True, True, 50, selective=True, archive=True, exposure=(), hybrid=True)
        prior = dict(current, host=PRE_PPO_MAPS_CAMPAIGN)
        self.assertNotEqual(current, prior)
        self.assertEqual(act_training.campaign_config(act_training._json(current)),
                         act_training.campaign_config(act_training._json(prior)))

    def test_expanded_training_maps_round_trip_through_campaign_collector(self):
        def simulate(call, actor, seed, draw, *, recorder, network, **options):
            frame = card_prompt()
            recorder.record(frame, frame["legal_actions"][0]["action_id"], 0)
            return campaign_case(seed, draw, network, track=True)

        def send(index, request):
            return list(campaign.training_request(None, request))

        self.send.side_effect = send
        schedule = [(worker.PPO_POOL[-1], 191), (worker.TRAINING_POOL[0], 192)]
        with patch("tests.check_act_pilot.play", side_effect=simulate):
            rows = worker.run_rollouts(self.lanes, self.model, schedule, lambda *_: None, Event())
        self.assertEqual([(case["seed"], case["draw"]) for case, _ in rows], schedule)
        for case, path in rows:
            self.assertEqual([reward for _, _, reward in path], [case["fitness"]])

    def test_failed_native_exchange_only_retries_its_slot(self):
        s = worker.PPO_POOL
        def send(index, request):
            seed, draw = request[:2]
            if seed == s[0]:
                raise RuntimeError("Unsupported reward")
            return [campaign_case(seed, draw, 0), self.digest, "trajectory"]

        self.send.side_effect = send
        pairs = [(s[0], 1), (s[1], 2)]
        reserves = [[(s[2], 3), (s[3], 4)]]
        with patch.object(rollout, "unpack", return_value=[]):
            rows = worker.run_rollouts(self.lanes, self.model, pairs, lambda *_: None, Event(), reserves=reserves)
        self.assertEqual(self.send.call_count, 3)
        used = {request[0]: index for (index, request), _ in self.send.call_args_list}
        self.assertNotEqual(used[s[0]], used[s[2]])
        self.assertEqual([(c["seed"], c["draw"]) for c, _ in rows], [(s[2], 3), (s[1], 2)])
        self.send.reset_mock()
        self.send.side_effect = RuntimeError("Unavailable")
        with self.assertRaises(worker.TrialFailure):
            worker.run_rollouts(self.lanes, self.model, pairs[:1], self.fail, Event(), reserves=[reserves[0][:1]])
        self.assertEqual(self.send.call_count, 2)
        self.send.reset_mock()
        self.send.side_effect = None
        self.send.return_value = ["wrong", "hash", "evidence"]
        with self.assertRaisesRegex(ValueError, "digest"):
            worker.run_rollouts(self.lanes, self.model, pairs[:1], self.fail, Event(), reserves=[reserves[0][:1]])
        self.assertEqual(self.send.call_count, 1)

    def test_rollout_timing_includes_failed_attempts_and_only_unhidden_replay_wait(self):
        seeds = worker.PPO_POOL
        schedule, reserves = [(seeds[0], 1)], [[(seeds[1], 2)]]
        case = campaign_case(seeds[1], 2, 0)
        stats = dict(simulation=1, encoding=.2, inference=.3, packet=.1)
        self.send.side_effect = [RuntimeError("unsupported"), [case, self.digest, "packet", stats]]
        pool = Mock()
        prepared = Mock(timing=dict(stats, replay=6))
        pool.submit.return_value.result.return_value = prepared
        with (ppo_profile.collect() as totals,
              patch.object(self.lanes, "replay_pool", return_value=pool),
              patch.object(worker, "perf_counter", side_effect=[0, 1, 3, 4, 7, 8, 9, 11])):
            rows = worker.run_rollouts(self.lanes, self.model, schedule, lambda *_: None, Event(),
                                       reserves=reserves, critic=object())
        self.assertEqual(rows, [(case, prepared)])
        self.assertEqual(pool.submit.call_args.kwargs, dict(profile=True, timing=stats))
        self.assertEqual(totals, dict(stats, rollout=8, replay_wait=2, worker_busy=5, worker_capacity=12,
                                      worker_tail=3, trial_max=3, attempts=2, replay=6))

    def test_worker_tail_excludes_overlap_and_uses_finish_order(self):
        with ppo_profile.collect() as values:
            worker._record_attempts([(1, 9), (3, 7), (0, 3)], 2)
        self.assertEqual(values, dict(worker_busy=15, worker_capacity=18, worker_tail=2,
                                      trial_max=8, attempts=3))
        with ppo_profile.collect() as values:
            worker._record_attempts([(1, 9)], 1)
        self.assertEqual(values["worker_tail"], 0)

    def test_profile_extension_preserves_digest_checks_without_profiling(self):
        seed = worker.PPO_POOL[0]
        case = campaign_case(seed, 1, 0)
        self.send.return_value = [case, self.digest, "trajectory", None]
        with patch.object(rollout, "unpack", return_value=[]):
            rows = worker.run_rollouts(self.lanes, self.model, [(seed, 1)], lambda *_: None, Event())
        self.assertEqual(rows, [(case, [])])
        for bad in ([case, "bad", "trajectory", None], [case, self.digest, "trajectory", None, None]):
            self.send.return_value = bad
            with self.assertRaisesRegex(ValueError, "digest"):
                worker.run_rollouts(self.lanes, self.model, [(seed, 1)], self.fail, Event())

    def test_failed_slot_can_use_fourth_reserve_and_exhaustion_still_stops(self):
        seeds = worker.PPO_POOL
        schedule = [(seeds[0], 1)]
        reserves = [[(seeds[i], i + 1)] for i in range(1, worker.PPO_RESERVES + 1)]
        self.send.side_effect = [RuntimeError("unsupported event") for _ in range(4)] + [
            [campaign_case(seeds[4], 5, 0), self.digest, "trajectory"]]
        with patch.object(rollout, "unpack", return_value=[]):
            rows = worker.run_rollouts(self.lanes, self.model, schedule, lambda *_: None, Event(), reserves=reserves)
        self.assertEqual([case["seed"] for case, _ in rows], [seeds[4]])
        self.send.reset_mock()
        self.send.side_effect = RuntimeError("unsupported event")
        with self.assertRaises(worker.TrialFailure):
            worker.run_rollouts(self.lanes, self.model, schedule, self.fail, Event(), reserves=reserves)
        self.assertEqual(self.send.call_count, 1 + worker.PPO_RESERVES)

    def test_expanded_batches_defer_cold_workers_until_the_warm_pool_shrinks(self):
        lanes = self.enterContext(worker._Lanes(("root", "build", "pin"), 4, campaign=True))
        pairs = list(zip(worker.PPO_POOL[:4], range(4)))
        reserves = [list(zip(worker.PPO_POOL[4:8], range(4, 8)))]

        def execute(counts):
            for lane, count in zip(lanes.lanes, counts, strict=True):
                lane["count"] = count
            used = []

            def send(index, request):
                used.append(index)
                return [campaign_case(*request[:3]), self.digest, "trajectory"]

            with patch.object(lanes, "send", send), patch.object(rollout, "unpack", return_value=[]):
                rows = worker.run_rollouts(lanes, self.model, pairs, lambda *_: None, Event(), reserves=reserves)
            self.assertEqual([(case["seed"], case["draw"]) for case, _ in rows], pairs)
            return set(used)

        self.assertEqual(execute([1, 2, 3, 0]), {0, 1, 2})
        self.assertEqual(execute([1, 2, 3, worker.LANE_LIMIT]), {0, 1, 2})
        self.assertEqual(execute([worker.LANE_LIMIT - 1] * 3 + [0]), {0, 1, 2, 3})
        self.assertEqual(execute([1, 2, 0, 0]), {0, 1, 2, 3})
        self.assertEqual(execute([0, 0, 0, 0]), {0, 1, 2, 3})

    def test_expanded_requests_are_explicit_and_exclusive(self):
        def read(seed, mode, *, pooled=True):
            header = [seed, 99, 0, act.MENU_VERSION, self.digest, mode]
            stream = BytesIO(json.dumps(header).encode() + b"\n" + self.weights)
            return worker.read_request(stream, allow_practice=pooled)

        train, test = worker.PPO_POOL[0], worker.PPO_HOLDOUTS[0]
        for seed, mode in ((train, rollout.VERSION), (test, worker.PPO_EVAL)):
            self.assertEqual(read(seed, mode)[0], seed)
            with self.assertRaises(ValueError):
                read(seed, mode, pooled=False)
            with self.assertRaises(ValueError):
                read(seed, worker.PRACTICE)
            with self.assertRaises(ValueError):
                campaign.frozen_request(self.fail, [seed, 99, 0, act.MENU_VERSION, self.digest, self.weights])
        for seed, mode in ((test, rollout.VERSION), (train, worker.PPO_EVAL)):
            with self.assertRaises(ValueError):
                read(seed, mode)
            with self.assertRaises(ValueError):
                campaign.training_request(self.fail, [seed, 99, 0, act.MENU_VERSION, self.digest, mode, self.weights])
        with patch("tests.check_act_pilot.play", return_value=campaign_case(test, 99, 0)) as play:
            case, digest = campaign.training_request(None, read(test, worker.PPO_EVAL))
            self.assertEqual((case["seed"], digest), (test, self.digest))
            self.assertNotIn("recorder", play.call_args.kwargs)
            self.assertNotIn("gradient", play.call_args.kwargs)

    def test_never_learn_on_evaluation_maps(self):
        for seed in (worker.PPO_HOLDOUTS[0], worker.HOLDOUTS[-1], "SPIREP500"):
            with self.assertRaises(ValueError):
                worker.run_rollouts(self.lanes, self.model, [(seed, 1)], self.fail, Event())
        for draw in (True, -1, 2**32):
            with self.assertRaises(ValueError):
                worker.run_ppo_holdout(self.lanes, self.model, draw, self.fail, Event())
        self.send.assert_not_called()

    def test_frozen_panel_preserves_order_and_reports_only_failed_trials_as_invalid(self):
        panel = worker.PPO_HOLDOUTS
        release, order = Event(), []

        def reply(index, request):
            seed = request[0]
            self.assertEqual(request[1:], [99, 0, act.MENU_VERSION, self.digest, worker.PPO_EVAL, self.weights])
            if seed == panel[0]:
                self.assertTrue(release.wait(5))
            if seed == panel[1]:
                raise RuntimeError("Native simulation stopped")
            return [campaign_case(seed, 99, 0, track=True), self.digest]

        def record(done, total, case):
            order.append((done, total, case["seed"]))
            release.set()

        self.send.side_effect = reply
        cases = worker.run_ppo_holdout(self.lanes, self.model, 99, record, Event())
        self.assertEqual(tuple(c["seed"] for c in cases), panel)
        self.assertEqual(cases[1], dict(seed=panel[1], outcome="invalid"))
        self.assertEqual(sum(c["outcome"] == "death" for c in cases), len(panel) - 1)
        self.assertEqual(order[0], (1, len(panel), panel[1]))
        self.assertEqual(self.send.call_count, len(panel))
        self.assertEqual(act.pack(self.model), self.weights)

    def test_malformed_panel_is_not_a_native_failure(self):
        progress = Mock()
        self.send.return_value = [campaign_case(worker.PPO_HOLDOUTS[0], 98, 0), self.digest]
        with self.assertRaises(ValueError):
            worker.run_ppo_holdout(self.lanes, self.model, 99, progress, Event())
        progress.assert_not_called()
