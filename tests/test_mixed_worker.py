"""Two restricted returning-player builds, one V8 schedule and replay buffer."""

from contextlib import contextmanager, nullcontext
from pathlib import Path
from threading import Event, get_ident
from unittest import TestCase
from unittest.mock import Mock, patch

from src import act_worker as worker, benchmark_worker as bridge, campaign, ppo_profile
from src.training import act_policy as act, counterfactual as cf, rollout
from tests.test_act_speed import campaign_case


class MixedWorkerTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = act.ActionPolicy(1)

    def setUp(self):
        def build(root, *, act, campaign, returning_area):
            self.assertTrue(act and campaign)
            return nullcontext((root, returning_area, returning_area + "-pin"))

        self.enterContext(patch.object(worker, "_read_lease", return_value=nullcontext()))
        self.enterContext(patch.object(worker, "CAMPAIGN_WORKERS", 2))
        self.enterContext(patch.object(bridge, "prepared", build))
        self.verify = self.enterContext(patch.object(bridge, "verify_sources"))
        self.digest = self.enterContext(patch.object(bridge, "_host_digest", side_effect=lambda d: d + "-pin"))
        self.calls = []
        self.failures = set()

        @contextmanager
        def launch(root, directory, *, act, campaign, pooled, returning_area, mixed):
            self.assertTrue(act and campaign and pooled and mixed)
            self.assertEqual(directory, returning_area)

            def send(request):
                seed, draw, network, version, digest, mode, _ = request
                self.assertEqual(version, 8)
                self.calls.append((seed, returning_area, mode))
                if seed in self.failures:
                    raise RuntimeError("unavailable")
                case = campaign_case(seed, draw, network, track=True)
                return [case, digest, "trajectory"] if mode == rollout.VERSION else [case, digest]

            yield send

        self.enterContext(patch.object(bridge, "_lane", launch))

    def test_balanced_rollouts_keep_reserves_and_replay_in_slot_order(self):
        seeds = worker.ACTION_POOL
        pairs = list(zip(seeds[:40], range(1, 41)))
        reserves = [list(zip(seeds[40:80], range(41, 81)))]
        self.failures.update(seeds[:2])
        updates = []
        thread = get_ident()

        def report(done, total, case):
            self.assertEqual(get_ident(), thread)
            updates.append((done, total))

        with (worker.prepared_mixed("root") as lanes,
              self.assertLogs(worker.__name__, level="WARNING") as log,
              patch.object(lanes, "replay_pool") as replay,
              ppo_profile.collect() as timings):
            replay.return_value.submit.return_value.result.return_value = Mock(timing=None)
            rows = worker.run_rollouts(lanes, self.model, pairs, report, Event(), reserves=reserves, critic=object())
            replay.assert_called_once()
            self.assertEqual(lanes.workers, 2)
        self.assertEqual(timings["attempts"], 42)
        self.assertEqual(len(log.output), 2)
        for i, area in enumerate(worker.MIXED_AREAS):
            self.assertTrue(any(f"Replacing {area} trial {seeds[i]} draw {i+1} " in line
                                and line.endswith(f"with {seeds[i+40]} draw {i+41}") for line in log.output))
        self.assertEqual([(row["seed"], row["draw"]) for row, _ in rows], reserves[0][:2] + pairs[2:])
        self.assertEqual(updates, [(n, 40) for n in range(1, 41)])
        self.assertCountEqual(self.calls, [(s, ("overgrowth", "underdocks")[i % 2], rollout.VERSION)
                                           for i, s in enumerate(seeds[:42])])
        self.assertEqual([c.kwargs["returning_area"] for c in self.verify.call_args_list],
                         ["overgrowth", "underdocks"])

    def test_held_out_panel_is_alternating_and_survives_invalid_cases_and_rollover(self):
        panel = worker.COMBAT_HOLDOUTS
        self.failures.add(panel[1])
        with worker.prepared_mixed("root") as lanes, patch.object(worker, "LANE_LIMIT", 3):
            rows = worker.run_ppo_holdout(lanes, self.model, 72001, lambda *_: None, Event())
        self.assertEqual([r["seed"] for r in rows], list(panel))
        self.assertEqual(rows[1], dict(seed=panel[1], outcome="invalid"))
        self.assertCountEqual(self.calls, [(s, ("overgrowth", "underdocks")[i % 2], worker.PPO_EVAL)
                                           for i, s in enumerate(panel)])

    def test_failed_rollout_exhausts_only_its_own_reserves(self):
        seeds = worker.ACTION_POOL
        self.failures.update(seeds[1:6:2])
        pairs = list(zip(seeds[:6], range(6)))
        with (worker.prepared_mixed("root") as lanes, patch.object(rollout, "unpack", return_value=[]),
              self.assertRaises(worker.TrialFailure) as error):
            worker.run_rollouts(lanes, self.model, pairs[:2], lambda *_: None, Event(),
                                reserves=[pairs[2:4], pairs[4:]])
        self.assertEqual((error.exception.seed, error.exception.draw), pairs[5])
        self.assertEqual([seed for seed, area, _ in self.calls if area == "underdocks"], list(seeds[1:6:2]))
        self.assertTrue(set(seed for seed, _, _ in self.calls).isdisjoint(seeds[2:6:2]))

    def test_cancelled_batch_does_not_start_any_lanes(self):
        stop = Event()
        stop.set()
        with worker.prepared_mixed("root") as lanes, self.assertRaises(InterruptedError):
            worker.run_rollouts(lanes, self.model, list(zip(worker.ACTION_POOL[:2], range(2))), self.fail, stop)
        self.assertFalse(self.calls)

    def test_missed_target_releases_capacity_but_real_replay_reserves_two_games(self):
        request = ["seed", 2, 0, act.V10_VERSION, "digest", cf.V10, b"actor"]
        with (worker.prepared_mixed("root") as lanes, patch.object(worker, "LANE_LIMIT", 4),
              patch.object(bridge, "_lane") as launch):
            send = launch.return_value.__enter__.return_value
            send.side_effect = [[{}, "digest", "base", alt] for alt in ([], ["played"], [], None)]
            lanes.send(0, request)
            self.assertEqual(lanes.lanes[0]["count"], 1)
            lanes.send(0, request)
            self.assertEqual(lanes.lanes[0]["count"], 3)
            lanes.send(0, request)
            self.assertEqual(launch.call_count, 2)
            self.assertEqual(lanes.lanes[0]["count"], 1)
            lanes.send(0, request)
            self.assertEqual(lanes.lanes[0]["count"], 3)

    def test_profiled_pair_preserves_trajectory_and_counts_only_completed_games(self):
        schedule = list(zip(worker.ACTION_POOL[:2], range(2)))
        phase = dict(simulation=1, encoding=.1, inference=.2, packet=.1)
        with (worker.prepared_mixed("root") as lanes, patch.object(lanes, "replay_pool") as replay,
              patch.object(bridge, "_lane") as launch, ppo_profile.collect()):
            def reply(request):
                seed, draw, slot, _, digest, _, _ = request
                return [campaign_case(seed, draw, slot, track=True), digest, "packet",
                        ["alt"] if draw else [], [phase, phase] if draw else [phase]]
            launch.return_value.__enter__.return_value.side_effect = reply
            replay.return_value.submit.return_value.result.return_value = Mock(timing=None)
            worker.run_rollouts(lanes, self.model, schedule, lambda *_: None, Event(),
                                critic=object(), pairs_per_area=1)
            calls = {c.args[1]["draw"]: c.kwargs for c in replay.return_value.submit.call_args_list}
            self.assertEqual(calls[0]["paired"], [])
            self.assertEqual(calls[1]["paired"], ["alt"])
            self.assertEqual(calls[0]["timing"]["simulation"], 1)
            self.assertEqual(calls[1]["timing"]["simulation"], 2)
            self.assertEqual(sorted(lane["count"] for lane in lanes.lanes), [1, 2])

    def test_failed_alternative_retires_only_its_worker_and_preserves_control(self):
        schedule = list(zip(worker.ACTION_POOL[:4], range(4)))
        with (worker.prepared_mixed("root") as lanes, patch.object(lanes, "replay_pool") as replay,
              patch.object(lanes, "send") as send, patch.object(lanes, "recycle") as recycle):
            def reply(index, request):
                seed, draw, slot, _, digest, mode, _ = request
                self.assertEqual(index, draw % 2)
                self.assertEqual(mode, cf.VERSION if draw < 2 else rollout.VERSION)
                result = [campaign_case(seed, draw, slot, track=True), digest, "packet"]
                return result + ([None] if draw == 0 else [[]] if draw == 1 else [])
            send.side_effect = reply
            rows = worker.run_rollouts(lanes, self.model, schedule, lambda *_: None, Event(),
                                       critic=object(), pairs_per_area=1)
            self.assertEqual([case["draw"] for case, _ in rows], list(range(4)))
            recycle.assert_called_once()
            self.assertEqual(recycle.call_args.args[0], 0)
            options = {c.args[1]["draw"]: c.kwargs for c in replay.return_value.submit.call_args_list}
            self.assertEqual(options, {0: {"paired": None}, 1: {"paired": []}, 2: {}, 3: {}})
            for count in (True, -1, 3):
                with self.assertRaises(ValueError):
                    worker.run_rollouts(lanes, self.model, schedule, self.fail, Event(),
                                        critic=object(), pairs_per_area=count)

    def test_prompt_schedule_has_separate_transport_and_replay_version(self):
        schedule = list(zip(worker.ACTION_POOL[:4], range(4)))
        with (worker.prepared_mixed("root") as lanes, patch.object(lanes, "replay_pool") as replay,
              patch.object(lanes, "send") as send):
            def reply(index, request):
                seed, draw, slot, _, digest, mode, _ = request
                self.assertEqual(mode, cf.PROMPTS if draw < 2 else rollout.VERSION)
                result = [campaign_case(seed, draw, slot, track=True), digest, "packet"]
                return result + ([[]] if draw < 2 else [])
            send.side_effect = reply
            with self.assertRaises(ValueError):
                worker.run_rollouts(lanes, self.model, schedule, self.fail, Event(),
                                    critic=object(), pairs_per_area=1, pair_version="invalid")
            send.assert_not_called()
            worker.run_rollouts(lanes, self.model, schedule, lambda *_: None, Event(),
                                critic=object(), pairs_per_area=1, pair_version=cf.PROMPTS)
            options = {c.args[1]["draw"]: c.kwargs for c in replay.return_value.submit.call_args_list}
            prompt = {"paired": [], "pair_version": cf.PROMPTS}
            self.assertEqual(options, {0: prompt, 1: prompt, 2: {}, 3: {}})

    def test_reject_wrong_policy_maps_modes_and_changed_build_before_dispatch(self):
        pairs = list(zip(worker.ACTION_POOL[:2], range(2)))
        with worker.prepared_mixed("root") as lanes:
            for actor, schedule in ((act.CombatPolicy(4), pairs), (self.model, pairs[:1]),
                                    (self.model, list(zip(worker.TRAINING_POOL[:2], range(2))))):
                with self.assertRaises(ValueError):
                    worker.run_rollouts(lanes, actor, schedule, self.fail, Event())
            with self.assertRaises(ValueError):
                worker.run_ppo_holdout(lanes, self.model, worker.PPO_GROUP_DRAW, self.fail, Event(),
                                       independent=True, group=1, per_group=50)
            self.digest.side_effect = ["overgrowth-pin", "wrong-pin"]
            with self.assertRaisesRegex(ValueError, "changed"):
                worker.run_rollouts(lanes, self.model, pairs, self.fail, Event())
        self.assertFalse(self.calls)

    def test_mixed_child_only_admits_expanded_v8_and_recurring_panel(self):
        def fake_worker(engine, dll, host, process, **options):
            process(None, nullcontext)

        with (patch.object(bridge, "_restrict"), patch.object(bridge, "runtime_paths", return_value=(None, None)),
              patch.object(bridge, "run_worker", fake_worker), patch.object(worker, "read_request") as read,
              patch.object(campaign, "training_request") as play, patch.object(campaign, "profiled_request") as profile):
            for seed, version, extension in ((worker.TRAINING_POOL[0], 8, rollout.VERSION),
                                             (worker.ACTION_POOL[0], 7, rollout.VERSION),
                                             (worker.COMBAT_TEST_MAPS[0], 8, worker.PPO_TEST),
                                             (worker.COMBAT_HOLDOUTS[1], 8, rollout.VERSION),
                                             (worker.ACTION_POOL[0], 8, worker.PPO_EVAL)):
                read.side_effect = [[seed, 1, 0, version, "digest", extension, b"payload"], None]
                with self.subTest(seed=seed, extension=extension), self.assertRaisesRegex(ValueError, "mixed"):
                    bridge._child(None, Path("build"), None, act=True, pooled=True, campaign=True,
                                  returning_area="overgrowth", mixed=True)
            play.assert_not_called()
            profile.assert_not_called()
            train = [worker.ACTION_POOL[0], 1, 0, 8, "digest", rollout.VERSION, b"payload"]
            panel = [worker.COMBAT_HOLDOUTS[0], 72001, 0, 8, "digest", worker.PPO_EVAL, b"payload"]
            read.side_effect = [train, panel, None]
            play.return_value = profile.return_value = []
            with patch.dict(bridge.os.environ, SPIRE_PPO_TIMING="1"), patch("builtins.print"):
                bridge._child(None, Path("build"), None, act=True, pooled=True, campaign=True,
                              returning_area="overgrowth", mixed=True)
            profile.assert_called_once_with(None, train)
            play.assert_called_once_with(None, panel)
