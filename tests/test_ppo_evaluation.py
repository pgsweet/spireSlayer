"""Independent evaluation never trains, replaces a map or accepts a partial panel."""

from contextlib import nullcontext, redirect_stdout
from hashlib import sha256
from io import BytesIO, StringIO
import json
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from src import act_worker as worker, benchmark_worker as bridge, campaign
from src import ppo_checkpoint as store, ppo_evaluation as evaluation
from src.training import act_policy as act, rollout
from tests.test_act_speed import campaign_case


def boss_case(seed, draw, *, win):
    case = campaign_case(seed, draw, 0)
    first = case["acts"][0]
    case["acts"] = []
    for i in (1, 2, 3):
        cleared = i < 3 or win
        route = [dict(row=j, col=3, point_type="Boss" if j == 17 - i else "Monster")
                 for j in range(1, 18 - i)]
        case["acts"].append(dict(first, act=i, boss=f"B{i}", cleared=cleared, route=route,
                                 hp=12 if cleared else 0, steps=i * 30))
    case.update(outcome="victory" if win else "death", hp=case["acts"][-1]["hp"], steps=90)
    return campaign.training_case(case)


class IndependentTests(TestCase):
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

    def test_v5_uses_own_payload_and_cannot_enter_hybrid_practice(self):
        model = act.AttentionPolicy(45)
        weights = act.pack(model)
        self.assertEqual(worker.payload_version(weights), 5)
        header = [worker.PPO_TEST_MAPS[0], worker.PPO_TEST_DRAWS[0], 0, 5,
                  sha256(weights).hexdigest(), worker.PPO_TEST]
        packet = BytesIO(json.dumps(header).encode() + b"\n" + weights)
        self.assertEqual(worker.read_request(packet, allow_practice=True), [*header, weights])
        header[0], header[5] = worker.TRAINING_POOL[0], worker.PRACTICE
        with self.assertRaisesRegex(ValueError, "header"):
            worker.read_request(BytesIO(json.dumps(header).encode() + b"\n" + weights), allow_practice=True)

    def test_panel_is_separate_at_request_validation_and_training_boundaries(self):
        maps, draws = worker.PPO_TEST_MAPS, worker.PPO_TEST_DRAWS
        self.assertEqual(len(set(maps)), 200)
        self.assertEqual(len(set(draws)), 2)
        other = worker.TRAINING_POOL + worker.HOLDOUTS + worker.PPO_POOL + worker.PPO_HOLDOUTS
        self.assertTrue(set(maps).isdisjoint(other))
        self.assertTrue(set(draws).isdisjoint((store.CAMPAIGN_DRAW, 71001, 71002)))

        def read(seed, draw, mode, *, pooled=True):
            header = [seed, draw, 0, act.MENU_VERSION, self.digest, mode]
            return worker.read_request(BytesIO(json.dumps(header).encode() + b"\n" + self.weights),
                                       allow_practice=pooled)

        seed, draw = maps[0], draws[0]
        for s, d, mode in ((seed, draw, worker.PPO_EVAL), (seed, draw, rollout.VERSION),
                           (seed, draw, worker.PRACTICE), (seed, store.CAMPAIGN_DRAW, worker.PPO_TEST),
                           (worker.PPO_HOLDOUTS[0], draw, worker.PPO_TEST),
                           (worker.PPO_POOL[0], draw, worker.PPO_TEST), ("SPIREY200", draw, worker.PPO_TEST)):
            with self.assertRaises(ValueError):
                read(s, d, mode)
            with self.assertRaises(ValueError):
                campaign.training_request(self.fail, [s, d, 0, act.MENU_VERSION, self.digest, mode, self.weights])
        with self.assertRaises(ValueError):
            read(seed, draw, worker.PPO_TEST, pooled=False)
        with self.assertRaises(ValueError):
            worker.run_rollouts(self.lanes, self.model, [(seed, draw)], self.fail, Event())
        with self.assertRaises(ValueError):
            worker.run_ppo_holdout(self.lanes, self.model, 72001, self.fail, Event(), independent=True)
        self.send.assert_not_called()
        for s, d in ((seed, draw), (maps[-1], draws[-1])):
            with patch("tests.check_act_pilot.play", return_value=campaign_case(s, d, 0)) as play:
                case, digest = campaign.training_request(None, read(s, d, worker.PPO_TEST))
            self.assertEqual((case["seed"], case["draw"], digest), (s, d, self.digest))
            self.assertNotIn("recorder", play.call_args.kwargs)
            self.assertNotIn("gradient", play.call_args.kwargs)
            worker.validate_case(case, ppo_eval=True, independent=True)
            for options in ({}, {"ppo": True}, {"ppo_eval": True}, {"independent": True}):
                with self.assertRaises(ValueError):
                    worker.validate_case(case, **options)

    def test_v7_adds_disjoint_training_and_evaluation_maps_with_two_fixed_draws(self):
        panels = (worker.COMBAT_POOL, worker.COMBAT_HOLDOUTS, worker.COMBAT_TEST_MAPS,
                  worker.TRAINING_POOL, worker.HOLDOUTS)
        self.assertEqual(list(map(len, panels)), [2000, 100, 500, 20, 50])
        self.assertEqual(len(set().union(*panels)), sum(map(len, panels)))
        self.assertEqual(worker.COMBAT_TEST_MAPS[:200], worker.PPO_TEST_MAPS)
        model = act.CombatPolicy(45)
        payload = act.pack(model)
        self.assertEqual(worker.payload_version(payload), 7)
        for panel, mode in zip(panels, (rollout.VERSION, worker.PPO_EVAL, worker.PPO_TEST)):
            header = [panel[-1], worker.PPO_TEST_DRAWS[0], 0, 7, sha256(payload).hexdigest(), mode]
            self.assertEqual(worker.read_request(BytesIO(json.dumps(header).encode() + b"\n" + payload),
                                                 allow_practice=True), [*header, payload])
            self.assertFalse(worker._valid_extension([*header[:3], 6, *header[4:]]))
            for other in (rollout.VERSION, worker.PPO_EVAL, worker.PPO_TEST, worker.PRACTICE):
                if other != mode:
                    self.assertFalse(worker._valid_extension([*header[:-1], other]))

        def send(index, request):
            seed, draw = request[:2]
            return [campaign_case(seed, draw, 0), request[4]]

        self.send.side_effect = send
        with (patch.object(store.Checkpoints, "load_actor", return_value=(17, 25, model)),
              patch.object(worker, "prepared", return_value=nullcontext(self.lanes))):
            result = evaluation.evaluate("root", evaluation.RUNS)
        self.assertEqual(self.send.call_count, 1000)
        self.assertEqual(result["valid_on_both_draws"], 500)
        self.assertEqual(result["total"]["valid"], 1000)
        self.assertEqual(result["common_200"]["valid"], 400)

    def test_v8_isolates_fresh_panel_and_expanded_pool(self):
        panels = (worker.ACTION_POOL, worker.COMBAT_HOLDOUTS, worker.COMBAT_TEST_MAPS,
                  worker.FRESH_MAPS, worker.TRAINING_POOL, worker.HOLDOUTS)
        self.assertEqual(list(map(len, panels)), [8000, 100, 500, 500, 20, 50])
        self.assertEqual(len(set().union(*panels)), sum(map(len, panels)))
        self.assertEqual(worker.ACTION_POOL[:2000], worker.COMBAT_POOL)
        model = act.ActionPolicy(4)
        data = act.pack(model)
        self.assertEqual(worker.payload_version(data), 8)
        for panel, mode in ((worker.ACTION_POOL, rollout.VERSION), (worker.FRESH_MAPS, worker.PPO_TEST)):
            header = [panel[-1], worker.PPO_TEST_DRAWS[0], 0, 8, sha256(data).hexdigest(), mode]
            self.assertTrue(worker._valid_extension(header))
            self.assertFalse(worker._valid_extension([*header[:3], 7, *header[4:]]))
            self.assertEqual(worker.read_request(BytesIO(json.dumps(header).encode() + b"\n" + data),
                                                 allow_practice=True), [*header, data])
            for other in (rollout.VERSION, worker.PPO_EVAL, worker.PPO_TEST, worker.PRACTICE):
                if other != mode:
                    self.assertFalse(worker._valid_extension([*header[:-1], other]))
        with self.assertRaises(ValueError):
            worker.run_ppo_holdout(self.lanes, act.CombatPolicy(5), 73001, self.fail,
                                   Event(), independent=True, fresh=True)
        self.send.side_effect = lambda i, request: [campaign_case(*request[:2], 0), request[4]]
        with (patch.object(store.Checkpoints, "load_actor", return_value=(17, 25, model)),
              patch.object(worker, "prepared", return_value=nullcontext(self.lanes))):
            result = evaluation.evaluate("root", evaluation.RUNS, fresh=True)
        self.assertEqual(result["total"]["valid"], 1000)
        self.assertIsNone(result["common_200"])
        self.assertEqual({call.args[1][0] for call in self.send.call_args_list}, set(worker.FRESH_MAPS))

    def test_v8_schedule_keeps_reserves_unique_and_rejects_evaluation_data(self):
        late = worker.ACTION_POOL[-20:]
        history = [{"_late": {2: [], 3: list(late)}, "_practice": {3: [late[2]]}}] * 2
        def schedule():
            return [store.schedule(15, 3, i, history=history, context=True, combat=True, action=True)
                    for i in range(worker.PPO_RESERVES + 1)]
        rounds = schedule()
        self.assertEqual(rounds, schedule())
        self.assertEqual(rounds[0][0][0], late[2])
        self.assertLessEqual({s for s, _ in rounds[0][:8]}, set(late))
        seeds = {s for batch in rounds for s, _ in batch}
        self.assertEqual(len(seeds), 320)
        self.assertTrue(seeds <= set(worker.ACTION_POOL))
        self.assertEqual(len({d for batch in rounds for _, d in batch}), 320)
        cases = [campaign_case(seed, draw, 0) for seed, draw in rounds[0]]
        self.assertEqual(store.validate_batch(15, 3, 0, cases, history=history, context=True, combat=True,
                                              action=True), dict(curriculum=8, replacements=0))
        history[-1] = {"_late": {2: [], 3: [worker.FRESH_MAPS[-1]]}}
        with self.assertRaises(ValueError):
            schedule()

    def test_v7_reuses_at_most_eight_act_three_maps_and_keeps_reserves_disjoint(self):
        late = worker.COMBAT_POOL[501:521]
        history = [{"_late": {2: list(late), 3: list(late[:12])}, "_practice": {3: [late[0]]}}] * 2

        def batches():
            return [store.schedule(15, 3, i, history=history, context=True, combat=True)
                    for i in range(worker.PPO_RESERVES + 1)]

        rounds = batches()
        self.assertEqual(rounds, batches())
        first = [seed for seed, _ in rounds[0]]
        self.assertEqual(first[0], late[0])
        self.assertLessEqual(set(first[:8]), set(late[:12]))
        self.assertEqual(len({seed for batch in rounds for seed, _ in batch}), 320)
        self.assertEqual(len({draw for batch in rounds for _, draw in batch}), 320)
        cases = [campaign_case(seed, draw, 0) for seed, draw in rounds[0]]
        counts = store.validate_batch(15, 3, 0, cases, history=history, context=True, combat=True)
        self.assertEqual(counts, dict(curriculum=8, replacements=0))
        with self.assertRaises(ValueError):
            store.validate_batch(15, 3, 0, cases, history=history, context=True)
        history[-1] = {"_late": {2: [], 3: [worker.COMBAT_TEST_MAPS[-1]]}}
        with self.assertRaises(ValueError):
            batches()

    def test_missing_or_duplicate_maps_are_never_reported_as_complete(self):
        seeds, draw = worker.PPO_TEST_MAPS, worker.PPO_TEST_DRAWS[0]
        cases = [campaign_case(s, draw, 0) for s in seeds]
        for rows in (cases[:-1], cases[1:] + [cases[1]]):
            with patch.object(worker, "_run_trials", return_value=rows), self.assertRaisesRegex(ValueError, "panel"):
                worker.run_ppo_holdout(self.lanes, self.model, draw, self.fail, Event(), independent=True)

    def test_unverified_result_reports_bounded_reason_then_terminates_the_child(self):
        seed, draw = worker.PPO_TEST_MAPS[0], worker.PPO_TEST_DRAWS[0]
        header = [seed, draw, 0, act.MENU_VERSION, self.digest, worker.PPO_TEST]
        packet = json.dumps(header).encode() + b"\n" + self.weights
        stream, output = BytesIO(2 * packet), StringIO()

        def fake_worker(engine, dll, host, process, **options):
            process(None, nullcontext)

        with (patch.object(bridge, "_restrict"), patch.object(bridge, "runtime_paths", return_value=(None, None)),
              patch.object(bridge, "run_worker", fake_worker), patch.object(bridge.sys, "stdin", SimpleNamespace(buffer=stream)),
              patch("tests.check_act_pilot.play", side_effect=RuntimeError("run_step: Concurrent prompts\nprivate trace")),
              redirect_stdout(output), self.assertRaises(worker.EvaluationFailure)):
            bridge._child(None, Path("build"), None, act=True, pooled=True, campaign=True)
        self.assertEqual(stream.tell(), len(packet))
        self.assertEqual(json.loads(output.getvalue()), [
            dict(seed=seed, draw=draw, outcome="invalid", reason="concurrent_prompts"), self.digest])
        header[4] = "0" * 64
        with self.assertRaisesRegex(ValueError, "digest"):
            campaign.training_request(self.fail, [*header, self.weights])

    def test_read_only_two_draw_summary_keeps_failures_out_of_funnel(self):
        seeds, draws = worker.PPO_TEST_MAPS, worker.PPO_TEST_DRAWS

        def send(index, request):
            seed, draw = request[:2]
            self.assertEqual(request[2:], [0, act.MENU_VERSION, self.digest, worker.PPO_TEST, self.weights])
            if seed == seeds[0] and draw == draws[0]:
                raise RuntimeError("private native error")
            if seed == seeds[1] and draw == draws[1]:
                return [dict(seed=seed, draw=draw, outcome="invalid", reason="concurrent_prompts"), self.digest]
            if seed == seeds[2]:
                return [boss_case(seed, draw, win=draw == draws[1]), self.digest]
            return [campaign_case(seed, draw, 0), self.digest]

        self.send.side_effect = send
        with (patch.object(store.Checkpoints, "load_actor", return_value=(17, 1500, self.model)) as load,
              patch.object(worker, "prepared", return_value=nullcontext(self.lanes)) as prepare,
              patch.object(self.lanes, "recycle", wraps=self.lanes.recycle) as recycle):
            report = evaluation.evaluate("root", evaluation.RUNS, run_id=17, update=1500)
        prepare.assert_called_once_with("root", campaign=True)
        load.assert_called_once_with(17, 1500)
        self.assertEqual(self.send.call_count, 400)
        self.assertEqual(recycle.call_count, 2)
        self.assertEqual(report["maps"], 200)
        self.assertEqual(report["valid_on_both_draws"], 198)
        self.assertEqual(report["actor_sha256"], self.digest)
        self.assertEqual([draw["valid"] for draw in report["draws"]], [199, 199])
        self.assertEqual([draw["victories"] for draw in report["draws"]], [0, 1])
        self.assertEqual(report["total"]["valid"], 398)
        self.assertEqual(report["total"]["invalid"], 2)
        self.assertEqual(report["total"]["victories"], 1)
        self.assertEqual(report["total"]["acts"][0]["deaths"], {"Monster": 396})
        self.assertEqual(report["total"]["acts"][2],
                         dict(act=3, entered=2, reached_boss=2, cleared=1, deaths={"Boss": 1},
                              bosses={"B3": dict(attempts=2, wins=1)}))
        self.assertEqual(report["failures"][1]["reason"], "concurrent_prompts")
        self.assertNotIn("private native error", json.dumps(report, allow_nan=False))
        self.assertEqual(act.pack(self.model), self.weights)

    def test_malformed_reply_is_fatal_and_cancellation_stops_the_panel(self):
        seed, draw = worker.PPO_TEST_MAPS[0], worker.PPO_TEST_DRAWS[0]
        bad = dict(seed=seed, draw=draw, outcome="invalid", reason="unexpected")
        for row in (bad, dict(bad, reason="concurrent_prompts", draw=draw + 1),
                    campaign_case(seed, draw, 1), campaign_case(worker.PPO_HOLDOUTS[0], draw, 0)):
            with self.subTest(row=row), self.assertRaises(ValueError):
                self.send.return_value = [row, self.digest]
                worker.run_ppo_holdout(self.lanes, self.model, draw, self.fail, Event(), independent=True)
        with self.assertRaises(InterruptedError):
            stopped = Event()
            stopped.set()
            worker.run_ppo_holdout(self.lanes, self.model, draw, self.fail, stopped, independent=True)
