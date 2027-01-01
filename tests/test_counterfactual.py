"""One alternate action only, exact prefix, verified outcomes and legal credit."""

from dataclasses import replace
from hashlib import sha256
from io import BytesIO
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from src import act_worker as worker, campaign
from src.training import act_policy, counterfactual as cf, ppo
from tests.check_learning import _drift, _prediction_error, _reset_variants, comparison_modes
from tests.analyze_learning import _paired


class PairTests(TestCase):
    def test_prompt_sampling_uses_only_nonforced_occurrence_act_and_kind(self):
        with patch.object(cf, "target", return_value=cf.Target("rest_choice", None, 1)):
            pick = cf.Intervention(4, cf.PROMPTS)
            self.assertFalse(pick.matches(0, 0, "combat_action"))
            self.assertFalse(pick.matches(1, 0, "rest_choice"))
            self.assertFalse(pick.matches(2, 1, "card_choice"))
            self.assertTrue(pick.matches(3, 1, "rest_choice"))
            self.assertFalse(pick.matches(4, 1, "rest_choice"))
            # Replay uses the pinned index. Later rest prompts never retarget it.
            self.assertFalse(pick.matches(1, 0, "rest_choice"))
            self.assertTrue(pick.matches(3, 1, "rest_choice"))
        with patch.object(cf, "target", return_value=cf.Target("combat_action", 2, 0)):
            pick = cf.Intervention(3, cf.PROMPTS)
            self.assertFalse(pick.matches(0, 0, "combat_action"))
            self.assertFalse(pick.matches(1, 1, "combat_action"))
            self.assertFalse(pick.matches(2, 2, "card_choice"))
            self.assertTrue(pick.matches(3, 2, "combat_action"))
        with self.assertRaises(ValueError):
            cf.Intervention(0, "unknown")
        self.assertEqual(cf.target(53), cf.target(53))
        self.assertEqual({(cf.target(i).kind, cf.target(i).act) for i in range(80)},
                         {("rest_choice", None), ("combat_action", 1), ("combat_action", 2)})

    def test_prompt_evidence_needs_the_preselected_prompt_and_its_own_checksum(self):
        case = dict(draw=12, seed="map", trace_sha256="a"*64, fitness=1100, clears=0)
        alt = dict(case, trace_sha256="b"*64, fitness=1500, clears=1)
        def frame(kind):
            return dict(observation=dict(run=dict(act_index=0), decision=dict(kind=kind),
                                         visible=dict(current_hp=70, max_hp=70)))
        action, other = "choose_rest:HEAL", "choose_rest:SMITH"
        path = [(frame("combat_action"), "A", 1), (frame("rest_choice"), action, 1099)]
        replay = [path[0], (path[1][0], other, 1499)]
        trace = "f"*64
        self.enterContext(patch.object(cf, "target", return_value=cf.Target("rest_choice", None, 0)))
        self.enterContext(patch.object(worker, "validate_case"))
        self.enterContext(patch.object(act_policy, "encode_act", return_value=SimpleNamespace(slots=(action, other))))
        self.enterContext(patch("src.training.rollout.unpack", return_value=replay))
        def verify(rows, packet):
            return cf.verify(case, "weights", None, rows, packet, version=cf.PROMPTS)
        self.assertIsNone(verify(path[:1], []))
        self.assertIsNone(verify(path, None))
        with self.assertRaises(ValueError):
            verify(path, [])
        packet = [alt, [], trace, cf.binding(case, alt, "weights", trace)]
        with self.assertRaises(ValueError):
            verify(path, packet)
        packet[-1] = cf.binding(case, alt, "weights", trace, version=cf.PROMPTS)
        with self.assertRaises(ValueError):
            verify(path[:1], packet)
        pair = verify(path, packet)
        self.assertEqual((pair.index, pair.delta, pair.other), (1, -400, 1))
        self.assertEqual(pair.details, dict(act=1, hp=70, maximum=70, chosen=action, alternative=other,
                                            clears=0, other_clears=1, other_trace="b"*64, other_fitness=1500))

    def test_paired_combat_uses_verified_fight_result_and_room_at_decision(self):
        stage = dict(route=[dict(point_type="Monster"), dict(point_type="Elite")])
        case = dict(draw=12, seed="map", trace_sha256="a"*64, fitness=1100, clears=1, acts=[{}, stage])
        alt = dict(case, trace_sha256="b"*64, fitness=1500, acts=[{}, dict(route=stage["route"] + [{}])])
        frame = dict(observation=dict(run=dict(act_index=1), decision=dict(kind="combat_action"),
                                      visible=dict(current_hp=20, max_hp=70, floor=3)))
        def replay(*args, outcomes):
            outcomes.append((1,))
            return [(frame, "B", 1500)]
        self.enterContext(patch.object(cf, "target", return_value=cf.Target("combat_action", 1, 0)))
        self.enterContext(patch.object(worker, "validate_case"))
        self.enterContext(patch.object(act_policy, "encode_act", return_value=SimpleNamespace(slots=("A", "B"))))
        self.enterContext(patch("src.training.rollout.unpack", side_effect=replay))
        trace = "c"*64
        pkt = [alt, [], trace, cf.binding(case, alt, "weights", trace, version=cf.PROMPTS)]
        def verify(won):
            return cf.verify(case, "weights", None, [(frame, "A", 1100)], pkt,
                             version=cf.PROMPTS, outcomes=[(won,)])
        details = verify(0).details
        self.assertEqual((details["room"], details["fight"], details["other_fight"]), ("Elite", 0, 1))
        with self.assertRaisesRegex(ValueError, "fight outcome"):
            verify(-1)
        alt["acts"][1]["route"][1] = dict(point_type="Monster")
        with self.assertRaisesRegex(ValueError, "route"):
            verify(0)

    def test_rate_comparison_keeps_control_and_omits_unrelated_learners(self):
        self.assertEqual(comparison_modes(True), ("control", "rate"))
        self.assertEqual(comparison_modes(False), ("control", "rate", "outcomes", "branches"))

    def test_drift_requires_a_change_beyond_tied_best_actions(self):
        # The collector and the learner can break a numerical tie differently.
        a = np.array([[.5, .5, 0.], [.4, .4, .2], [.3, .2, .5]])
        b = np.array([[.5 - 1e-15, .5 + 1e-15, 0.], [.2, .5, .3], [.5, .3, .2]])
        with patch("tests.check_learning.attention.Batch", return_value=SimpleNamespace(old=a, probs=b)):
            report = _drift(None, [SimpleNamespace(samples=[None] * 3)])
        self.assertAlmostEqual(report["mean_tv"], .5 / 3)
        self.assertEqual(report["top_change"], 1 / 3)

    def test_prediction_probe_masks_missing_targets_and_respects_fractional_hp(self):
        from src.training import ppo_net
        from tests.test_ppo_math import frames
        model = ppo.upgrade_turn(ppo.initialize(act_policy.ActionPolicy(14)))
        menu = frames()[-1]
        sample = ppo_net.encode(model, menu, menu["legal_actions"][0]["action_id"])
        path = SimpleNamespace(samples=[sample], outcomes=[(-1, 1, 0, .25, 1, 1, .5)])
        for condition in (False, True):
            report = _prediction_error(model, [path], conditioned=condition)
            self.assertIsNone(report["fight"])
            self.assertEqual(report["hp"], .0625)
            self.assertEqual(report["act"], .25)
            self.assertEqual(report["progress"], 0.)

    def test_matched_counts_exclude_missing_games_on_every_side(self):
        control = dict(a=(1, False), b=(0, False), c=(2, True), invalid_other=(3, True))
        other = dict(a=(0, False), b=(3, True), c=(2, False), invalid_control=(0, False))
        before, after = _paired({"control": control, "branches": other})
        self.assertEqual((before["common"], after["common"]), (3, 3))
        self.assertEqual(before["clears"], [2, 1, 0])
        self.assertEqual(after["clears"], [2, 2, 1])
        self.assertEqual((after["gained_vs_control"], after["lost_vs_control"]), (1, 1))
        with self.assertRaises(ValueError):
            list(_paired({"control": control, "missing": {}}))

    def test_rng_is_separate_and_replay_requires_state_actions_and_same_choice(self):
        trace = sha256(b"frozen")
        for changed in (dict(trace=sha256(b"other")), dict(slots=("x", "a", "b")), dict(action="b")):
            fork = cf.Intervention(5)
            original = dict(trace=trace, slots=(None, "a", "b"), action="a")
            self.assertEqual(fork.choose(**original), "a")
            with self.assertRaisesRegex(ValueError, "diverged"):
                fork.choose(**(original | changed))
            self.assertEqual(fork.choose(**original), "b")
            with self.assertRaisesRegex(ValueError, "diverged"):
                fork.choose(**original)
        self.assertEqual(cf.position(5), cf.position(5))
        self.assertGreater(len({cf.position(i) for i in range(10)}), 1)

    def test_v10_following_rollout_reuses_only_the_identical_training_snapshot(self):
        from src.training import rollout
        weights = act_policy.pack(act_policy.V10Policy(5))
        first = [worker.ACTION_POOL[0], 7, 0, act_policy.V10_VERSION, sha256(weights).hexdigest(), cf.V10, weights]
        second = [worker.ACTION_POOL[1], 8, *first[2:5], rollout.VERSION, weights]
        stream = BytesIO()
        cached = worker.write_request(stream, first)
        offset = stream.tell()
        worker.write_request(stream, second, cached)
        self.assertLess(stream.tell() - offset, 512)
        stream.seek(0)
        previous = worker.read_request(stream, allow_practice=True)
        current = worker.read_request(stream, allow_practice=True, previous=previous)
        self.assertEqual(current, second)
        self.assertIs(current[-1], previous[-1])
        worker.validate_mixed_request(current)
        for index, value in ((3, act_policy.ACTION_VERSION), (4, "0"*64), (5, worker.PPO_EVAL), (5, cf.PROMPTS)):
            stale = previous.copy()
            stale[index] = value
            stream.seek(offset)
            with self.assertRaises(ValueError):
                worker.read_request(stream, allow_practice=True, previous=stale)

    def test_paired_protocol_excludes_panels_and_legacy_versions(self):
        for version in cf.VERSIONS:
            model = act_policy.V10Policy(1) if version in cf.V10_PROTOCOLS else act_policy.ActionPolicy(1)
            weights = act_policy.pack(model)
            req = [worker.ACTION_POOL[0], 3, 0, act_policy.version(model), sha256(weights).hexdigest(),
                   version, weights]
            stream = BytesIO()
            worker.write_request(stream, req)
            stream.seek(0)
            self.assertEqual(worker.read_request(stream, allow_practice=True), req)
            worker.validate_mixed_request(req)
            wrong = act_policy.ACTION_VERSION if version in cf.V10_PROTOCOLS else act_policy.V10_VERSION
            for key, value in ((0, worker.COMBAT_HOLDOUTS[0]), (0, worker.FRESH_MAPS[0]), (2, 1),
                               (1, -1), (1, True), (3, act_policy.COMBAT_VERSION), (5, "unknown"), (3, wrong)):
                bad = req.copy()
                bad[key] = value
                with self.assertRaises(ValueError):
                    campaign.paired_request(self.fail, bad)

    def test_terminal_credit_is_bounded_antisymmetric_and_local(self):
        sample = SimpleNamespace(mask=np.array([True, False, True]), action=0)
        pair = cf.Contrast(1, 2, 1000, "combat_action", "f"*64)
        data = ppo.Prepared("", np.zeros(1), [sample] * 3, [0, 0, 1000], [], (), contrast=pair)
        result = cf.coefficients([data], 1000.)
        self.assertEqual(np.count_nonzero(result), 2)
        self.assertGreater(result[1, 0], 0)
        self.assertLess(result[1, 0], 4)
        self.assertEqual(result[1, 0], -result[1, 2])
        data.contrast = replace(data.contrast, delta=-1000)
        np.testing.assert_array_equal(cf.coefficients([data], 1000.), -result)
        data.contrast = replace(data.contrast, delta=0)
        np.testing.assert_array_equal(cf.coefficients([data], 1000.), 0.)
        for changes in (dict(index=-1), dict(other=1), dict(other=0), dict(delta=False)):
            data.contrast = replace(pair, **changes)
            with self.assertRaises(ValueError):
                cf.coefficients([data], 1000.)

    def test_verification_rejects_crossed_trials_and_different_prefixes(self):
        case = dict(draw=1, seed="map", trace_sha256="a"*64, fitness=1200)
        alt = dict(case, trace_sha256="b"*64, fitness=1100)
        frame = dict(observation=dict(run=dict(act_index=0), decision=dict(kind="menu")))
        first = [(frame, "A", 0), (frame, "A", 1200)]
        second = [(frame, "A", 0), (frame, "B", 1100)]
        trace, digest = "c"*64, "d"*64
        paired = [alt, [], trace, cf.binding(case, alt, digest, trace)]
        self.enterContext(patch.object(cf, "position", return_value=1))
        self.enterContext(patch.object(worker, "validate_case"))
        self.enterContext(patch.object(act_policy, "encode_act", return_value=SimpleNamespace(slots=("A", "B"))))
        replay = self.enterContext(patch("src.training.rollout.unpack", return_value=second))
        def verify():
            return cf.verify(case, digest, None, first, paired)
        self.assertEqual(verify(), cf.Contrast(1, 1, 100, "menu", trace))
        for invalid in (dict(seed="other"), dict(draw=2), dict(trace_sha256="e"*64)):
            paired[0] = alt | invalid
            with self.assertRaises(ValueError):
                verify()
        paired[0] = alt
        for invalid in (second[:1], [second[1], second[1]], first, [second[0], ({}, "B", 1100)]):
            replay.return_value = invalid
            with self.assertRaises(ValueError):
                verify()

    def test_interrupted_branch_keeps_only_the_complete_base(self):
        req = [worker.ACTION_POOL[0], 5, 0, act_policy.ACTION_VERSION, "digest", cf.VERSION, b"data"]
        case = dict(trace_sha256="a" * 64, fitness=123)

        def native(*args, **kwargs):
            intervention = kwargs["intervention"]
            if intervention.original is not None:
                raise RuntimeError("no terminal state")
            intervention.choose(sha256(b"frozen"), ("first", "next"), "first")
            return case, "digest"

        self.enterContext(patch.object(campaign, "_play_campaign", side_effect=native))
        self.enterContext(patch.object(campaign, "training_case", side_effect=lambda value: value))
        self.enterContext(patch.object(worker, "validate_case"))
        self.enterContext(patch("src.training.rollout.Recorder.pack", return_value=["base"]))
        with self.assertRaises(campaign.IncompleteBranch) as error:
            campaign.paired_request(None, req)
        self.assertEqual(error.exception.args[0], (case, "digest", ["base"]))
        self.assertIsInstance(error.exception.__cause__, RuntimeError)
        timings = []
        with self.assertRaises(campaign.IncompleteBranch) as profiled:
            campaign.paired_request(None, req, timings=timings)
        self.assertEqual(profiled.exception.args, error.exception.args)
        self.assertEqual(len(timings), 1)
        self.assertIn("packet", timings[0])

    def test_reset_comparison_preserves_actor_and_recomputes_zero_baseline(self):
        from src.training.ppo_net import Sample
        state = ppo.upgrade_turn(ppo.initialize(act_policy.ActionPolicy(12)))
        state.step = 3
        state.first[0].flat[0] = 1.
        state.critic.fill(0.2)
        state.turn.fill(0.4)
        original = ppo.pack(state)
        sample = Sample(None, None, [], None, 0, None, 1.5)
        path = ppo.Prepared("a", state.critic, [sample], [32], [], ())
        full, reset, warm = list(_reset_variants(state, [path]))
        self.assertEqual([arm[1].step for arm in (full, reset, warm)], [3, 0, 0])
        for _, learner, paths in (full, reset, warm):
            self.assertEqual(act_policy.pack(learner.actor), act_policy.pack(state.actor))
            np.testing.assert_array_equal(learner.critic, paths[0].critic)
            self.assertEqual(paths[0].rewards, [32])
        self.assertEqual(reset[2][0].samples[0].value, 1.5)
        self.assertEqual(warm[2][0].samples[0].value, 0.)
        self.assertEqual(ppo.pack(state), original)
