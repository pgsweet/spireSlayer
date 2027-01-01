"""Optional CPU/CUDA parity checks for V8 through V10. Uses synthetic decisions only."""

from hashlib import sha256
from threading import Event
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

from src import ppo_profile
from src.training import act_policy as act, attention, counterfactual as cf, ppo, ppo_net, ppo_torch
from tests.test_act_menus import rest
from tests.test_act_policy import card_prompt, visible
from tests.test_event_regressions import sphere
from tests.test_ppo_math import frames
from tests.test_room_choices import action


def _episode(state, mode="mixed"):
    combat, *menus = frames()
    battle = combat["observation"]["combat"]
    foes = battle["creatures"]
    foes.extend(dict(foes[1], combat_id=i, block=i) for i in range(13, 17))
    battle["playable_targets"][0].append(16)
    combat["legal_actions"].append(action("sixth", "play_card", instance_id="a", card_id=17, target_id=16))
    choices = []
    if mode != "menu":
        choices.extend((combat, key) for key in ("left", "right", "sixth"))
    start = len(choices)
    if mode != "combat":
        menus.append(sphere("Small"))
        choices.extend((frame, frame["legal_actions"][-1]["action_id"]) for frame in menus)
        choices.append((card_prompt(127), "choose_cards:q:pick:126"))
        if isinstance(state.actor, act.V10Policy):
            for hp in (149, 150):
                site = visible(rest())
                site["observation"]["visible"].update(current_hp=hp, max_hp=150)
                choices.append((site, site["legal_actions"][0]["action_id"]))
    samples = [ppo_net.encode(state, frame, key) for frame, key in choices]
    # Include fractional targets, a masked combat head and repeated embedding references.
    fight = [1, 1, 1, 0.7, 1, 1, 0.6, 1, 0, 0.3, 0.4, 0.0, 1]
    room = [-1, 1, 1, 0.8, 1, 1, 0.4, -1, -1, -1, -1, -1, -1]
    n = len(samples)
    return ppo.Prepared(sha256(act.pack(state.actor)).hexdigest(), state.critic.copy(), samples,
                        [i * 13 for i in range(n)], list(range(start, n)), (),
                        [fight] * start + [room] * (n - start))


class TorchParityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.backends = ["torch-cpu"]
        if torch.cuda.is_available():
            cls.backends.append("cuda")
        print("PPO parity checks on", ", ".join(cls.backends), flush=True)

    def setUp(self):
        self.state = ppo.upgrade_turn(ppo.initialize(act.ActionPolicy(17)))
        rng = np.random.default_rng(42)
        for weight in (self.state.critic, self.state.turn):
            weight[:] = rng.normal(0, 0.1, weight.shape)

    def check_update(self, mode, multiple=False, v9=False, experiment=None, weighted=False, focused=False, tactical=False,
                     coverage=False, forecast=False):
        state = self.state
        path = _episode(state, mode)
        if isinstance(state.actor, act.V10Policy) and mode != "combat":
            site = path.samples[-1]
            other, = (int(i) for i in np.flatnonzero(site.mask) if i != site.action)
            path.contrast = cf.Contrast(len(path) - 1, other, 100, "rest_choice", "b"*64,
                                        dict(hp=150, maximum=150),
                                        tuple(path.outcomes[-1]) if tactical or coverage or forecast else None)
        if (coverage or forecast) and mode != "menu":
            sample = path.samples[0]
            other = next(int(i) for i in np.flatnonzero(sample.mask) if i != sample.action)
            alternative = (*path.outcomes[0][:8], .1, 0, *path.outcomes[0][10:])
            path.contrast = cf.Contrast(0, other, 300, "combat_action", "a"*64, {}, alternative)
        if experiment in ("branches", "prompts"):
            sample = path.samples[0]
            other = next(int(i) for i in np.flatnonzero(sample.mask) if i != sample.action)
            details = dict(act=3) if experiment == "prompts" else None
            path.contrast = cf.Contrast(0, other, -100, "combat_action", "a"*64, details)
        paths = [path]
        if multiple:
            paths *= ppo.MINIBATCH // len(path) + 1
            if len(paths) * len(path) % 2 == 0:
                paths.append(_episode(state, "combat"))
        original = ppo.pack(state)
        args = (state, paths, [133, 2], Event())
        settings = dict(extended=True, v9=v9, experiment=experiment, weighted=weighted,
                        focused=focused, tactical=tactical, coverage=coverage, forecast=forecast)
        expected, metrics = ppo.update(*args, **settings)
        if multiple:
            self.assertGreater(metrics["decisions"], ppo.MINIBATCH)
            self.assertEqual(metrics["decisions"] % 2, 1)
            self.assertTrue(all((a != b).any() for a, b in zip(
                state.parameters(), expected.parameters(), strict=True)))
        for backend in self.backends:
            with self.subTest(backend=backend, mode=mode):
                learned, actual = ppo.update(*args, backend=backend, **settings)
                self.assertEqual(ppo.pack(state), original)
                self.assertEqual(learned.step, expected.step)
                self.assertEqual(actual.keys(), metrics.keys())
                self.assertEqual(actual["decisions"], metrics["decisions"])
                for key in metrics:
                    np.testing.assert_allclose(actual[key], metrics[key], atol=2e-10, rtol=2e-8, err_msg=key)
                for group, got, want in (("weights", learned.parameters(), expected.parameters()),
                                         ("first", learned.first, expected.first),
                                         ("second", learned.second, expected.second)):
                    for name, a, b in zip([*state.actor.shapes(), "critic", "turn"], got, want, strict=True):
                        np.testing.assert_allclose(a, b, atol=2e-10, rtol=2e-8, err_msg=f"{group} {name}")
                saved = ppo.pack(learned)
                self.assertEqual(ppo.pack(ppo.unpack(saved)), saved)

    def test_mixed_minibatches_with_sparse_choices(self):
        self.check_update("mixed", multiple=True)

    def test_v9_action_conditioning_and_regularized_update(self):
        self.check_update("mixed", multiple=True, v9=True)

    def test_v10_transfer_learns_from_rest_pairs_in_mixed_and_menu_batches(self):
        self.state = ppo.upgrade_v10(self.state)
        self.check_update("mixed", multiple=True)
        self.check_update("menu")

    def test_weighted_replay_with_saturated_and_open_distributions(self):
        self.state = ppo.upgrade_v10(self.state)
        self.state.actor.score *= 10
        peaks = [s.old.max() for s in _episode(self.state).samples]
        self.assertGreaterEqual(max(peaks), 0.95)
        self.assertLess(min(peaks), 0.95)
        self.check_update("mixed", multiple=True, weighted=True)

    def test_focused_v10_with_and_without_verified_pairs(self):
        self.state = ppo.upgrade_v10(self.state)
        self.check_update("mixed", multiple=True, focused=True)
        self.check_update("combat", focused=True)

    def test_coverage_action_differences_and_separate_hp_clipping(self):
        self.state = ppo.upgrade_v10(self.state)
        self.check_update("mixed", multiple=True, coverage=True)
        self.check_update("combat", coverage=True)
        self.check_update("menu", coverage=True)

    def test_forecast_uses_the_same_frozen_policy_across_batches(self):
        self.state = ppo.upgrade_v10(self.state)
        self.check_update("mixed", multiple=True, forecast=True)
        self.check_update("combat", forecast=True)
        self.check_update("menu", forecast=True)

    def test_cuda_groups_frozen_predictions_without_changing_optimizer_batches(self):
        if "cuda" not in self.backends:
            self.skipTest("Requires the optional CUDA learner")
        state = ppo.upgrade_v10(self.state)
        path = _episode(state, "combat")
        paths = [path] * (1024 // len(path) + 1)
        sizes = {True: [], False: []}
        forward = ppo_torch._forward

        def observe(w, data, batch, **options):
            frozen = options.get("forecast", False)
            self.assertEqual(torch.is_grad_enabled(), not frozen)
            sizes[frozen].append(len(batch.x))
            return forward(w, data, batch, **options)

        with patch.object(ppo_torch, "_forward", observe):
            learned, metrics = ppo.update(state, paths, [133, 2], Event(), backend="cuda",
                                          extended=True, forecast=True)
        self.assertEqual(sizes[True], [1024, metrics["decisions"] - 1024])
        self.assertEqual(learned.step - state.step, len(sizes[False]))
        self.assertLessEqual(max(sizes[False]), ppo.MINIBATCH)

    def test_tactical_turn_wins_and_pair_predictions(self):
        self.state = ppo.upgrade_v10(self.state)
        self.check_update("mixed", multiple=True, tactical=True)
        self.check_update("combat", tactical=True)

    def test_isolated_learning_arms(self):
        for experiment in ("rate", "outcomes", "branches", "prompts"):
            with self.subTest(experiment=experiment):
                self.check_update("mixed", experiment=experiment)

    def test_isolated_rate_and_prediction_change_only_the_requested_component(self):
        args = self.state, [_episode(self.state)], 1, Event()
        base, stats = ppo.update(*args, extended=True)
        slow, slow_stats = ppo.update(*args, extended=True, experiment="rate")
        # With no verified pair the prompt experiment is exactly the lower-rate update.
        no_pairs, _ = ppo.update(*args, extended=True, experiment="prompts")
        self.assertEqual(ppo.pack(no_pairs), ppo.pack(slow))
        conditioned, prediction_stats = ppo.update(*args, extended=True, experiment="outcomes")
        self.assertEqual(base.step, slow.step)
        self.assertLess(np.linalg.norm(slow.critic - self.state.critic),
                        np.linalg.norm(base.critic - self.state.critic))
        self.assertNotEqual(stats["outcome_loss"], prediction_stats["outcome_loss"])
        self.assertEqual(slow_stats["decisions"], stats["decisions"])
        self.assertEqual(conditioned.step, base.step)
        for wrong in (dict(v9=True), dict(extended=False), dict(relic_bonus=True), dict(experiment="unknown")):
            with self.assertRaises(ValueError):
                ppo.update(*args, **(dict(extended=True, experiment="rate") | wrong))

    def test_all_legal_probabilities_and_predictions_match_after_shuffling(self):
        self.check_shuffled()

    def test_packed_indices_and_observation_gradients_match_dense_gathers(self):
        # A selected, unavailable card in the final slot must still reach the menu pool.
        prompt = card_prompt(16, selected=("15",))
        prompt["observation"]["outstanding_choice"]["options"][-1]["model_id"] = "MASKED"
        selected = ppo_net.encode(self.state, prompt, "choose_cards:q:pick:0")
        samples = [selected, *_episode(self.state).samples]
        zeros = np.zeros(len(samples))
        for backend in self.backends:
            with self.subTest(backend=backend):
                device = "cuda" if backend == "cuda" else "cpu"
                data = ppo_torch.Replay(samples, zeros, zeros, zeros, device)
                ids = np.array([2, 0, 1])
                batch = data.batch(ids, data.put(self.state.actor._embeddings))
                self.assertEqual(batch.menu_end, attention._MENU + 17 * act._OPTION)
                self.assertEqual(batch.x[1, batch.menu_end - 1].item(), 1)
                expected = attention._COLUMNS[data.modes[ids][batch.owner.cpu()], batch.slots.cpu()]
                np.testing.assert_array_equal(batch.cols.cpu(), expected)
                x = batch.x.detach().requires_grad_()
                actual = ppo_torch._ReadObservation.apply(x, data.hand, batch.owner, batch.cols,
                                                         batch.menus, batch.menu_end)
                dense = (x[:, data.hand], x[batch.owner[:, None], batch.cols],
                         x[:, attention._SEGMENTS[1]], x[batch.menus, attention._MENU:batch.menu_end])
                # Per-position gradients expose swaps and repeated token references.
                gradients = [torch.arange(t.numel(), device=device, dtype=t.dtype).reshape_as(t)
                             for t in dense]
                got, = torch.autograd.grad(actual, x, gradients)
                want, = torch.autograd.grad(dense, x, gradients)
                torch.testing.assert_close(got, want, rtol=0, atol=0)

    def test_shared_embedding_recipe_matches_repeated_and_shuffled_lookups(self):
        state = ppo.upgrade_v10(self.state)
        samples = _episode(state).samples
        ids = np.array([2, 0, 4, 1])
        fresh = state.actor._embeddings.copy()
        zeros = np.zeros(len(samples))
        recipes = {ref for sample in samples for ref in sample.refs}
        self.assertLess(len(recipes), sum(len(s.refs) for s in samples))
        table = ppo_net._Table([samples[i] for i in ids])
        for backend in self.backends:
            device = "cuda" if backend == "cuda" else "cpu"
            with self.subTest(backend=backend):
                data = ppo_torch.Replay(samples, zeros, zeros, zeros, device)
                self.assertEqual(len(data.indices), len(recipes))
                for factor in (1., -0.75):
                    embeddings = data.put(fresh * factor).requires_grad_()
                    x = data.batch(ids, embeddings).x
                    dx = torch.arange(x.numel(), dtype=x.dtype, device=device).reshape_as(x) % 23
                    grad, = torch.autograd.grad(x, embeddings, dx)
                    expected = data.fixed[ids].cpu().double().numpy()
                    table.insert(expected, fresh * factor)
                    np.testing.assert_array_equal(x.detach().cpu(), expected)
                    np.testing.assert_allclose(grad.cpu(), table.gradient(dx.cpu().numpy(), fresh),
                                               rtol=1e-12, atol=1e-12)

    def test_v10_nonzero_numeric_query_matches_after_shuffling(self):
        self.state = ppo.upgrade_v10(self.state)
        self.state.actor.gauge_query[:] = act.V10Policy(43).gauge_query
        self.check_shuffled()

    def check_shuffled(self):
        path = _episode(self.state)
        ids = np.random.default_rng(31).permutation(len(path))
        cpu = attention.Batch(self.state, [path.samples[i] for i in ids])
        for backend in self.backends:
            with self.subTest(backend=backend):
                device = "cuda" if backend == "cuda" else "cpu"
                data = ppo_torch.Replay(path.samples, np.zeros(len(path)), np.zeros(len(path)),
                                        path.outcomes, device)
                names = [*self.state.actor.shapes(), "critic", "turn"]
                w = SimpleNamespace(**{name: data.put(p) for name, p in
                                       zip(names, self.state.parameters(), strict=True)})
                batch = data.batch(ids, w._embeddings)
                probs, predictions = ppo_torch._forward(w, data, batch)
                np.testing.assert_array_equal(batch.owner.cpu(), cpu.legal[0])
                np.testing.assert_array_equal(batch.slots.cpu(), cpu.legal[1])
                np.testing.assert_allclose(probs.cpu(), cpu.probs[cpu.legal], atol=1e-12, rtol=0)
                np.testing.assert_allclose(predictions.cpu(), np.column_stack((cpu.values, cpu.outcomes)),
                                           atol=1e-12, rtol=0)

    def test_single_mode_continuations_decay_unused_moments(self):
        rng = np.random.default_rng(20)
        self.state.step = 6000
        for m, v in zip(self.state.first, self.state.second, strict=True):
            m[:] = rng.normal(0, 0.001, m.shape)
            v[:] = rng.uniform(0.0001, 0.001, v.shape)
        self.check_update("combat")
        self.check_update("menu")

    def test_mid_update_cancellation_preserves_source(self):
        state = self.state
        original = ppo.pack(state)
        for backend in self.backends:
            with self.subTest(backend=backend), ppo_profile.collect() as timing:
                stop = Mock(is_set=lambda: timing["minibatches"] > 0)
                with self.assertRaises(InterruptedError):
                    ppo.update(state, [_episode(state)], 2, stop, backend=backend)
                self.assertEqual(timing["minibatches"], 1)
                self.assertEqual(ppo.pack(state), original)

    def test_rejects_stale_or_mismatched_replays_and_invalid_actions(self):
        state = self.state
        original = ppo.pack(state)
        for backend in self.backends:
            with self.subTest(backend=backend):
                path = _episode(state)
                path.critic[0, 0] += 1
                with self.assertRaisesRegex(ValueError, "Stale PPO replay"):
                    ppo.update(state, [path], 2, Event(), backend=backend)
                path.critic = state.critic.copy()
                sample = path.samples[0]
                valid = sample.action
                for invalid in (valid - act.ACTIONS, act.ACTIONS, np.flatnonzero(~sample.mask)[0]):
                    sample.action = invalid
                    with self.assertRaisesRegex(ValueError, "legal action"):
                        ppo.update(state, [path], 2, Event(), backend=backend)
                sample.action = valid
                path.samples[0].old[:] = 1 / len(path.samples[0].old)
                with self.assertRaisesRegex(ValueError, "probability mismatch"):
                    ppo.update(state, [path], 2, Event(), backend=backend)
                self.assertEqual(ppo.pack(state), original)

    def test_rejects_unsupported_model_and_backend(self):
        old = ppo.initialize(act.ActionPolicy(17))
        for backend in self.backends:
            with self.subTest(backend=backend), self.assertRaisesRegex(ValueError, "V8 turn"):
                ppo.update(old, [_episode(old)], 2, Event(), backend=backend)
        with self.assertRaisesRegex(ValueError, "Unknown PPO backend"):
            ppo.update(self.state, [_episode(self.state)], 2, Event(), backend="unknown")


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
