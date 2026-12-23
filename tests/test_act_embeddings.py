"""Evolved identity vectors, mask parity and transport, using synthetic observations."""

from hashlib import sha256
from unittest import TestCase

import numpy as np

from src.training import act_genetics, act_policy as act
from tests.test_act_menus import shop, treasure
from tests.test_act_policy import card_prompt, visible
from tests.test_linked_policy import combat_frame
from tests.test_room_choices import action, menu, rewards


def option(item):
    choice = dict(choice_id="q", kind="choose_option", min_select=1, max_select=1,
                  options=[dict(option_id="a", **item)])
    pick = action("choose_option:q:a", "choose_option", choice_id="q", option_ids=["a"])
    return visible(menu("option_choice", [pick], outstanding_choice=choice))


def menu_vector(frame, model, slot=0):
    decision = act.encode_act(frame, model=model)
    start = act.INPUTS - (act.MAX_MENU - slot) * act._OPTION + len(act.KINDS)
    return decision.vector[start:start + act.BITS]


class EmbeddingTests(TestCase):
    def test_legacy_input_and_weight_bytes_are_unchanged(self):
        model = act.policy(17)
        self.assertEqual(act.version(model), 2)
        expected = b"".join(p.astype("<f8").tobytes() for p in model._parameters())
        self.assertEqual(act.pack(model), expected)
        self.assertEqual(act.pack(act.unpack(expected)), expected)
        fixtures = [
            (visible(combat_frame()), "5bfec0f38135b91cdd7d9b86d42a5ed91f99942bfa4a3702da820bfc7d79995a"),
            (card_prompt(), "6f83a9607ea8ef103dca743f5899d354d9ec7795b2ca3e2c8ad0fc2b93652ce0"),
            (visible(shop()), "ecd0b4d35a0488269d3008c805b85772cf0649356d57b6a58beb773f914abf76"),
            (visible(treasure()), "73da80b9644f76f9659827d409b0757ee619aaab0c1e56959d540aaed40b2d57"),
        ]
        learned = act.policy(17, embeddings=True)
        for frame, digest in fixtures:
            old = act.encode_act(frame, model=model)
            self.assertEqual(sha256(old.vector.astype("<f4").tobytes()).hexdigest(), digest)
            self.assertEqual(old.slots, act.encode_act(frame, model=learned).slots)
            with self.assertRaises(ValueError):
                old.sample(learned, np.random.default_rng(1))

    def test_card_and_relic_tables_are_shared_by_visible_identity_only(self):
        model = act.policy(7, embeddings=True)
        card = menu_vector(visible(rewards()), model, 2)
        relic = menu_vector(visible(treasure()), model)
        self.assertFalse(np.array_equal(card, relic))
        frame = visible(combat_frame())
        obs = frame["observation"]
        obs["combat"]["piles"][0]["cards"][0].update(model_id="X", upgrades=2)
        obs["visible"].update(deck=[dict(model_id="X", upgrades=2)], relics=["X"])
        original = act.encode_act(frame, model=model)
        obs["run"].update(seed="secret", rng_counters={"x": 1})
        frame["scoring_features"] = {"elite_kills": 99}
        np.testing.assert_array_equal(original.vector, act.encode_act(frame, model=model).vector)
        start = act.linked.INPUTS + 4 + act.BITS
        deck, upgrades, relics = original.vector[start:start + 3 * act.BITS].reshape(3, act.BITS)
        np.testing.assert_allclose(deck, card / 10, rtol=1e-6)
        np.testing.assert_allclose(upgrades, card * 2 / 10, rtol=1e-6)
        np.testing.assert_allclose(relics, relic / 5, rtol=1e-6)
        hand = act.linked.INPUTS + act._CONTEXT + (act.MAX_ENEMIES + 1) * 3 * act.BITS
        np.testing.assert_array_equal(original.vector[hand:hand + act.BITS], card)
        picks = card_prompt()
        picks["observation"]["outstanding_choice"]["options"][0]["model_id"] = "X"
        np.testing.assert_array_equal(menu_vector(picks, model, 1), card)
        np.testing.assert_array_equal(menu_vector(option(dict(model_id="X")), model), relic)
        bundle = option(dict(cards=[dict(model_id="X"), dict(model_id="X")]))
        np.testing.assert_allclose(menu_vector(bundle, model), card * 2, rtol=1e-6)
        for kind, expected in (("card", card), ("relic", relic)):
            store = shop()
            store["observation"]["shop"]["entries"][0].update(kind=kind, model_id="X")
            store["legal_actions"][0] = action(f"buy_shop:0:{kind}:X", "buy_shop", entry_index=0,
                                                entry_kind=kind, model_id="X", cost=0)
            np.testing.assert_array_equal(menu_vector(visible(store), model), expected)
        obs["combat"]["piles"][0]["cards"][0].update(energy_cost=0, upgrades=1)
        changed = act.encode_act(frame, model=model)
        np.testing.assert_array_equal(changed.vector[hand:hand + act.BITS], card)
        self.assertFalse(np.array_equal(original.vector, changed.vector))
        obs["visible"]["relics"].clear()
        empty = act.encode_act(frame, model=model)
        np.testing.assert_array_equal(empty.vector[start + 2 * act.BITS:start + 3 * act.BITS], 0)

    def test_embedding_transport_is_exact_finite_and_influences_the_policy(self):
        model = act.policy(7, embeddings=True)
        data = act.pack(model)
        self.assertEqual(len(data), act.EMBEDDING_BYTES)
        self.assertEqual(data, act.pack(act.policy(7, embeddings=True)))
        restored = act.unpack(data)
        self.assertEqual(act.version(restored), 3)
        self.assertEqual(act.pack(restored), data)
        for wrong in (data[:-1], data[:act.POLICY_BYTES], data + b"x", bytearray(data), b"!" + data[1:],
                      data[:-8] + np.array([np.inf], dtype="<f8").tobytes()):
            with self.assertRaises(ValueError):
                act.unpack(wrong)

        def distribution(network):
            decision = act.encode_act(visible(combat_frame()), model=network)
            return network.probabilities(decision.vector, decision.mask)

        baseline = distribution(model)
        np.testing.assert_array_equal(distribution(restored), baseline)
        before, after = np.random.default_rng(9), np.random.default_rng(9)
        for frame in (visible(combat_frame()), card_prompt(), visible(treasure())):
            original = act.encode_act(frame, campaign=True, model=model)
            loaded = act.encode_act(frame, campaign=True, model=restored)
            self.assertEqual(original.sample(model, before), loaded.sample(restored, after))
            with self.assertRaises(ValueError):
                original.sample(restored, after)
        for table in restored._embeddings:
            before = distribution(restored)
            table += 1
            self.assertFalse(np.array_equal(before, distribution(restored)))
        np.testing.assert_array_equal(distribution(model), baseline)
        self.assertEqual(act.pack(model), data)
        restored._embeddings.flat[-1] = np.nan
        with self.assertRaises(ValueError):
            act.pack(restored)

    def test_evolution_keeps_embedded_parameters_independent(self):
        parents = [act.policy(i, embeddings=True) for i in range(6)]
        for i, model in enumerate(parents):
            model._embeddings.fill(i)
        population = [*parents, *([parents[0]] * 19)]
        scores = [(0, 25 - i) for i in range(25)]
        children = act_genetics.breed(population, scores, rng=np.random.default_rng(8), temperature=1.)
        self.assertTrue(all(act.version(child) == 3 for child in children))
        for parent, child in zip(parents[:3], children[:3], strict=True):
            self.assertEqual(act.pack(parent), act.pack(child))
            self.assertFalse(np.shares_memory(parent._embeddings, child._embeddings))
        for child in children[3:18]:
            for table in child._embeddings:
                self.assertGreater(np.std(table), 0)
        for child in children[18:22]:
            for table in child._embeddings:
                self.assertEqual(len(np.unique(table)), 2)
                self.assertTrue(np.all(table == table[:, :1]))
        self.assertEqual(len({c._embeddings.tobytes() for c in children[22:]}), 3)
        population[-1] = act.policy(10)
        with self.assertRaises(ValueError):
            act_genetics.breed(population, scores, rng=np.random.default_rng(8), temperature=1.)
