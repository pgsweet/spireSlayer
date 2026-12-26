"""Permutation, purpose, legality and transport of the shared menu scorer."""

from hashlib import sha256
from io import BytesIO
from itertools import permutations
import json
from unittest import TestCase

import numpy as np

from src import act_worker
from src.training import act_policy as act
from tests.test_act_policy import card_prompt, visible
from tests.test_room_choices import action, menu, rewards


def picker(names, purpose="gain", optional=True):
    options = [dict(model_id=name, option_id=str(i)) for i, name in enumerate(names)]
    choice = dict(choice_id="q", kind="choose_cards", min_select=int(not optional), max_select=1,
                  options=options, purpose=purpose)
    actions = [action(f"choose_cards:q:{i}", "choose_cards", choice_id="q", option_ids=[str(i)])
               for i in range(len(names))]
    if optional:
        actions.append(action("choose_cards:q:skip", "choose_cards", choice_id="q", option_ids=[]))
    return visible(menu("card_choice", actions, outstanding_choice=choice))


class MenuTests(TestCase):
    def setUp(self):
        self.model = act.policy(92, embeddings=True, shared_menu=True)

    def distribution(self, frame):
        d = act.encode_act(frame, model=self.model)
        p = self.model.probabilities(d.vector, d.mask)
        self.assertAlmostEqual(p.sum(), 1)
        self.assertFalse(p[~d.mask].any())
        return p[d.mask]

    def test_card_identity_follows_every_permutation_including_optional_skip(self):
        names = ("FASTEN", "EQUILIBRIUM", "BASH")
        for optional in (True, False):
            def by_name(order):
                keys = (("skip",) if optional else ()) + order
                return dict(zip(keys, self.distribution(picker(order, optional=optional)), strict=True))
            expected = by_name(names)
            self.assertGreater(len(set(expected.values())), 2)
            for order in permutations(names):
                for name, prob in by_name(order).items():
                    self.assertAlmostEqual(expected[name], prob, places=14)
        skip, x, y = self.distribution(picker(("BASH", "BASH")))
        self.assertEqual(x, y)
        self.assertGreater(skip, 0)

    def test_purpose_changes_probabilities_and_unknown_falls_back_safely(self):
        names = ("FASTEN", "EQUILIBRIUM")
        scores = [self.distribution(picker(names, purpose))[0]
                  for purpose in ("gain", "remove", "upgrade", "unknown")]
        self.assertEqual(len(set(scores)), 4)
        old = picker(names)
        del old["observation"]["outstanding_choice"]["purpose"]
        self.assertEqual(self.distribution(old)[0], scores[-1])

    def test_room_rewards_follow_cards_and_distinguish_skip_groups(self):
        frame = visible(rewards())
        before = self.distribution(frame)
        self.assertNotEqual(before[1], before[4])  # Skip gold, skip cards
        frame["observation"]["room_rewards"]["rewards"][1]["options"].reverse()
        for i, name in enumerate(("Y", "X")):
            a = frame["legal_actions"][2+i]
            a["action_id"] = f"choose_room_reward:1:card:{i}:{name}"
            a["parameters"]["model_id"] = name
        np.testing.assert_allclose(self.distribution(frame), before[[0, 1, 3, 2, 4, 5]], atol=1e-14, rtol=0)

    def test_multi_select_keeps_picks_and_done_mask(self):
        frame = card_prompt(5, lo=2, hi=3, selected=("1",))
        d = act.encode_act(frame, model=self.model)
        self.assertIsNone(d.slots[act.MENU])
        self.assertIsNone(d.slots[act.MENU + 2])
        np.testing.assert_allclose(self.distribution(frame), [0.25] * 4)
        self.assertEqual(len(self.distribution(card_prompt(5, lo=2, hi=3, selected=("1", "2")))), 4)

    def test_worker_round_trip_and_version_isolation(self):
        payload = act.pack(self.model)
        self.assertEqual(act.version(self.model), 4)
        self.assertEqual(act_worker.payload_version(payload), 4)
        header = [act_worker.TRAINING_POOL[0], 5, 0, 4, sha256(payload).hexdigest()]
        raw = json.dumps(header).encode() + b"\n" + payload
        request = act_worker.read_request(BytesIO(raw))
        result = act_worker._trial(lambda _, m, *args, **kw: act.version(m), None, request)
        self.assertEqual(result, [4, header[-1]])
        with self.assertRaises(ValueError):
            act_worker.read_request(BytesIO(raw[:-1]))
        with self.assertRaises(ValueError):
            act.unpack(payload[:act.EMBEDDING_BYTES])
        with self.assertRaises(ValueError):
            act.policy(1, shared_menu=True)
