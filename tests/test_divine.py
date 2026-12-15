"""Synthetic protocol fixtures, not recorded game transitions."""

import hashlib
import io
import json
import unittest
from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from src.knowledge.offers import OFFER_TITLES
from src.training import divine
from src.training.first_battle import ACTIONS, INPUTS, FirstBattle
from src.training.observations import encode_observation
from src.training.policy import NeuralPolicy


def example():
    def strike(i):
        return dict(model_id="STRIKE_IRONCLAD", upgrades=0, net_id=i, instance_id=f"copy-{i}",
                    energy_cost=1, costs_x=False, target_type="AnyEnemy")

    hand = [strike(4), strike(7), dict(strike(8), model_id="DEFEND_IRONCLAD", upgrades=1,
                                      energy_cost=0, target_type="Self")]
    actions = [
        dict(kind="end_turn", action_id="end_turn", parameters={}),
        dict(kind="play_card", action_id="play:copy-8:none",
             parameters=dict(card_id=8, instance_id="copy-8", target_id=None)),
        dict(kind="play_card", action_id="play:copy-7:target:9",
             parameters=dict(card_id=7, instance_id="copy-7", target_id=9)),
    ]
    combat = dict(
        phase="Play", energy=2, max_energy=3,
        piles=[dict(name="DrawPile", cards=[strike(20)]), dict(name="Hand", cards=hand)],
        creatures=[
            dict(side="Enemy", alive=True, combat_id=9, hp=35, max_hp=39,
                 next_move=dict(id="hidden", intents=[dict(intent_type="Attack", damage=8, repeats=1),
                                                     dict(intent_type="Debuff")])),
            dict(side="Player", model_id="IRONCLAD", combat_id=0, alive=True, hp=70, max_hp=80),
        ],
    )
    return dict(schema_version=2, game_build=dict(divine.SUPPORTED_BUILD), combat=combat,
                run=dict(seed="hidden", ascension=0), decision=dict(kind="combat_action",
                legal_actions=actions), terminal=False, victory=False)


class DivineTests(unittest.TestCase):
    def test_cli_reports_only_policy_fields_and_rejects_duplicate_keys(self):
        path = Path(self.enterContext(TemporaryDirectory())) / "observation.json"
        raw = json.dumps(example())
        path.write_text(raw, encoding="utf-8")
        with redirect_stdout(io.StringIO()) as output:
            self.assertEqual(divine.main(["--observation", str(path)]), 0)
        result = json.loads(output.getvalue())
        self.assertEqual(set(result), {"record", "legal"})
        self.assertEqual(result["record"], divine.read_turn(example()).record)
        self.assertEqual(result["legal"], [False, True, True, True])
        path.write_text('{"terminal": true,' + raw[1:], encoding="utf-8")
        with redirect_stdout(io.StringIO()) as output, redirect_stderr(io.StringIO()) as err:
            self.assertEqual(divine.main(["--observation", str(path)]), 1)
        self.assertEqual(output.getvalue(), "")
        self.assertIn("Duplicate", err.getvalue())

    def test_check_both_files_without_loading_them(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        dll = root / "data_sts2_windows_x86_64" / "sts2.dll"
        dll.parent.mkdir()
        dll.write_bytes(b"fake")
        with self.assertRaises(FileNotFoundError):
            divine.check_build(root)
        pck = root / "SlayTheSpire2.pck"
        pck.write_bytes(b"other")
        self.assertEqual(divine.check_build(root), {"assembly_sha256": False, "pck_sha256": False})
        with patch.dict(divine.SUPPORTED_BUILD, assembly_sha256=hashlib.sha256(b"fake").hexdigest().upper()):
            self.assertEqual(divine.check_build(root), {"assembly_sha256": True, "pck_sha256": False})

    def test_hand_order_and_policy_boundary(self):
        obs = example()
        original = deepcopy(obs)
        turn = divine.read_turn(obs)
        self.assertEqual(obs, original)
        self.assertEqual(turn.legal, [False, True, True, True])
        self.assertEqual(turn.action_ids, (None, "play:copy-7:target:9", "play:copy-8:none", "end_turn"))
        combat = turn.record["combat"]
        self.assertEqual(combat["player_hp"], [70, 80])
        self.assertEqual(combat["energy"], [2, 3])
        self.assertEqual(combat["visible_enemies"], [
            dict(hp=[35, 39], visible_intents=["attack", "debuff"], displayed_damage=8)
        ])
        self.assertEqual([c["definition"]["title"] for c in combat["visible_cards"]],
                         ["Strike", "Strike", "Defend+"])
        self.assertEqual(combat["visible_cards"][2]["displayed_cost"], 0)
        self.assertNotIn("copy-", json.dumps(turn.record))
        self.assertNotIn("hidden", json.dumps(turn.record))
        self.assertNotIn("catalog_build", turn.record)
        policy = NeuralPolicy(INPUTS, ACTIONS, seed=1)
        battle = FirstBattle(policy, act=1, rng=np.random.default_rng(12))
        battle.offer({"offers": list(OFFER_TITLES)}, [True] * 3)
        selected = battle.play(turn.record, turn.legal)
        self.assertIn(turn.action_ids[selected], [a["action_id"] for a in obs["decision"]["legal_actions"]])

    def test_hidden_metadata_and_backend_order_do_not_affect_input(self):
        obs = example()
        expected = divine.read_turn(obs)
        obs["combat"]["piles"][0]["cards"].clear()
        obs["decision"]["legal_actions"].reverse()
        obs.update(run={"seed": "different", "ascension": 0}, scoring_features={"score": 100},
                   rewards=[99], state_hash="private", future=[3])
        actual = divine.read_turn(obs)
        self.assertEqual(actual, expected)
        np.testing.assert_array_equal(encode_observation(actual.record), encode_observation(expected.record))

    def test_refuse_unknown_or_ambiguous_actions_instead_of_filtering(self):
        for change in [
            {"kind": "use_potion"}, {"action_id": "end_turn"}, {"parameters": None},
            {"parameters": dict(card_id=4, instance_id="copy-7", target_id=9)},
            {"parameters": dict(card_id=7, instance_id="copy-7", target_id=0)},
            {"parameters": dict(card_id=7, instance_id="copy-7", target_id=None)},
            {"parameters": dict(card_id=8, instance_id="copy-8", target_id=None)},
        ]:
            obs = example()
            obs["decision"]["legal_actions"][-1].update(change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                divine.read_turn(obs)

    def test_reject_unsupported_decisions(self):
        for change in [
            {"schema_version": 3}, {"game_build": {}}, {"outstanding_choice": {}},
            {"game_build": dict(divine.SUPPORTED_BUILD, pck_sha256="other")},
            {"game_build": dict(divine.SUPPORTED_BUILD, assembly_sha256="other")},
            {"outstanding_rewards": {}},
            {"terminal": True}, {"victory": True}, {"combat": None},
            {"decision": {"kind": "event_choice", "legal_actions": []}}, {"run": {"ascension": 1}},
        ]:
            with self.subTest(change=change), self.assertRaises(ValueError):
                divine.read_turn(example() | change)
        for problem in ("empty", "multiple", "phase", "multi-hit", "card", "identity", "pending"):
            obs = example()
            combat = obs["combat"]
            hand = combat["piles"][1]["cards"]
            if problem == "empty":
                obs["decision"]["legal_actions"].clear()
            elif problem == "multiple":
                combat["creatures"].append(combat["creatures"][0])
            elif problem == "phase":
                combat["phase"] = "Enemy"
            elif problem == "multi-hit":
                combat["creatures"][0]["next_move"]["intents"][0]["repeats"] = 2
            elif problem == "card":
                hand[0]["model_id"] = "UNKNOWN"
            elif problem == "identity":
                hand[0]["net_id"] = 7
            elif problem == "pending":
                obs["decision"]["legal_actions"].pop(0)
            with self.subTest(problem=problem), self.assertRaises(ValueError):
                divine.read_turn(obs)
