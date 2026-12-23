"""Synthetic decisions and isolated checkpoint reads. No game access."""

from contextlib import closing
from hashlib import sha256
from pathlib import Path
import sqlite3
from uuid import uuid4
import numpy as np
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from live.advisor import Champion, advise, load_champion
from live.play import answer
from src import act_training, act_worker
from src.training import act_policy
from tests.test_act_policy import visible
from tests.test_act_training import batch
from tests.test_linked_policy import combat_frame
from tests.test_room_choices import action


class AdvisorTests(TestCase):
    def test_species_defaults_to_ranked_champion_and_honors_explicit_selection(self):
        directory = Path(self.enterContext(TemporaryDirectory()))
        path = directory / "act-training.sqlite3"
        db = self.enterContext(closing(sqlite3.connect(path)))
        with db:
            db.execute("CREATE TABLE active (id, run, gen, spec)")
            db.execute("INSERT INTO active VALUES (1, 47, 497, ?)",
                       (act_training._json(act_training.campaign_spec(False, True, 50)),))
        champion = act_policy.policy(3, embeddings=True)
        info = dict(run_id=47, generation=417, network=35)
        with patch("live.advisor.frozen_champion.load_champion", return_value=(champion, info)) as read:
            best = load_champion(path)
            read.assert_called_once_with(directory, None)
            self.assertEqual((best.generation, best.network), (417, 35))
            load_champion(path, 417)
            read.assert_called_with(directory, 417)
            with db:
                db.execute("UPDATE active SET spec=?",
                           (act_training._json(act_training.campaign_spec(False, True)),))
            read.return_value = champion, dict(info, generation=497, network=13)
            self.assertEqual(load_champion(path).generation, 497)
            read.assert_called_with(directory, 497)

    def test_request_token_and_legal_choice_or_refusal(self):
        champion = Champion(1, 2, 3, act_policy.policy(10, embeddings=True))
        frame = visible(combat_frame())
        frame["observation"]["run"]["act_index"] = 0
        packet = dict(request=str(uuid4()), frame=frame)
        rng = np.random.default_rng(10)
        response = answer(packet, champion, rng)
        self.assertEqual(response["request"], packet["request"])
        self.assertIn(response["action_id"], {a["action_id"] for a in frame["legal_actions"]})
        frame["observation"]["terminal"] = True
        blocked = answer(packet, champion, rng)
        self.assertEqual(set(blocked), {"request", "error"})
        self.assertEqual(blocked["request"], packet["request"])

    def test_latest_and_explicit_champions_are_frozen_and_digest_checked(self):
        directory = Path(self.enterContext(TemporaryDirectory()))
        path = directory / "act-training.sqlite3"
        with self.assertRaises(FileNotFoundError):
            load_champion(path)
        self.assertFalse(path.exists())
        db = self.enterContext(closing(sqlite3.connect(path)))
        with db:
            db.execute("CREATE TABLE active (id, run, gen, spec)")
            db.execute("INSERT INTO active VALUES (1, 47, 2, ?)", (act_training._json(act_training.SPEC),))
            db.execute("CREATE TABLE champions (run, gen, cases, model, digest)")
            for gen in (1, 2):
                raw = act_training._json(dict(cases=batch(20000 + gen, winner=3), diversity=0.25))
                model = act_worker.pack_policy(act_policy.policy(gen))
                db.execute("INSERT INTO champions VALUES (47, ?, ?, ?, ?)",
                           (gen, raw, model, sha256(raw.encode() + model).digest()))
        before = sha256(path.read_bytes()).digest()
        latest = load_champion(path)
        self.assertEqual((latest.run_id, latest.generation, latest.network), (47, 2, 3))
        self.assertEqual(act_worker.pack_policy(latest.model), model)
        self.assertFalse(any(w.flags.writeable for w in latest.model._parameters()))
        self.assertEqual(load_champion(path, 1).generation, 1)
        with self.assertRaises(ValueError):
            load_champion(path, 3)
        self.assertEqual(sha256(path.read_bytes()).digest(), before)
        with db:
            db.execute("UPDATE champions SET digest=NULL WHERE gen=2")
        with self.assertRaisesRegex(ValueError, "digest"):
            load_champion(path)

    def test_native_menu_probabilities_duplicate_cards_targets_and_potions(self):
        frame = visible(combat_frame())
        obs = frame["observation"]
        obs["run"]["act_index"] = 2
        obs["visible"]["potions"][1] = "FIRE_POTION"
        frame["legal_actions"].extend([
            action("drink", "use_potion", slot=1, model_id="FIRE_POTION", target_id=8),
            action("discard", "discard_potion", slot=1, model_id="FIRE_POTION"),
        ])
        model = act_policy.policy(10, embeddings=True)
        champion = Champion(1, 2, 3, model)
        before = act_policy.pack(model)
        results = advise(champion, frame)
        self.assertEqual(act_policy.pack(model), before)
        decision = act_policy.encode_act(frame, campaign=True, act_index=2, model=model)
        policy = model.probabilities(decision.vector, decision.mask)
        self.assertEqual({r["action_id"]: r["probability"] for r in results},
                         {key: policy[i] for i, key in enumerate(decision.slots) if key is not None})
        self.assertEqual(len(results), 6)
        self.assertAlmostEqual(sum(r["probability"] for r in results), 1)
        self.assertEqual(results, sorted(results, key=lambda r: -r["probability"]))
        labels = {r["action_id"]: r["label"] for r in results}
        self.assertEqual(labels["right"], "Strike · 1 → Nibbit #3 · 7 HP")
        self.assertEqual(labels["left"], "Strike · 1 → Nibbit #8 · 25 HP")
        self.assertEqual(labels["block"], "Defend · 2")
        self.assertEqual(labels["drink"], "Use Fire Potion · 2 → Nibbit #8 · 25 HP")
        self.assertIn("Discard Fire Potion", labels["discard"])
        self.assertEqual(labels["end"], "End turn")

    def test_decline_incomplete_targets_mixed_frames_and_pending_prompts(self):
        champion = Champion(1, 2, 3, act_policy.policy(1))
        frame = visible(combat_frame())
        frame["legal_actions"].pop(0)
        with self.assertRaisesRegex(ValueError, "Incomplete combat menu"):
            advise(champion, frame)
        for fields in ({"outstanding_choice": {}}, {"terminal": True}, {"combat": None}):
            frame = visible(combat_frame())
            frame["observation"].update(fields)
            with self.assertRaises(ValueError):
                advise(champion, frame)
        frame = visible(combat_frame())
        frame["observation"]["visible"]["current_hp"] -= 1
        with self.assertRaisesRegex(ValueError, "Conflicting"):
            advise(champion, frame)
