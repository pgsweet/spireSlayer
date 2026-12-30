"""Synthetic decisions and isolated checkpoint reads. No game access."""

from contextlib import closing
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
import sqlite3
from uuid import uuid4
import numpy as np
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from live.advisor import Champion, PPOActor, advise, decode, load_champion
from live.play import answer
from src import act_training, act_worker
from src.training import act_policy
from tests.test_act_allies import add_ally
from tests.test_act_map import frame_for
from tests.test_act_menus import event, rest, shop, treasure
from tests.test_act_policy import card_prompt, visible
from tests.test_act_training import batch
from tests.test_event_regressions import sphere
from tests.test_linked_policy import combat_frame
from tests.test_room_choices import action, menu, rewards


def opening():
    options = []
    actions = []
    for i, name in enumerate(("CHOICE_A", "CHOICE_B", "CHOICE_C")):
        key = f"NEOW.pages.INITIAL.options.{name}"
        params = dict(option_index=i, text_key=key, is_proceed=False)
        options.append(dict(params, locked=i == 1, chosen=False))
        if not options[-1]["locked"]:
            actions.append(action(f"choose_event:{i}:{key}", "choose_event", **params))
    return menu("event_choice", actions, event=dict(model_id="NEOW", finished=False, options=options))


def projected_sphere(frame):
    projected = deepcopy(frame)
    commands = [a["action_id"] for a in projected.pop("legal_actions")]
    del projected["observation"]["decision"]["legal_actions"]
    return dict(projected, build_menu=True, command_ids=commands)


class AdvisorTests(TestCase):
    def test_test_subject_revival_can_end_turn_without_an_enemy_target(self):
        actor = PPOActor(1, 1, act_policy.V10Policy(1))
        frame = visible(combat_frame())
        obs = frame["observation"]
        obs["run"]["act_index"] = 2
        obs["visible"]["boss"] = "TEST_SUBJECT_BOSS"
        combat = obs["combat"]
        combat.update(reviving=True, playable_targets=[None, [], None])
        combat["creatures"].pop()
        combat["creatures"][1].update(model_id="TEST_SUBJECT", hp=0, alive=False,
                                       powers=[dict(model_id="ADAPTABLE_POWER", amount=1)])
        frame["legal_actions"][:] = frame["legal_actions"][1::2]
        self.assertEqual({r["action_id"] for r in advise(actor, frame)}, {"block", "end"})
        combat["playable_targets"][1] = None
        frame["legal_actions"].pop(0)
        packet = dict(request=str(uuid4()), frame=frame)
        rng = np.random.default_rng(11)
        self.assertEqual(answer(packet, actor, rng)["action_id"], "end")
        del combat["reviving"]
        self.assertIn("error", answer(packet, actor, rng))

    def test_large_deck_choices_include_identical_copies_beyond_first_window(self):
        actor = PPOActor(1, 1, act_policy.V10Policy(1))
        for purpose, count in (("remove", 26), ("transform", 29)):
            with self.subTest(purpose=purpose):
                frame = card_prompt(count, 1, 1)
                obs = frame["observation"]
                obs["run"]["act_index"] = 2
                choice = obs["outstanding_choice"]
                choice.pop("selected_ids")
                choice["purpose"] = purpose
                for i, option in enumerate(choice["options"]):
                    option.update(option_id=f"card-{i}", upgrades=0)
                del frame["legal_actions"], obs["decision"]["legal_actions"]
                commands = [f"cards:{i}" for i in range(count)]
                frame.update(build_menu=True, command_ids=commands)
                self.assertCountEqual([row["action_id"] for row in advise(actor, frame)], commands)
                with self.assertRaises(ValueError):
                    advise(actor, dict(frame, command_ids=commands[:25]))

    def test_divinations_match_training_slots_and_show_tool_or_cell(self):
        actor = PPOActor(1, 1, act_policy.V10Policy(11))
        for tool in ("Select", "Small", "Big"):
            with self.subTest(tool=tool):
                native = sphere(tool, remaining=6)
                native["observation"]["run"]["act_index"] = 1
                expected = act_policy.encode_act(native, model=actor.model, act_index=1, campaign=True)
                frame = projected_sphere(native)
                commands = frame["command_ids"]
                decision, labels, bindings = decode(frame, model=actor.model)
                self.assertEqual(decision.slots, expected.slots)
                np.testing.assert_array_equal(decision.vector, expected.vector)
                self.assertEqual(bindings, {key: key for key in commands})
                names = (["Small divination", "Big divination"] if tool == "Select" else
                         [f"{tool} · row 1, column 2", f"{tool} · row 2, column 5", f"{tool} · row 11, column 11"])
                self.assertEqual(labels, dict(zip(commands, names, strict=True)))
                packet = dict(request=str(uuid4()), frame=frame)
                reply = answer(packet, actor, np.random.default_rng(14))
                self.assertEqual(reply["action_id"], expected.sample(actor.model, np.random.default_rng(14)))
                self.assertEqual(reply["label"], labels[reply["action_id"]])

    def test_divinations_reject_wrong_bindings_and_hidden_item_data(self):
        actor = PPOActor(1, 1, act_policy.V10Policy(5))
        for tool in ("Select", "Big"):
            frame = projected_sphere(sphere(tool))
            commands = frame["command_ids"]
            for invalid in (commands[::-1], commands[:-1], commands + ["extra"],
                            ["choose_event:0:CRYSTAL_SPHERE.Cell.0.0", *commands[1:]]):
                with self.subTest(tool=tool, invalid=invalid), self.assertRaises(ValueError):
                    decode(dict(frame, command_ids=invalid), model=actor.model)
            frame["observation"]["event"]["sphere"]["items"] = ["hidden relic"]
            packet = dict(request=str(uuid4()), frame=frame)
            self.assertEqual(set(answer(packet, actor, np.random.default_rng(11))), {"request", "error"})

    def test_live_ally_preserves_ironclad_choices_and_rejects_ambiguous_targets(self):
        frame = visible(combat_frame())
        obs = frame["observation"]
        obs["run"]["act_index"] = 0
        champion = PPOActor(1, 1, act_policy.ActionPolicy(1))
        expected = advise(champion, frame)
        ally = add_ally(frame)
        self.assertEqual(advise(champion, frame), expected)

        ally.update(hp=obs["visible"]["current_hp"], max_hp=obs["visible"]["max_hp"])
        with self.assertRaisesRegex(ValueError, "Ambiguous combat owner"):
            advise(champion, frame)
        ally.update(hp=7, max_hp=10)
        obs["visible"]["potions"][0] = "P"
        frame["legal_actions"].append(action("ally", "use_potion", slot=0, model_id="P", target_id=42))
        with self.assertRaises(ValueError):
            advise(champion, frame)

    def test_custom_rewards_bind_buttons_before_full_inventory_mask(self):
        item = dict(selected=False, implementation="PotionReward", kind="potion", model_id="P")
        offer = dict(can_skip=True, rewards=[dict(reward_index=0, reward=item, children=[])])
        frame = visible(menu("custom_reward_choice", [], outstanding_rewards=offer))
        del frame["legal_actions"], frame["observation"]["decision"]["legal_actions"]
        frame["observation"]["run"]["act_index"] = 0
        frame.update(build_menu=True, command_ids=["take", "proceed"])
        champion = Champion(1, 2, 3, act_policy.policy(3, embeddings=True))
        self.assertEqual({r["action_id"] for r in advise(champion, frame)}, {"take", "proceed"})
        frame["observation"]["visible"]["potions"] = ["P", "P", "P"]
        self.assertEqual([r["action_id"] for r in advise(champion, frame)], ["proceed"])
        frame["command_ids"] = ["take"]
        with self.assertRaises(ValueError):
            advise(champion, frame)

    def test_projected_buttons_bind_to_canonical_option_order(self):
        model = act_policy.policy(3, embeddings=True)
        champion = Champion(1, 2, 3, model)
        single = menu("card_choice", [
            action("choose_cards:live:0", "choose_cards", choice_id="live", option_ids=["0"]),
            action("choose_cards:live:skip", "choose_cards", choice_id="live", option_ids=[]),
        ], outstanding_choice=dict(choice_id="live", kind="choose_cards", min_select=0, max_select=1,
                                   options=[dict(option_id="0", model_id="BASH")]))
        for frame in (opening(), rest(), shop(), treasure(), rewards(), single, card_prompt(selected=("1",))):
            visible(frame)
            obs = frame["observation"]
            obs["run"]["act_index"] = 0
            with self.subTest(prompt=obs["decision"]["kind"]):
                encoded = act_policy.encode_act(frame, model=model, campaign=True)
                keys = [k for k in encoded.slots if k is not None]
                commands = [f"button-{i}" for i in range(len(keys))]
                projected = dict(deepcopy(frame), build_menu=True, command_ids=commands)
                del projected["legal_actions"], projected["observation"]["decision"]["legal_actions"]
                before = deepcopy(projected)
                native = {r["action_id"]: (r["label"], r["probability"]) for r in advise(champion, frame)}
                result = {r["action_id"]: (r["label"], r["probability"]) for r in advise(champion, projected)}
                self.assertEqual(result, {cmd: native[k] for k, cmd in zip(keys, commands, strict=True)})
                self.assertEqual(projected, before)
                expected = encoded.sample(model, np.random.default_rng(1))
                packet = dict(request=str(uuid4()), frame=projected)
                self.assertEqual(answer(packet, champion, np.random.default_rng(1))["action_id"],
                                 commands[keys.index(expected)])
                for invalid in (commands[:-1], commands + ["extra"], ["same"] * len(commands)):
                    packet["frame"] = dict(projected, command_ids=invalid)
                    self.assertEqual(set(answer(packet, champion, np.random.default_rng(1))), {"request", "error"})
                with self.assertRaises(ValueError):
                    advise(champion, dict(projected, legal_actions=[]))

    def test_campaign_menu_matches_training_slots_labels_and_sampling(self):
        for embeddings in (False, True):
            model = act_policy.policy(31, embeddings=embeddings)
            champion = Champion(1, 2, 3, model)
            for frame, expected in (
                (opening(), "Choice C"),
                (event(), "Proceed"),
                (menu("event_complete", [action("leave_event", "leave_event")],
                      event=dict(model_id="NEOW", options=[], finished=True)), "Leave event"),
                (frame_for(), "Monster"),
                (frame_for(2), "Elite"),
                (shop(), "Card Removal"),
                (treasure(), "Skip treasure"),
                (rest(), "Smith"),
                (rewards(), "Skip card"),
                (card_prompt(selected=("1",)), "Strike"),
            ):
                with self.subTest(embeddings=embeddings, expected=expected):
                    visible(frame)
                    obs = frame["observation"]
                    obs["run"].setdefault("act_index", 0)
                    if expected == "Elite":
                        obs["run"]["act_index"] = 2
                    before = deepcopy(frame)
                    decision = act_policy.encode_act(frame, campaign=True, act_index=obs["run"]["act_index"],
                                                     model=model)
                    probabilities = model.probabilities(decision.vector, decision.mask)
                    rows = advise(champion, frame)
                    self.assertEqual({r["action_id"]: r["probability"] for r in rows},
                                     {k: probabilities[i] for i, k in enumerate(decision.slots) if k is not None})
                    self.assertTrue(any(expected in row["label"] for row in rows), rows)
                    native, pilot = np.random.default_rng(12), np.random.default_rng(12)
                    for _ in range(4):
                        response = answer(dict(request=str(uuid4()), frame=frame), champion, pilot)
                        self.assertEqual(response["action_id"], decision.sample(model, native))
                    self.assertEqual(pilot.random(), native.random())
                    self.assertEqual(frame, before)

    def test_reject_conflicting_map_and_opening_evidence(self):
        champion = Champion(1, 2, 3, act_policy.policy(1))
        for frame in (opening(), frame_for()):
            visible(frame)
            frame["legal_actions"].pop()
            with self.assertRaises(ValueError):
                advise(champion, frame)
        frame = visible(frame_for())
        frame["observation"]["event"] = opening()["observation"]["event"]
        with self.assertRaises(ValueError):
            advise(champion, frame)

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
