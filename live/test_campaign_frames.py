"""Compare the compiled mod's synthetic room/menu projections with training frames."""

import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from unittest import TestCase
from uuid import uuid4

import numpy as np

from live.advisor import Champion, PPOActor, advise, decode
from live.audit import decisions
from live.play import answer
from src.training import act_policy
from tests.test_act_map import frame_for, point
from tests.test_event_regressions import sphere
from tests.test_room_choices import action, menu


def training_frames():
    choices = [dict(option_index=i, text_key=key, is_proceed=i == 3)
               for i, key in enumerate(["LOCKED", "OLD", "NEOW/A +?", "NEXT"])]
    opening = menu("event_choice", [
        action("choose_event:2:NEOW%2FA%20%2B%3F", "choose_event", **choices[2]),
        action("choose_event:3:NEXT", "choose_event", **choices[3]),
    ], event=dict(model_id="NEOW", finished=False,
                  options=[dict(c, locked=i == 0, chosen=i == 1) for i, c in enumerate(choices)]))
    leave = menu("event_complete", [action("leave_event", "leave_event")],
                 event=dict(model_id="NEOW", finished=True, options=[]))
    path = frame_for(points=[point(1, 1, "Monster", 2), point(3, 1, "Monster", 2), point(2, 2, "Boss")])
    path["observation"]["map"]["boss"] = "BOSS"
    for name, frame in (("event", opening), ("leave", leave), ("map", path)):
        frame["observation"]["visible"] = dict(
            floor=0, current_hp=70, max_hp=80, gold=99, boss="BOSS", potions=[None] * 3,
            deck=[dict(model_id="STRIKE_IRONCLAD", upgrades=0)], relics=["BURNING_BLOOD"])
        yield name, frame


class CampaignFrameTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder = Path(cls.enterClassContext(TemporaryDirectory()))
        project = Path(__file__).parent / "checks" / "Fixture.csproj"
        subprocess.run(["dotnet", "run", "--project", str(project),
                        "-p:UseSharedCompilation=false", "--", str(cls.folder)], check=True)

    def test_compiled_log_binds_second_identical_card_to_advisor_reply(self):
        entries = [json.loads(line) for line in (self.folder / "hand.jsonl").read_bytes().splitlines()]
        hand, = decisions(entries)
        self.assertEqual(hand["dispatched_id"], "cards:1")
        self.assertEqual(hand["dispatched"], hand["offers"][1])
        self.assertNotEqual(hand["offers"][0], hand["offers"][1])
        self.assertEqual(hand["pause"], "Fixture done")
        model = act_policy.policy(2, embeddings=True)
        model._b2.fill(0)
        decision, _, _ = decode(entries[0]["frame"], model=model)
        model._b2[np.flatnonzero(decision.mask)[1]] = 1000
        reply = answer(entries[0], Champion(1, 2, 3, model), np.random.default_rng(1))
        self.assertEqual(reply["action_id"], hand["dispatched_id"])
        self.assertEqual(reply["label"], hand["dispatched"])

    def test_compiled_upgrade_picker_matches_simulator_selector(self):
        packet = json.loads((self.folder / "hand.jsonl").read_bytes().splitlines()[0])
        frame = packet["frame"]
        choice = frame["observation"]["outstanding_choice"]
        self.assertEqual(choice["purpose"], "upgrade")
        model = act_policy.policy(2, embeddings=True, shared_menu=True)
        live, _, commands = decode(frame, model=model)
        del choice["purpose"]
        legacy, _, _ = decode(frame, model=model)
        self.assertFalse(np.array_equal(live.vector, legacy.vector))
        choice["provenance"] = "MegaCrit.Sts2.Core.Commands.CardSelectCmd+<FromHandForUpgrade>d__30.MoveNext"
        native, _, bindings = decode(frame, model=model)
        self.assertEqual(commands, bindings)
        self.assertEqual(live.slots, native.slots)
        np.testing.assert_array_equal(live.vector, native.vector)

    def test_compiled_divinations_match_only_the_visible_training_offer(self):
        actor = PPOActor(9, 17, act_policy.V10Policy(5))
        visible = dict(training_frames())["event"]["observation"]["visible"]
        for tool in ("Select", "Big"):
            with self.subTest(tool=tool):
                frame = json.loads((self.folder / f"sphere-{tool.lower()}.json").read_bytes())
                reference = sphere(tool)
                obs = frame["observation"]
                self.assertEqual(obs["event"], reference["observation"]["event"])
                self.assertEqual(frame["command_ids"], [a["action_id"] for a in reference["legal_actions"]])
                reference["observation"]["visible"] = visible
                self.assertEqual(advise(actor, frame), advise(actor, reference))

    def test_v7_generated_and_pile_choices_bind_to_only_current_controls(self):
        self._check_generated_and_pile_choices(act_policy.CombatPolicy(5))

    def test_v8_generated_and_pile_choices_bind_to_only_current_controls(self):
        self._check_generated_and_pile_choices(act_policy.ActionPolicy(5))

    def test_v10_generated_and_pile_choices_bind_to_only_current_controls(self):
        self._check_generated_and_pile_choices(act_policy.V10Policy(5))

    def _check_generated_and_pile_choices(self, model):
        actor = PPOActor(9, 17, model)
        for name, expected in (("skill", ["cards:0", "cards:1"]),
                               ("pile", ["cards:done", "cards:1", "cards:2"])):
            with self.subTest(name=name):
                frame = json.loads((self.folder / f"{name}.json").read_bytes())
                self.assertEqual(frame["command_ids"], expected)
                self.assertEqual(frame["observation"]["outstanding_choice"]["purpose"], "unknown")
                rows = advise(actor, frame)
                self.assertEqual({row["action_id"] for row in rows}, set(expected))
                packet = dict(request=str(uuid4()), frame=frame)
                reply = answer(packet, actor, np.random.default_rng(3))
                self.assertIn(reply["action_id"], expected)
                frame["command_ids"].pop()
                self.assertIn("error", answer(packet, actor, np.random.default_rng(3)))

    def test_card_levels_reach_v6_without_changing_commands_or_older_models(self):
        packet = json.loads((self.folder / "hand.jsonl").read_bytes().splitlines()[0])
        frame = packet["frame"]
        options = frame["observation"]["outstanding_choice"]["options"]
        self.assertEqual([card["upgrades"] for card in options], [0, 1])
        actor = act_policy.ContextPolicy(17)
        previous = act_policy.AttentionPolicy(17)
        current, _, commands = decode(frame, model=actor)
        before, _, _ = decode(frame, model=previous)
        for card in options:
            del card["upgrades"]  # Observer 0.6.0
        legacy, _, bindings = decode(frame, model=actor)
        after, _, _ = decode(frame, model=previous)
        self.assertEqual(commands, bindings)
        np.testing.assert_array_equal(current.mask, legacy.mask)
        np.testing.assert_array_equal(before.vector, after.vector)
        self.assertFalse(np.array_equal(current.vector, legacy.vector))

    def test_compiled_map_preview_is_visible_before_dispatch_and_pause_cancels_move(self):
        entries = [json.loads(line) for line in (self.folder / "map.jsonl").read_bytes().splitlines()]
        row, = decisions(entries)
        self.assertEqual(row["preview_id"], "choose_map:3:1")
        self.assertEqual(row["route"], [dict(col=3, row=1), dict(col=2, row=2)])
        self.assertEqual(row["pause"], "Paused by player")
        self.assertIsNone(row["dispatched_id"])

    def test_dotnet_opening_and_map_match_training_and_allow_each_legal_option(self):
        for name, expected in training_frames():
            captured = json.loads((self.folder / f"{name}.json").read_bytes())
            for embeddings in (False, True):
                with self.subTest(name=name, embeddings=embeddings):
                    model = act_policy.policy(2, embeddings=embeddings)
                    champion = Champion(1, 2, 3, model)
                    target = act_policy.encode_act(expected, model=model, campaign=True)
                    live = act_policy.encode_act(captured, model=model, campaign=True)
                    self.assertEqual(live.slots, target.slots)
                    np.testing.assert_array_equal(live.vector, target.vector)
                    self.assertEqual(advise(champion, captured), advise(champion, expected))
                    for slot in np.flatnonzero(target.mask):
                        # Force each target in a synthetic network. Neither button order
                        # nor a built-in strategy should decide which move gets returned.
                        model._b2.fill(0)
                        model._b2[slot] = 1000
                        packet = dict(request=str(uuid4()), frame=captured)
                        response = answer(packet, champion, np.random.default_rng(1))
                        self.assertEqual(response["request"], packet["request"])
                        self.assertEqual(response["action_id"], target.slots[slot])
                        self.assertTrue(response["label"])
