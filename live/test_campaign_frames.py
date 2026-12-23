"""Compare the compiled mod's synthetic room/menu projections with training frames."""

import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from unittest import TestCase
from uuid import uuid4

import numpy as np

from live.advisor import Champion, advise
from live.play import answer
from src.training import act_policy
from tests.test_act_map import frame_for, point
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
    def test_dotnet_opening_and_map_match_training_and_allow_each_legal_option(self):
        folder = Path(self.enterContext(TemporaryDirectory()))
        project = Path(__file__).parent / "checks" / "Fixture.csproj"
        subprocess.run(["dotnet", "run", "--project", str(project),
                        "-p:UseSharedCompilation=false", "--", str(folder)], check=True)
        for name, expected in training_frames():
            captured = json.loads((folder / f"{name}.json").read_bytes())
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
