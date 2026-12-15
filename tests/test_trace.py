import json
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from src.knowledge.cards import CATALOG_BUILD
from src.knowledge.offers import OFFER_TITLES
from src.training.trace import Trace
from tests.test_observations import card, enemy, record


class TraceTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "trace.json"
        self.blank = {"catalog_build": CATALOG_BUILD, "offers": None, "combat": None}
        self.opening = dict(self.blank, offers=list(OFFER_TITLES))
        self.hand = record(visible_enemies=[enemy()], visible_cards=[card("Bash", 0)])
        self.hand["offers"] = None
        self.trace = Trace(act=2)

    def episode(self, won=False):
        t = self.trace
        t.record("opening", self.opening, [True, False, True], 0, self.blank)
        t.record("follow_up", self.blank, [False, True], 1, self.hand,
                 titles=["Strike", "Strike"])
        t.record("combat", self.hand, [True, True], 1, self.blank)
        t.finish(won=won)
        t.save(self.path)
        return json.loads(self.path.read_text(encoding="utf-8"))

    def test_round_trip_and_isolated_snapshots(self):
        data = self.episode()
        self.assertEqual(data["version"], 1)
        self.assertEqual(data["act"], 2)
        self.assertEqual(data["steps"][1]["titles"], ["Strike", "Strike"])
        self.assertIs(data["result"], False)
        loaded = Trace.load(self.path)
        self.hand["combat"]["visible_cards"].clear()
        expected = [step["after"] for step in data["steps"]]
        frames, won = self.trace.replay([0, 1, 1])
        self.assertIs(won, False)
        self.assertEqual(frames, expected)
        frames[1]["combat"].clear()
        self.assertEqual(self.trace.replay([0, 1, 1]), (expected, False))
        self.assertEqual(loaded.replay([0, 1, 1]), (expected, False))

    def test_replay_rejects_even_legal_divergence_and_wrong_length(self):
        self.episode(True)
        for choices in ([2, 1, 1], [0, 1, 0], [False, 1, 1], [0, 1.0, 1],
                        [0, 1], [0, 1, 1, 0]):
            with self.subTest(choices=choices), self.assertRaises(ValueError):
                self.trace.replay(choices)
        self.assertIs(self.trace.replay([0, 1, 1])[1], True)

    def test_unfinished_is_loadable_but_not_replayable(self):
        self.trace.record("opening", self.opening, [True] * 3, 2, self.hand)
        self.trace.save(self.path)
        loaded = Trace.load(self.path)
        self.assertIsNone(loaded.result)
        with self.assertRaises(ValueError):
            loaded.replay([2])
        with self.assertRaises(ValueError):
            loaded.finish(won=False)
        loaded.record("combat", self.hand, [True, False], 0, self.hand)
        for value in (None, 0, 1, "win"):
            with self.assertRaises(ValueError):
                loaded.finish(won=value)
        with self.assertRaises(ValueError):
            loaded.replay([2, 0])
        loaded.finish(won=False)
        with self.assertRaises(ValueError):
            loaded.finish(won=True)
        with self.assertRaises(ValueError):
            loaded.record("combat", self.hand, [True, True], 1, self.blank)
        self.assertIs(loaded.replay([2, 0])[1], False)

    def test_invalid_steps_do_not_advance(self):
        t = self.trace
        with self.assertRaises(ValueError):
            t.record("combat", self.hand, [True, True], 0, self.blank)
        for legal, choice in (([True], 0), ([1, 1, 1], 0), ([True] * 3, True),
                              ([True] * 3, -1), ([True] * 3, 3), ([False, True, True], 0)):
            with self.assertRaises(ValueError):
                t.record("opening", self.opening, legal, choice, self.blank)
        t.record("opening", self.opening, [True] * 3, 1, self.blank)
        for titles in ([], ["unknown"], ["Bash"] * 11):
            with self.assertRaises(ValueError):
                t.record("follow_up", self.blank, [True] * len(titles), 0,
                         self.hand, titles=titles)
        t.record("follow_up", self.blank, [True], 0, self.hand, titles=["Bash+"])
        with self.assertRaises(ValueError):
            t.record("combat", self.hand, [True], 0, self.blank)
        t.record("combat", self.hand, [True, True], 1, self.blank)
        with self.assertRaises(ValueError):
            t.record("follow_up", self.blank, [True], 0, self.hand, titles=["Bash"])

    def test_load_revalidates_envelope_steps_and_continuity(self):
        original = self.episode()
        steps = original["steps"]
        for change in ({"version": True}, {"version": 2}, {"act": 0}, {"result": 0},
                       {"steps": []}, {"steps": steps[:2]}, {"steps": [None]},
                       {"steps": [steps[0], steps[2]]}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.path.write_text(json.dumps(original | change), encoding="utf-8")
                Trace.load(self.path)
        for index, change in (
            (0, {"phase": "other"}), (0, {"before": dict(self.opening, offers=["x"] * 3)}),
            (0, {"legal": [False] * 3}), (1, {"titles": ["Strike", "Unknown"]}),
            (2, {"choice": False}), (2, {"after": None}), (2, {"after": {"combat": None}}),
            (2, {"after": dict(self.blank, combat={})}),
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                changed = steps.copy()
                changed[index] = steps[index] | change
                self.path.write_text(json.dumps(dict(original, steps=changed)), encoding="utf-8")
                Trace.load(self.path)

    def test_combat_requires_one_enemy_and_identified_cards(self):
        for fields in ({"visible_enemies": [enemy(), enemy()]}, {"visible_cards": [card()]}):
            hand = dict(self.hand, combat=self.hand["combat"] | fields)
            t = Trace()
            t.record("opening", self.opening, [True] * 3, 0, hand)
            with self.assertRaises(ValueError):
                t.record("combat", hand, [True, True], 1, self.blank)

    def test_repeated_prompts_and_exact_observation_links(self):
        t = self.trace
        self.hand["combat"]["visible_cards"][0]["slot"] = 1
        empty = record(visible_enemies=[enemy()]) | {"offers": None}
        t.record("opening", self.opening, [True] * 3, 0, self.blank)
        t.record("follow_up", self.blank, [True], 0, self.blank, titles=["Bash"])
        t.record("follow_up", self.blank, [True], 0, self.hand, titles=["Strike"])
        self.hand["combat"]["visible_cards"][0]["slot"] = True
        with self.assertRaisesRegex(ValueError, "differs"):
            t.record("combat", self.hand, [True, True], 0, empty)
        self.hand["combat"]["visible_cards"][0]["slot"] = 1
        t.record("combat", self.hand, [True, True], 0, empty)
        t.record("combat", empty, [True], 0, self.blank)
        t.finish(won=True)
        self.assertEqual(t.replay([0] * 5)[0][-2:], [empty, self.blank])

    def test_duplicate_result_and_non_json_numbers_are_rejected(self):
        data = self.episode()
        duplicate = '{"result":true,' + json.dumps(data)[1:]
        data["steps"][2]["after"] = self.hand
        self.hand["combat"]["visible_cards"][0]["slot"] = float("nan")
        for raw in (duplicate, json.dumps(data)):
            self.path.write_text(raw, encoding="utf-8")
            with self.assertRaises(ValueError):
                Trace.load(self.path)

    def test_interrupted_save_preserves_unfinished_trace(self):
        self.trace.record("opening", self.opening, [True] * 3, 2, self.hand)
        self.trace.save(self.path)
        original = self.path.read_bytes()
        self.trace.record("combat", self.hand, [True, True], 1, self.blank)
        self.trace.finish(won=False)
        with patch("os.replace", side_effect=OSError), self.assertRaises(OSError):
            self.trace.save(self.path)
        self.assertEqual(self.path.read_bytes(), original)
        self.assertIsNone(Trace.load(self.path).result)
        self.assertEqual(list(self.path.parent.iterdir()), [self.path])
        self.trace.save(self.path)
        self.assertIs(Trace.load(self.path).result, False)

    def test_module_cli(self):
        def run(*args):
            return subprocess.run(
                [sys.executable, "-W", "error", "-m", "src.training.trace", str(self.path), *args],
                capture_output=True, text=True, check=False,
            )

        self.episode()
        checked = run()
        self.assertEqual(checked.returncode, 0, checked.stderr)
        self.assertIn("loss", checked.stdout)
        self.assertIn("3", checked.stdout)
        matched = run("--choices", "0", "1", "1")
        self.assertEqual(matched.returncode, 0, matched.stderr)
        self.assertIn("loss", matched.stdout)
        diverged = run("--choices", "0", "1", "0")
        self.assertEqual(diverged.returncode, 1)
        self.assertIn("Diverged at decision 2", diverged.stderr)
        self.assertEqual(diverged.stdout, "")
        self.path.write_text("{", encoding="utf-8")
        invalid = run()
        self.assertEqual(invalid.returncode, 1)
        self.assertIn("Error:", invalid.stderr)
        self.assertNotIn("Traceback", invalid.stderr)
