import io
import json
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from PIL import Image

from src.training.observations import encode_observation
from tests.test_combat import cost, damaged_hud, draw_number
from tests.test_intent import attack, debuff
from tests.test_titles import draw_title

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1] / "src"), *sys.path]):
    import main


class CliTests(unittest.TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(TemporaryDirectory()))
        self.path = self.folder / "01.png"
        Image.new("RGB", (3, 2), (15, 125, 200)).save(self.path)
        self.original = self.path.read_bytes()
        self.stdout = self.enterContext(redirect_stdout(io.StringIO()))
        self.stderr = self.enterContext(redirect_stderr(io.StringIO()))
        self.capture = self.enterContext(patch.object(main, "ScreenCapture"))
        self.capture.return_value.capture.return_value = main.Frame.from_png(self.path)
        self.sleep = self.enterContext(patch("time.sleep"))

    def test_replay_is_offline_and_separate(self):
        debug = self.folder / "annotated"
        Image.new("RGB", (5, 3)).save(self.folder / "00.PNG")
        (self.folder / "notes.txt").touch()
        args = ["--replay", str(self.folder), "--debug-dir", str(debug)]
        for _ in range(2):
            self.assertEqual(main.main(args), 0)
        lines = self.stdout.getvalue().splitlines()
        self.assertEqual(lines[:2], lines[2:])
        self.assertIn("00.PNG (5x3)", lines[0])
        self.assertIn("01.png (3x2)", lines[1])
        self.assertTrue((debug / "01.png").is_file())
        self.capture.assert_not_called()
        self.sleep.assert_not_called()
        self.assertEqual(self.path.read_bytes(), self.original)
        frame = main.Frame.from_png(self.path)
        np.testing.assert_array_equal(frame.bgr[0, 0], [200, 125, 15])
        with self.assertRaises(ValueError):
            frame.screen_point(0, 0)

    def test_invalid_and_empty_replay_never_grab(self):
        empty = self.folder / "empty"
        empty.mkdir()
        bad = self.folder / "bad.png"
        bad.write_bytes(b"not a png")
        for path in [empty, bad, self.folder / "missing.png"]:
            with self.subTest(path=path):
                self.assertEqual(main.main(["--replay", str(path)]), 1)
        self.capture.assert_not_called()

    def test_replay_reports_hp_and_energy(self):
        pixels = damaged_hud()
        cost(pixels, 800, 1250, "0")
        cost(pixels, 1050, 1190, "X")
        Image.fromarray(pixels[:, :, ::-1]).save(self.path)
        self.assertEqual(main.main(["--replay", str(self.path)]), 0)
        line = self.stdout.getvalue()
        self.assertIn("player HP 17/80", line)
        self.assertIn("energy 0/3", line)
        self.assertIn("enemy 1 HP 0/39", line)
        self.assertIn("intent: unknown", line)
        self.assertIn("visible costs: 0 ?", line)
        self.assertNotIn("slots:", line)
        self.capture.assert_not_called()

    def test_json_observations_preserve_costs_duplicates_and_unknowns(self):
        pixels = damaged_hud()
        attack(pixels, 1860, 540, "9")
        for x, value in [(600, "0"), (840, "X"), (1080, "1"), (1320, "2")]:
            cost(pixels, x, 1200, value)
        for x in (600, 840):
            draw_title(pixels, (x + 141, 1218), "Bash")
        draw_title(pixels, (1221, 1218), "Defend+", green=True)
        draw_number(pixels, (741, 1140), "1", 42)
        Image.fromarray(pixels[:, :, ::-1]).save(self.folder / "02-private-seed.png")
        args = ["--replay", str(self.folder), "--json"]
        self.assertEqual(main.main(args), 0)
        output = self.stdout.getvalue()
        self.assertNotIn("private-seed", output)
        unknown, frame = map(json.loads, output.splitlines())
        self.assertIsNone(unknown["combat"])
        self.assertIsNone(unknown["offers"])
        self.assertIsNone(frame["offers"])
        self.assertEqual(frame["catalog_build"], "v0.111.1")
        combat = frame["combat"]
        self.assertEqual(combat["energy"], [0, 3])
        self.assertEqual(combat["visible_enemies"][0]["displayed_damage"], 9)
        cards = combat["visible_cards"]
        self.assertEqual([card["displayed_cost"] for card in cards], [0, None, 1, 2])
        self.assertEqual([card["slot"] for card in cards], [1, None, None, None])
        self.assertEqual(cards[0]["definition"], cards[1]["definition"])
        self.assertEqual(cards[0]["definition"]["printed_cost"], 2)
        self.assertEqual(cards[0]["definition"]["effects"], [
            {"kind": "damage", "amount": 8}, {"kind": "vulnerable", "amount": 2}
        ])
        self.assertTrue(cards[2]["definition"]["upgraded"])
        self.assertIsNone(cards[3]["definition"])
        with self.assertRaises(ValueError):
            encode_observation(unknown)
        vector = encode_observation(frame)
        self.assertTrue(np.isfinite(vector).all())
        cards[1]["displayed_cost"] = 0
        self.assertFalse(np.array_equal(vector, encode_observation(frame)))
        self.capture.assert_not_called()

    def test_act_opening_is_read_only_and_distinct_from_combat(self):
        offers = ("Silver Crucible", "Precise Scissors", "Lead Paperweight")
        args = ["--replay", str(self.path)]
        with patch.object(main, "read_offers", return_value=offers):
            self.assertEqual(main.main([*args, "--json"]), 0)
            self.assertEqual(main.main(args), 0)
        record, line = self.stdout.getvalue().splitlines()
        self.assertIsNone(json.loads(record)["combat"])
        self.assertEqual(json.loads(record)["offers"], list(offers))
        self.assertIn(" | ".join(offers), line)
        self.capture.assert_not_called()

    def test_live_json_is_one_record_and_still_saves_png(self):
        path = self.folder / "live.png"
        self.assertEqual(main.main(["--output", str(path), "--json"]), 0)
        self.assertIsNone(json.loads(self.stdout.getvalue())["combat"])
        self.assertTrue(path.is_file())
        self.capture.assert_called_once()

    def test_replay_prints_observed_intent_and_slots(self):
        pixels = damaged_hud()
        pixels[990:1020, 1865:1975] = 0
        draw_number(pixels, (1920, 1006), "25/39")
        attack(pixels, 1860, 540, "9")
        debuff(pixels, 1930, 546)
        cost(pixels, 800, 1250, "2")
        cost(pixels, 1050, 1190, "1")
        draw_number(pixels, (940, 1190), "1", 42)
        Image.fromarray(pixels[:, :, ::-1]).save(self.path)
        self.assertEqual(main.main(["--replay", str(self.path)]), 0)
        line = self.stdout.getvalue()
        self.assertIn("enemy 1 HP 25/39", line)
        self.assertIn("intent: attack 9 + debuff", line)
        self.assertIn("visible costs: 2 1, slots: 1 ?", line)
        self.capture.assert_not_called()

    def test_reject_debug_collision_before_capture(self):
        for mode in ["--output", "--replay"]:
            with self.subTest(mode=mode):
                self.capture.reset_mock()
                args = [mode, str(self.path), "--debug-dir", str(self.folder)]
                self.assertEqual(main.main(args), 1)
                self.capture.assert_not_called()
                self.assertEqual(self.path.read_bytes(), self.original)

    def test_live_failure_preserves_previous_image(self):
        self.capture.return_value.capture.side_effect = main.WindowNotFoundError("missing")
        self.assertEqual(main.main(["--output", str(self.path)]), 1)
        self.assertIn("missing", self.stderr.getvalue())
        self.assertEqual(self.path.read_bytes(), self.original)

    def test_partial_write_preserves_previous_image(self):
        def failed_save(image, file, *args, **kwargs):
            if hasattr(file, "write"):
                file.write(b"partial")
            else:
                Path(file).write_bytes(b"partial")
            raise OSError("disk full")

        with patch.object(Image.Image, "save", failed_save):
            self.assertEqual(main.main(["--output", str(self.path)]), 1)
        self.assertEqual(self.path.read_bytes(), self.original)
        self.assertEqual(list(self.folder.iterdir()), [self.path])

    def test_default_live_command_waits_and_saves_one_image(self):
        target = self.folder / "screen.png"
        with patch.object(main, "SCREENSHOT_PATH", target):
            self.assertEqual(main.main([]), 0)
        self.sleep.assert_called_once_with(5)
        self.capture.assert_called_once_with(window_title="Slay the Spire 2")
        self.capture.return_value.capture.assert_called_once_with()
        with Image.open(target) as image:
            self.assertEqual(image.getpixel((1, 1)), (15, 125, 200))
