"""Synthetic checks only. No game, .NET, Godot, or vendor checkout needed."""

import json
import unittest
from pathlib import Path
from subprocess import CompletedProcess
from tempfile import TemporaryDirectory
from unittest.mock import patch

from tests import check_divine_catalog as probe


def replies():
    hello = dict(server="sts2-native-sim-godot", protocol_version=1,
                 observation_schema_version=2, game_build=dict(probe.BUILD))
    catalog = dict(game_build=dict(probe.BUILD), characters=[dict(model_id="IRONCLAD")],
                   encounters=[dict(model_id="sample")],
                   cards=[dict(model_id=name, target_type=target) for name, target in
                          [("BASH", "AnyEnemy"), ("STRIKE_IRONCLAD", "AnyEnemy"),
                           ("DEFEND_IRONCLAD", "Self")]])
    return [dict(id=name, ok=True, result=result) for name, result in
            zip(("hello", "catalog", "close"), (hello, catalog, dict(closed=True)))]


def output(rows):
    return "Godot startup log\n" + "\n".join(map(json.dumps, rows))


class CatalogTests(unittest.TestCase):
    def test_only_requests_catalog_and_closes(self):
        with TemporaryDirectory() as tmp, patch.object(probe.subprocess, "run") as run:
            run.return_value = CompletedProcess([], 0, output(replies()), "")
            counts = probe.query(Path("godot.exe"), Path("sts2.dll"), Path(tmp))
            self.assertEqual(counts, {"cards": 3, "characters": 1, "encounters": 1})
            args, kwargs = run.call_args
            self.assertIn("--headless", args[0])
            self.assertIn("--server", args[0])
            messages = list(map(json.loads, kwargs["input"].splitlines()))
            self.assertEqual(messages, [dict(id=m, method=m, params={})
                                        for m in ("hello", "catalog", "close")])
            self.assertEqual(kwargs["env"]["APPDATA"], str(kwargs["cwd"]))
            self.assertFalse(Path(kwargs["cwd"]).exists())
            run.return_value.returncode = 1
            with self.assertRaises(RuntimeError):
                probe.query(Path("godot.exe"), Path("sts2.dll"), Path(tmp))

    def test_rejects_partial_or_unexpected_replies(self):
        for rows in (replies()[:-1], replies()[::-1], replies() + replies()[:1]):
            with self.assertRaises(ValueError):
                probe.summarize(output(rows))
        for index, field, value in [
            (0, "game_build", {}), (0, "protocol_version", 2), (1, "game_build", {}),
            (1, "encounters", []), (1, "characters", [dict(model_id="OTHER")]),
            (1, "cards", replies()[1]["result"]["cards"] * 2), (2, "closed", False),
        ]:
            rows = replies()
            rows[index]["result"][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                probe.summarize(output(rows))
        rows = replies()
        rows[1]["ok"] = False
        with self.assertRaises(ValueError):
            probe.summarize(output(rows))
        rows = replies()
        rows[1]["result"]["cards"][0]["target_type"] = "Self"
        with self.assertRaises(ValueError):
            probe.summarize(output(rows))

    def test_unrecognized_install_never_launches(self):
        with TemporaryDirectory() as tmp, patch.object(probe, "query") as query:
            root = Path(tmp)
            dll = root / "data_sts2_windows_x86_64" / "sts2.dll"
            dll.parent.mkdir()
            dll.write_bytes(b"unreviewed")
            with self.assertRaisesRegex(ValueError, "sts2.dll"):
                probe.check(root)
            query.assert_not_called()
