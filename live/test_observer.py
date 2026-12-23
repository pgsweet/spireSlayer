import json
from pathlib import Path
import subprocess
import tempfile
import unittest

from live.read_turn import read_turn


class ObserverTest(unittest.TestCase):
    def test_dotnet_to_python(self):
        with tempfile.TemporaryDirectory() as folder:
            project = Path(__file__).parent / "checks" / "Fixture.csproj"
            subprocess.run(["dotnet", "run", "--project", str(project),
                            "-p:UseSharedCompilation=false", "--", folder], check=True)
            path, = Path(folder).glob("turn-*.json")
            self.assertEqual(path.suffix, ".json")
            event = read_turn(path)
            self.assertEqual(event["sequence"], 2)
            self.assertEqual(event["turn"], {
                "hp": 51, "max_hp": 80, "block": 3, "energy": 3,
                "hand": [{"id": "A", "upgrades": 1}, {"id": "A", "upgrades": 0}],
                "enemies": [{"id": "B", "hp": 7, "max_hp": 10, "block": 0}],
                "relics": ["C"],
            })
            path.write_text(json.dumps(dict(event, schema=2)))
            with self.assertRaisesRegex(ValueError, "Unsupported"):
                read_turn(path)


if __name__ == "__main__":
    unittest.main()
