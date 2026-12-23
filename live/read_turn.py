"""Print one historical turn-start event. No policy or control code."""
import argparse
from datetime import datetime
import json
import os
from pathlib import Path
from uuid import UUID


def read_turn(path):
    event = json.loads(path.read_bytes())
    if event["schema"] != 1 or event["kind"] != "player_turn_started":
        raise ValueError("Unsupported observer event")
    UUID(event["session"])
    if datetime.fromisoformat(event["captured_at"]).tzinfo is None:
        raise ValueError("Missing capture timezone")
    if type(event["sequence"]) is not int or event["sequence"] < 1:
        raise ValueError("Invalid event sequence")
    turn = event["turn"]
    for key in ("hp", "max_hp", "block", "energy"):
        if type(turn[key]) is not int:
            raise ValueError("Invalid player stats")
    for key in ("hand", "enemies", "relics"):
        if not isinstance(turn[key], list):
            raise ValueError("Invalid combat inventory")
    return event


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pid", type=int, help="Game process ID")
    args = parser.parse_args()
    root = Path(os.environ["LOCALAPPDATA"]) / "SpireSlayer" / "observer"
    try:
        print(json.dumps(read_turn(root / f"turn-{args.pid}.json"), indent=2))
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.error(str(error))
