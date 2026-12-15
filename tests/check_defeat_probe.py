"""Opt-in .NET 9 fake lifecycle to Python reward integration. No game or vendor code."""

import json
from pathlib import Path
import subprocess

from src.training.two_fights import check_two_fights
from tests.test_two_fights import trace


def main():
    project = Path(__file__).resolve().parents[1] / "tools" / "defeat-probe"
    output = subprocess.check_output(
        ["dotnet", "run", "--project", str(project), "--", "--json"], text=True, timeout=90)
    outcomes = json.loads(output)
    frames = trace(loss=True)
    player, *enemies = frames[-2]["observation"]["combat"]["creatures"]
    survivor = dict(enemies[0], combat_id=1, model_id="B")
    frames[-2]["observation"]["combat"]["creatures"] = [
        player, survivor, dict(enemies[0], combat_id=3), dict(enemies[0], combat_id=7)]
    frames[-1]["observation"]["combat"]["creatures"][1] = survivor
    frames[-1]["enemy_outcomes"] = outcomes
    result = check_two_fights(frames)
    if result.second_won or result.enemy_points != 2:
        raise AssertionError(f"Expected one defeat per fight despite loss, got {result}")
    print("DeathProbe -> linked loss: 2 points; no points for escape, revival or player death.")


if __name__ == "__main__":
    main()
