"""Opt-in .NET 9 fake lifecycle to Python reward integration. No game or vendor code."""

import json
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

from src.training.two_fights import check_two_fights
from tests.test_two_fights import trace


def main():
    project = Path(__file__).resolve().parents[1] / "tools" / "defeat-probe"
    output = subprocess.check_output(
        ["dotnet", "run", "--project", str(project), "--", "--json"], text=True, timeout=90)
    outcomes = json.loads(output)
    # Exercise the campaign-only probe patch on the same fake lifecycle.
    with TemporaryDirectory() as tmp:
        source = "src/Sts2.NativeSim.Core/DeathProbe.cs"
        directory = Path(tmp)
        (directory / source).parent.mkdir(parents=True)
        for name in ("Program.cs", "DefeatProbe.csproj"):
            shutil.copyfile(project / name, directory / name)
        (directory / source).write_bytes((project / "DeathProbe.cs").read_bytes().replace(b"\r\n", b"\n"))
        patch = project.parents[1] / "patches/divine-campaign-encounters.patch"
        subprocess.run(["git", "apply", f"--include={source}", patch], cwd=directory, check=True)
        campaign = subprocess.check_output(
            ["dotnet", "run", "-p:DefineConstants=CAMPAIGN", "--", "--json"],
            cwd=directory, text=True, timeout=90)
        if json.loads(campaign) != outcomes:
            raise AssertionError("Campaign probe changed the legacy enemy ledger")
        subprocess.run(["git", "apply", f"--include={source}", patch.with_name("divine-underdocks.patch")],
                       cwd=directory, check=True)
        area = subprocess.check_output(
            ["dotnet", "run", "-p:DefineConstants=CAMPAIGN%3BUNDERDOCKS", "--", "--json"],
            cwd=directory, text=True, timeout=90)
        if json.loads(area) != outcomes:
            raise AssertionError("Underdocks probe changed the legacy enemy ledger")
        subprocess.run(["git", "apply", f"--include={source}", patch.with_name("divine-recovery.patch")],
                       cwd=directory, check=True)
        recovery = subprocess.check_output(
            ["dotnet", "run", "-p:DefineConstants=CAMPAIGN%3BUNDERDOCKS%3BRECOVERY", "--", "--json"],
            cwd=directory, text=True, timeout=90)
        if json.loads(recovery) != outcomes:
            raise AssertionError("Gas Bomb recovery changed the legacy enemy ledger")
        subprocess.run(["git", "apply", f"--include={source}", patch.with_name("divine-giant-reset.patch")],
                       cwd=directory, check=True)
        giant = subprocess.check_output(
            ["dotnet", "run", "-p:DefineConstants=CAMPAIGN%3BUNDERDOCKS%3BRECOVERY%3BGIANT_RESET", "--", "--json"],
            cwd=directory, text=True, timeout=90)
        if json.loads(giant) != outcomes:
            raise AssertionError("Giant reset changed the legacy enemy ledger")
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
