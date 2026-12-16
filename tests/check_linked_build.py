"""Compile the two-room diagnostic from a pinned export. Never start Godot or a worker."""

import hashlib
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from src.training.divine import REVISION
from tests.check_divine_catalog import RUNS, VENDOR


ROOT = RUNS.parent
PINS = {
    "Core/PersistentNativeCombatEnvironment.cs":
        "1043393789A95779ADA2D3B6B009438B550B761A66B59852C264C2BF0D44EA0E",
    "GodotHost/Main.cs":
        "5FA6E2E56357A03BB24CCBF68B0B5F51E5F37F96717B60A0F786A1EB6BA5B4D5",
    "Protocol/Messages.cs":
        "0FB937F7499E70204AA14F557117E365B89A157E4F8590D27C6F497F079C2B0A",
    "Core/DeathProbe.cs":
        "760DB6E7C75E7CBD97A7612250F2E1C73DEB45F6B441529540107D54BDE33BE7",
}


def verify_sources(directory):
    for name, expected in PINS.items():
        path = directory / "src" / f"Sts2.NativeSim.{name}"
        data = path.read_bytes().replace(b"\r\n", b"\n")
        if hashlib.sha256(data).hexdigest().upper() != expected:
            raise ValueError(f"Unreviewed linked diagnostic source: {name}")


def build(directory):
    archive = directory / "sources.zip"
    subprocess.run(["git", "archive", "--format=zip", f"--output={archive}", REVISION,
                    "LICENSE", "NOTICE.md", ".gitattributes", "global.json", "Directory.Build.props",
                    "src/Sts2.NativeSim.Core", "src/Sts2.NativeSim.GodotHost",
                    "src/Sts2.NativeSim.Protocol"], cwd=VENDOR, check=True)
    with ZipFile(archive) as files:
        files.extractall(directory)
    subprocess.run(["git", "init", "-q"], cwd=directory, check=True)
    for name in ("startup", "battle", "linked"):
        subprocess.run(["git", "apply", ROOT / "patches" / f"divine-{name}.patch"],
                       cwd=directory, check=True)
    shutil.copyfile(ROOT / "tools/defeat-probe/DeathProbe.cs",
                    directory / "src/Sts2.NativeSim.Core/DeathProbe.cs")
    verify_sources(directory)
    project = "src/Sts2.NativeSim.GodotHost/Sts2.NativeSim.GodotHost.csproj"
    subprocess.run(["dotnet", "build", project, "-c", "Debug", "-m:1",
                    "-p:UseSharedCompilation=false", "-p:Optimize=true"], cwd=directory, check=True, timeout=120)


if __name__ == "__main__":
    with TemporaryDirectory(dir=RUNS, prefix="linked-") as temp:
        build(Path(temp))
    print("Linked source pins and build passed. No worker launched.")
