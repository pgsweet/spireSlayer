"""Opt-in Windows startup test. Loads local game code; never requests a run."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from src.training.divine import REVISION
from src.training.storage import unique_fields


RUNS = Path(__file__).resolve().parents[1] / "runs"
VENDOR = RUNS / "vendor/divine-sts2"
PROJECT = VENDOR / "src/Sts2.NativeSim.GodotHost"
ENGINE = "Godot_v4.5.1-stable_mono_win64"
# For opt-in diagnostics only. Do not add these to the training reader.
BUILD = {
    "assembly_sha256": "3FB1FA1BF0249087B706A5D0F062A60579E2F5B08DF4EE477DDD6F2607F654D5",
    "pck_sha256": "017D057CE779658B30A85AC5E02DA1CE21A6030C4EE5C1ACFCBC12B4F3ED2675",
}
METHODS = ("hello", "catalog", "close")


def verify(path, expected):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest().upper() != expected:
            raise ValueError(f"Unreviewed file: {path.name}")


def summarize(stdout):
    # Godot and the game write startup logs to the same pipe as RPC responses.
    rows = [json.loads(line, object_pairs_hook=unique_fields)
            for line in stdout.splitlines() if line.lstrip().startswith("{")]
    if tuple(row["id"] for row in rows) != METHODS or any(row["ok"] is not True for row in rows):
        raise ValueError("Expected successful hello, catalog and close responses in order")
    hello, catalog, close = (row["result"] for row in rows)
    if (hello["server"] != "sts2-native-sim-godot" or hello["protocol_version"] != 1
            or hello["observation_schema_version"] != 2 or close["closed"] is not True):
        raise ValueError("Unexpected protocol or shutdown")
    for response in (hello, catalog):
        if any(response["game_build"].get(k) != v for k, v in BUILD.items()):
            raise ValueError("Unexpected game build")

    counts = {}
    for category in ("cards", "characters", "encounters"):
        entries = catalog[category]
        if not isinstance(entries, list) or not entries:
            raise ValueError(f"Empty or invalid {category}")
        ids = [item["model_id"] for item in entries]
        if not all(isinstance(i, str) and i for i in ids) or len(set(ids)) != len(ids):
            raise ValueError(f"Invalid or duplicate IDs in {category}")
        counts[category] = len(ids)
    if not any(c["model_id"] == "IRONCLAD" for c in catalog["characters"]):
        raise ValueError("Missing Ironclad")
    targets = {card["model_id"]: card["target_type"] for card in catalog["cards"]}
    if (targets.get("BASH"), targets.get("STRIKE_IRONCLAD"), targets.get("DEFEND_IRONCLAD")) != (
            "AnyEnemy", "AnyEnemy", "Self"):
        raise ValueError("Missing starter card or unexpected target type")
    return counts


def worker_env(temp):
    keep = ("SystemRoot", "WINDIR", "PATH", "COMSPEC", "SystemDrive", "ProgramFiles")
    env = {key: os.environ[key] for key in keep if key in os.environ}
    env.update(HOME=temp, USERPROFILE=temp, APPDATA=temp, LOCALAPPDATA=temp,
               TEMP=temp, TMP=temp, DOTNET_CLI_HOME=temp, DOTNET_EnableDiagnostics="0",
               DOTNET_CLI_TELEMETRY_OPTOUT="1", DOTNET_NOLOGO="1")
    return env


def query(engine, dll, scratch):
    requests = "".join(json.dumps(dict(id=m, method=m, params={})) + "\n" for m in METHODS)
    with TemporaryDirectory(dir=scratch) as temp:
        result = subprocess.run(
            [engine, "--headless", "--log-file", Path(temp) / "godot.log",
             "--path", PROJECT, "--", "--server", dll],
            input=requests, cwd=temp, env=worker_env(temp), timeout=30, text=True,
            encoding="utf-8", errors="replace", capture_output=True,
        )
        if result.returncode:
            raise RuntimeError(f"Godot exited {result.returncode}: {result.stderr[:600]}")
        return summarize(result.stdout)


def runtime_paths(root):
    dll = root.resolve() / "data_sts2_windows_x86_64/sts2.dll"
    return RUNS / ENGINE / (ENGINE + ".exe"), dll


def verified_runtime(root):
    engine, dll = runtime_paths(root)
    verify(dll, BUILD["assembly_sha256"])
    verify(root / "SlayTheSpire2.pck", BUILD["pck_sha256"])
    verify(engine, "C369B7B92C30100F3EEDE92410BD02A4BB024562860DEE94C33399BEA1C77C9B")
    return engine, dll


def check(root):
    engine, dll = verified_runtime(root)
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=VENDOR, text=True)
    if revision.strip() != REVISION:
        raise ValueError("Unexpected Divine revision")
    verify(VENDOR / "src/Sts2.NativeSim.Core/PersistentNativeCombatEnvironment.cs",
           "DDC32ED633BE9AE4A9B999386507507D24B336D61E51F9178B16808A56C23285")
    return query(engine, dll, RUNS)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("game_root", type=Path)
    try:
        print(json.dumps(check(parser.parse_args().game_root)))
    except (OSError, subprocess.SubprocessError, KeyError, TypeError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"Catalog check failed: {exc}\n")
