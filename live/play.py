"""Start a single opt-in game session with a frozen Ironclad policy."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import time
from uuid import UUID, uuid4

import numpy as np

from live.advisor import advise, load_champion

ROOT = Path(__file__).resolve().parents[1]
GAME = Path(r"D:\Steam\steamapps\common\Slay the Spire 2")
ASSEMBLY = "3fb1fa1bf0249087b706a5d0f062a60579e2f5b08df4ee477ddd6f2607f654d5"


def answer(packet, champion, rng):
    token = str(UUID(packet["request"]))
    try:
        options = advise(champion, packet["frame"])
        selected = rng.choice(len(options), p=[row["probability"] for row in options])
        return dict(request=token, **options[selected])
    except (KeyError, ValueError, TypeError) as error:
        return dict(request=token, error=str(error)[:256] or "Unsupported frame")


def service(folder, champion, game):
    rng = np.random.default_rng()
    request = folder / "request.json"
    tmp = folder / "reply.tmp"
    previous = None
    while game.poll() is None:
        time.sleep(0.05)
        try:
            stamp = request.stat().st_mtime_ns
            if stamp == previous:
                continue
            packet = json.loads(request.read_bytes())
            reply = answer(packet, champion, rng)
            tmp.write_text(json.dumps(reply, allow_nan=False), encoding="utf-8")
            tmp.replace(folder / "reply.json")
            previous = stamp
            print(reply.get("label") or reply["error"], flush=True)
        except FileNotFoundError:
            continue


def launch(generation=None):
    dll = GAME / "data_sts2_windows_x86_64" / "sts2.dll"
    if sha256(dll.read_bytes()).hexdigest() != ASSEMBLY:
        raise ValueError("Game build changed. Recheck mod compatibility first.")
    manifest = GAME / "mods" / "SpireObserver" / "SpireObserver.json"
    if json.loads(manifest.read_bytes())["version"] != "0.2.0" or not manifest.with_suffix(".dll").is_file():
        raise ValueError("Install Spire Observer 0.2.0 first")
    import win32gui
    if win32gui.FindWindow(None, "Slay the Spire 2"):
        raise ValueError("Close the existing game before starting a pilot session")
    champion = load_champion(ROOT / "runs/simulator-dashboard/act-training.sqlite3", generation)
    print(f"Frozen generation {champion.generation}, network {champion.network}. "
          "F8 starts or pauses this fight. F7 faster, F9 slower.", flush=True)
    session = uuid4().hex
    folder = Path(os.environ["LOCALAPPDATA"]) / "SpireSlayer" / "observer" / session
    folder.mkdir(parents=True)
    env = dict(os.environ, SPIRE_PILOT=session, SPIRE_OBSERVER="1", SteamAppId="2868840")
    game = subprocess.Popen([str(GAME / "SlayTheSpire2.exe")], cwd=GAME, env=env)
    try:
        service(folder, champion, game)
    finally:
        if game.poll() is not None:
            for name in ("request.json", "reply.tmp", "reply.json", "request.json.tmp"):
                (folder / name).unlink(missing_ok=True)
            folder.rmdir()


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--generation", type=int)
    try:
        launch(parser.parse_args().generation)
    except (ValueError, OSError, sqlite3.Error) as exc:
        parser.error(str(exc))
