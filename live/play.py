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

from live.advisor import PPOActor, choose, load_champion
from live.routes import RoutePlanner
from src.ppo_checkpoint import Checkpoints

ROOT = Path(__file__).resolve().parents[1]
GAME = Path(r"D:\Steam\steamapps\common\Slay the Spire 2")
ASSEMBLY = "3fb1fa1bf0249087b706a5d0f062a60579e2f5b08df4ee477ddd6f2607f654d5"


def answer(packet, champion, rng, *, planner=None):
    token = str(UUID(packet["request"]))
    try:
        frame = packet["frame"]
        if planner is not None:
            if planner.champion is not champion:
                raise ValueError("Route planner has a different champion")
            obs = frame["observation"]
            if obs["decision"]["kind"] == "map_choice":
                return dict(request=token, **planner.choose(frame))
            if isinstance(obs.get("event"), dict) and obs["event"].get("model_id") == "NEOW":
                planner.reset()
        return dict(request=token, **choose(champion, frame, rng))
    except (KeyError, ValueError, TypeError) as error:
        return dict(request=token, error=str(error)[:256] or "Unsupported frame")


def service(folder, champion, game, *, planner=None):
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
            reply = answer(packet, champion, rng, planner=planner)
            tmp.write_text(json.dumps(reply, allow_nan=False), encoding="utf-8")
            tmp.replace(folder / "reply.json")
            previous = stamp
            if __name__ == "__main__" and sys.stdout is not None:
                print(reply.get("label") or reply["error"], flush=True)
                if (planner and "action_id" in reply
                        and packet["frame"]["observation"]["decision"]["kind"] == "map_choice"):
                    print(" → ".join(f"{s.room} ({s.col + 1})" for s in planner.steps), flush=True)
        except FileNotFoundError:
            continue


def game_open():
    """Check the desktop without changing focus."""
    import win32gui
    return bool(win32gui.FindWindow(None, "Slay the Spire 2"))


def launch_selected(run_id, generation, network):
    """Start the exact saved parent picked in the dashboard, or fail closed."""
    selection = run_id, generation, network
    if (any(type(i) is not int for i in selection)
            or run_id < 1 or generation < 1 or network < 0):
        raise ValueError("Invalid champion selection")
    return _start(generation, selection)


def launch_ppo(run_id, update):
    """The dashboard must name a specific saved update, never a moving default."""
    if type(run_id) is not int or type(update) is not int or run_id < 1 or update < 1:
        raise ValueError("Invalid PPO selection")
    return _start(None, ppo_selection=(run_id, update))


def _start(generation, selection=None, *, audit=False, ppo_selection=None):
    dll = GAME / "data_sts2_windows_x86_64" / "sts2.dll"
    if sha256(dll.read_bytes()).hexdigest() != ASSEMBLY:
        raise ValueError("Game build changed. Recheck mod compatibility first.")
    manifest = GAME / "mods" / "SpireObserver" / "SpireObserver.json"
    mod = json.loads(manifest.read_bytes()) if manifest.is_file() else None
    ppo_versions = ("0.6.0", "0.7.0", "0.8.0", "0.8.1", "0.9.0", "0.9.1", "0.9.2")
    if (not isinstance(mod, dict) or mod.get("version") not in ("0.3.0", "0.4.0", "0.5.0", *ppo_versions)
            or not manifest.with_suffix(".dll").is_file()):
        raise ValueError(f"Install Spire Observer {ppo_versions[-1]} first")
    if audit and mod["version"] == "0.3.0":
        raise ValueError(f"Install Spire Observer {ppo_versions[-1]} for decision audits")
    if game_open():
        raise ValueError("Close the existing game before starting a pilot session")
    directory = ROOT / "runs/simulator-dashboard"
    if ppo_selection is not None:
        if generation is not None or selection is not None:
            raise ValueError("Choose one Live Play model")
        if mod["version"] not in ppo_versions:
            raise ValueError(f"Install Spire Observer {', '.join(ppo_versions[:-1])} or {ppo_versions[-1]} for PPO")
        champion = PPOActor(*Checkpoints(directory).load_actor(*ppo_selection))
        # Verifying a long run can take seconds. The game may have started meanwhile.
        if game_open():
            raise ValueError("Close the existing game before starting a pilot session")
    else:
        champion = load_champion(directory / "act-training.sqlite3", generation)
        if selection is not None and selection != (champion.run_id, champion.generation, champion.network):
            raise ValueError("The selected champion has changed. Refresh Live Play.")
    session = uuid4().hex
    folder = Path(os.environ["LOCALAPPDATA"]) / "SpireSlayer" / "observer" / session
    folder.mkdir(parents=True)
    env = dict(os.environ, SPIRE_PILOT=session, SPIRE_OBSERVER="1", SteamAppId="2868840")
    env["SPIRE_PILOT_AUDIT"] = "1" if audit else "0"
    created = False
    try:
        if audit:
            with folder.with_suffix(".jsonl").open("x", encoding="utf-8") as stream:
                created = True
                header = dict(event="session", run_id=champion.run_id, version=mod["version"])
                if isinstance(champion, PPOActor):
                    header.update(update=champion.update)
                else:
                    header.update(generation=champion.generation, network=champion.network)
                stream.write(json.dumps(header) + "\n")
        game = subprocess.Popen([str(GAME / "SlayTheSpire2.exe")], cwd=GAME, env=env)
    except OSError:
        if created:
            folder.with_suffix(".jsonl").unlink(missing_ok=True)
        folder.rmdir()
        raise
    return folder, champion, game


def monitor(folder, champion, game, *, plan_route=False):
    """Serve the frozen parent for the life of this game process."""
    try:
        service(folder, champion, game, planner=RoutePlanner(champion) if plan_route else None)
    finally:
        if game.poll() is not None:
            for name in ("request.json", "reply.tmp", "reply.json", "request.json.tmp"):
                (folder / name).unlink(missing_ok=True)
            folder.rmdir()


def launch(generation=None, *, audit=False, plan_route=False, ppo_selection=None):
    folder, champion, game = _start(generation, audit=audit, ppo_selection=ppo_selection)
    if audit:
        print(f"Decision audit at {folder.with_suffix('.jsonl')}", flush=True)
    label = (f"PPO update {champion.update}" if isinstance(champion, PPOActor)
             else f"generation {champion.generation}, network {champion.network}")
    print(f"Frozen {label}. "
          "F8 starts or pauses the run. F7 faster, F9 slower.", flush=True)
    monitor(folder, champion, game, plan_route=plan_route)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--generation", type=int)
    source.add_argument("--ppo", type=int, nargs="?", default=argparse.SUPPRESS, metavar="UPDATE",
                        help="Use the latest PPO actor or specify a retained update")
    parser.add_argument("--audit", action="store_true", help="Keep a local record of offers and dispatched actions")
    parser.add_argument("--plan-route", action="store_true", help="Plan a route to the boss before entering rooms")
    try:
        args = parser.parse_args()
        launch(args.generation, audit=args.audit, plan_route=args.plan_route,
               ppo_selection=(None, args.ppo) if hasattr(args, "ppo") else None)
    except (ValueError, OSError, sqlite3.Error) as exc:
        parser.error(str(exc))
