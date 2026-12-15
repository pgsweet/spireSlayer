"""Opt-in headless simulator diagnostic. Never use these results for fitness."""

import argparse
import hashlib
import json
from pathlib import Path
import random
import subprocess
from tempfile import TemporaryDirectory
from threading import Timer

from src.training.storage import unique_fields
from tests.check_divine_catalog import BUILD, RUNS, verified_runtime, verify, worker_env


SOURCE = RUNS / "divine-combat/src"
SCENARIO = dict(game_build=BUILD, seed="SPIRETEST1", character="IRONCLAD", ascension=0,
                encounter="SHRINKER_BEETLE_WEAK", current_hp=80, max_hp=80, deck=[],
                use_character_starting_loadout=True)
MAX_STEPS = 80


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify_state(result, build, turn):
    obs = result["observation"]
    combat, decision = obs["combat"], obs["decision"]
    ended, won = result["terminated"], result["victory"]
    actions = result["legal_actions"]
    digest = result["state_hash"]
    require(isinstance(digest, str) and len(digest) == 64
            and not set(digest) - set("0123456789ABCDEF"), "Invalid state hash")
    require(obs["game_build"] == build and obs["schema_version"] == 2
            and obs["run"]["seed"] == SCENARIO["seed"] and obs["run"]["ascension"] == 0,
            "Scenario changed")
    require(type(ended) is bool and type(won) is bool and obs["terminal"] is ended
            and obs["victory"] is won and obs.get("outstanding_choice") is None
            and actions == decision["legal_actions"] and isinstance(actions, list),
            "Conflicting decision or result")
    creatures = combat["creatures"]
    player, = [c for c in creatures if c["side"] == "Player"]
    enemies = [c for c in creatures if c["side"] == "Enemy"]
    require(player["model_id"] == "IRONCLAD" and len(enemies) <= 1
            and all(e["model_id"] == "SHRINKER_BEETLE" for e in enemies)
            and len(creatures) == 1 + len(enemies)
            and all(c["alive"] is (c["hp"] > 0) for c in creatures), "Unexpected combatants")
    alive = player["alive"]
    enemy_alive = any(e["alive"] for e in enemies)
    require(ended == (not alive or not enemy_alive) and won == (alive and not enemy_alive),
            "Result contradicts combatants")
    if ended:
        require(not actions and decision["kind"] == "terminal", "Expected terminal decision only")
        return

    require(decision["kind"] == "combat_action" and combat["phase"] == "Play"
            and combat["turn"] == turn, "Unexpected combat phase or turn")
    hand, = [p["cards"] for p in combat["piles"] if p["name"] == "Hand"]
    require(len({a["action_id"] for a in actions}) == len(actions)
            and sum(a["kind"] == "end_turn" for a in actions) == 1, "Ambiguous actions")
    played = set()
    for action in actions:
        require(isinstance(action["action_id"], str) and action["action_id"], "Missing action ID")
        if action["kind"] == "end_turn":
            continue
        require(action["kind"] == "play_card", "Noncombat action")
        params = action["parameters"]
        card, = [c for c in hand if c["net_id"] == params["card_id"]
                 and c["instance_id"] == params["instance_id"]]
        require(card["net_id"] not in played, "Duplicate hand action")
        played.add(card["net_id"])
        target = {"Self": None, "AnyEnemy": enemies[0]["combat_id"]}[card["target_type"]]
        require(params.get("target_id") == target, "Invalid card target")


def battle(call, reference=None):
    hello = call("hello")
    build = hello["game_build"]
    require(hello["server"] == "sts2-native-sim-godot" and hello["protocol_version"] == 1
            and hello["observation_schema_version"] == 2
            and all(build[k] == v for k, v in BUILD.items()), "Wrong host or build")
    # A seeded sampler exercises the transport, not a strategy or training policy.
    sampler = random.Random(42)
    result = call("reset", SCENARIO)
    trace = []
    turn = 1
    for step in range(MAX_STEPS + 1):
        verify_state(result, build, turn)
        obs = result["observation"]
        if step == 0:
            combat = obs["combat"]
            piles = {p["name"]: len(p["cards"]) for p in combat["piles"]}
            require(not result["terminated"] and combat["energy"] == 3
                    and piles == {"Hand": 5, "DrawPile": 5, "DiscardPile": 0,
                                  "ExhaustPile": 0, "PlayPile": 0}
                    and len(result["legal_actions"]) == 6, "Unexpected opening")
        point = dict(state_hash=result["state_hash"], observation=obs)
        trace.append(point)
        if reference is not None:
            require(step < len(reference), "Unexpected extra transition")
            for key in ("observation", "state_hash"):
                require(point[key] == reference[step][key], f"{key} diverged at decision {step}")
        if result["terminated"]:
            require(reference is None or len(reference) == len(trace), "Unexpected early result")
            return trace
        if step == MAX_STEPS:
            break
        action = sampler.choice(result["legal_actions"])
        point["action"] = action["action_id"]
        require(reference is None or reference[step].get("action") == point["action"],
                f"Action diverged at decision {step}")
        if action["kind"] == "end_turn":
            turn += 1
        result = call("step", {"action_id": point["action"]})
        require(result["transition"]["action_id"] == point["action"], "Unconfirmed action")
    raise ValueError("Step limit reached without result")


def execute(engine, dll, reference=None):
    with TemporaryDirectory(dir=RUNS) as temp:
        cmd = [engine, "--headless", "--log-file", Path(temp) / "godot.log",
               "--path", SOURCE / "Sts2.NativeSim.GodotHost", "--", "--server", dll]
        with subprocess.Popen(cmd, cwd=temp, env=worker_env(temp), stdin=subprocess.PIPE,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True, encoding="utf-8", errors="replace") as worker:
            serial = 0

            def call(method, params=None):
                nonlocal serial
                serial += 1
                request = dict(id=str(serial), method=method, params=params or {})
                worker.stdin.write(json.dumps(request) + "\n")
                worker.stdin.flush()
                for line in worker.stdout:
                    if not line.lstrip().startswith("{"):
                        continue
                    reply = json.loads(line, object_pairs_hook=unique_fields)
                    require(reply["id"] == request["id"], "Unexpected reply ID")
                    if reply["ok"] is not True:
                        raise RuntimeError(f"{method}: {reply['error']['message']}")
                    return reply["result"]
                raise RuntimeError("Worker timed out or closed before reply")

            deadline = Timer(30, worker.kill)
            deadline.start()
            try:
                trace = battle(call, reference)
                require(call("close")["closed"] is True, "Missing shutdown confirmation")
                worker.communicate(timeout=5)
                require(worker.returncode == 0, "Worker failed on shutdown")
                return trace
            finally:
                deadline.cancel()
                if worker.poll() is None:
                    worker.kill()
                    worker.wait()


def summary(trace):
    last = trace[-1]["observation"]
    require(last["terminal"] is True, "Incomplete trace")
    player, = [c for c in last["combat"]["creatures"] if c["side"] == "Player"]
    encoded = json.dumps(trace, sort_keys=True, allow_nan=False).encode()
    return dict(seed=SCENARIO["seed"], actions=len(trace) - 1, turn=last["combat"]["turn"],
                victory=last["victory"], hp=player["hp"], trace_sha256=hashlib.sha256(encoded).hexdigest())


def check(root):
    engine, dll = verified_runtime(root)
    verify(SOURCE / "Sts2.NativeSim.Core/PersistentNativeCombatEnvironment.cs",
           "F335FF5F4BC30A760AAD45B167CB45EE50407799228A4966FE0600D2C874B3B5")
    verify(SOURCE / "Sts2.NativeSim.GodotHost/Main.cs",
           "C0019AA5AB7F8FF89F5B4A330B2ADF50E9418E3639726A4D025D5A08A1D5C7E6")
    first = execute(engine, dll)
    return summary(execute(engine, dll, first))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("game_root", type=Path)
    parser.add_argument("--isolated-simulator", action="store_true", required=True,
                        help="Confirm a trusted build and OS isolation from real saves")
    try:
        print(json.dumps(check(parser.parse_args().game_root)))
    except (OSError, subprocess.SubprocessError, KeyError, TypeError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"Battle check failed: {exc}\n")
