"""Opt-in headless simulator diagnostic. Never use these results for fitness."""

import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import time
from tempfile import TemporaryDirectory
from threading import Timer

import numpy as np

from src import ppo_profile
from src.training.divine import _project_turn
from src.training.first_battle import ACTIONS, INPUTS, FirstBattle
from src.training.policy import NeuralPolicy
from src.training.storage import unique_fields

from tests.check_divine_catalog import BUILD, RUNS, verified_runtime, verify, worker_env


SOURCE = RUNS / "divine-combat/src"
SCENARIO = dict(game_build=BUILD, seed="SPIRETEST1", character="IRONCLAD", ascension=0,
                encounter="SHRINKER_BEETLE_WEAK", current_hp=80, max_hp=80, deck=[],
                use_character_starting_loadout=True)
MAX_STEPS = 80
SEEDS = (SCENARIO["seed"], "SPIRETEST2")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify_state(result, build, turn, seed):
    obs = result["observation"]
    combat, decision = obs["combat"], obs["decision"]
    ended, won = result["terminated"], result["victory"]
    actions = result["legal_actions"]
    digest = result["state_hash"]
    require(isinstance(digest, str) and len(digest) == 64
            and not set(digest) - set("0123456789ABCDEF"), "Invalid state hash")
    require(obs["game_build"] == build and type(obs["schema_version"]) is int
            and obs["schema_version"] == 2 and obs["run"]["seed"] == seed
            and type(obs["run"]["ascension"]) is int and obs["run"]["ascension"] == 0,
            "Scenario changed")
    require(type(ended) is bool and type(won) is bool and obs["terminal"] is ended
            and obs["victory"] is won and obs.get("outstanding_choice") is None
            and obs.get("outstanding_rewards") is None
            and actions == decision["legal_actions"] and isinstance(actions, list),
            "Conflicting decision or result")
    creatures = combat["creatures"]
    player, = [c for c in creatures if c["side"] == "Player"]
    enemies = [c for c in creatures if c["side"] == "Enemy"]
    require(player["model_id"] == "IRONCLAD" and len(enemies) <= 1
            and all(e["model_id"] == "SHRINKER_BEETLE" for e in enemies)
            and len(creatures) == 1 + len(enemies)
            and all(type(c["hp"]) is int and c["hp"] >= 0 and c["alive"] is (c["hp"] > 0)
                    for c in creatures), "Unexpected combatants")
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


def battle(call, reference=None, *, seed=SEEDS[0], network=None, loss_check=False, draw_seed=42):
    require(seed in SEEDS, "Unsupported simulator seed")
    require(type(draw_seed) is int and 0 <= draw_seed < 2**32, "Invalid action sampling seed")
    require(type(loss_check) is bool and not (loss_check and network is not None),
            "Loss check cannot use a network")
    episode = None
    if network is not None:
        require(type(network) is int and 0 <= network < 10, "Unexpected diagnostic network")
        # Common sampling draws for all initializations, independent of the game RNG.
        episode = FirstBattle.combat_only(
            NeuralPolicy(INPUTS, ACTIONS, seed=network), act=1, rng=np.random.default_rng(draw_seed)
        )
    hello = call("hello")
    build = hello["game_build"]
    require(hello["server"] == "sts2-native-sim-godot" and hello["protocol_version"] == 1
            and hello["observation_schema_version"] == 2
            and all(build[k] == v for k, v in BUILD.items()), "Wrong host or build")
    # A seeded sampler exercises the transport, not a strategy or training policy.
    sampler = random.Random(draw_seed)
    result = call("reset", SCENARIO | {"seed": seed})
    trace = []
    turn = 1
    for step in range(MAX_STEPS + 1):
        verify_state(result, build, turn, seed)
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
            require(not loss_check or not result["victory"], "No defeat observed in loss check")
            if episode is not None:
                episode.finish(won=result["victory"])
            return trace
        if step == MAX_STEPS:
            break
        if loss_check:
            # Negative control only: test native defeat without ever playing a card.
            action, = [a for a in result["legal_actions"] if a["kind"] == "end_turn"]
        elif episode is None:
            action = sampler.choice(result["legal_actions"])
        else:
            projected = _project_turn(obs, BUILD, strong_debuff=True)
            slot = episode.play(projected.record, projected.legal)
            token = projected.action_ids[slot]
            action, = [a for a in result["legal_actions"] if a["action_id"] == token]
        point["action"] = action["action_id"]
        require(reference is None or reference[step].get("action") == point["action"],
                f"Action diverged at decision {step}")
        if action["kind"] == "end_turn":
            turn += 1
        result = call("step", {"action_id": point["action"]})
        require(result["transition"]["action_id"] == point["action"], "Unconfirmed action")
    raise ValueError("Step limit reached without result")


def execute(engine, dll, reference=None, **options):
    return run_worker(engine, dll, SOURCE / "Sts2.NativeSim.GodotHost",
                      lambda call: battle(call, reference, **options))


def run_worker(engine, dll, project, diagnostic, *, scratch=RUNS, batch=False, act=False, pooled=False):
    with TemporaryDirectory(dir=scratch) as temp:
        cmd = [engine, "--headless", "--log-file", Path(temp) / "godot.log",
               "--path", project, "--", "--server", dll]
        env = worker_env(temp)
        if batch:
            env["DOTNET_TieredPGO"] = "0"
        if act:
            # Prompt provenance contains native stacks. Don't change inlining mid-batch.
            env["DOTNET_TC_CallCountThreshold"] = "30000"
        timing = act and pooled and os.environ.get("SPIRE_PPO_TIMING") == "1"
        if timing:
            env["SPIRE_RPC_TIMING"] = "1"
        with subprocess.Popen(cmd, cwd=temp, env=env, stdin=subprocess.PIPE,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True, encoding="utf-8", errors="replace") as worker:
            serial = 0
            # One sequential RPC stream. Reuse the scanner while retaining duplicate-key rejection.
            decode = json.JSONDecoder(object_pairs_hook=unique_fields).decode
            encode = json.JSONEncoder().encode

            def call(method, params=None):
                nonlocal serial, deadline
                if act and not pooled and method == "hello" and serial:
                    # Keep the timeout per trial even when reusing a host.
                    deadline.cancel()
                    deadline = Timer(30, worker.kill)
                    deadline.start()
                serial += 1
                request = dict(id=str(serial), method=method, params=params or {})
                worker.stdin.write(encode(request) + "\n")
                worker.stdin.flush()
                for line in worker.stdout:
                    if not line.lstrip().startswith("{"):
                        continue
                    if timing:
                        started = time.perf_counter()
                        envelope = decode(line)
                        elapsed = time.perf_counter() - started
                        require(type(envelope) is dict and envelope.keys() == {"rpc", "timing"},
                                "Unexpected native timing envelope")
                        reply, ticks = envelope["rpc"], envelope["timing"]
                        # TimeSpan ticks are 100 ns. Keep host diagnostics out of game observations.
                        if (type(ticks) is list and len(ticks) == 2
                                and all(type(t) is int and 0 <= t <= 300_000_000 for t in ticks)):
                            ppo_profile.record("native", ticks[0] / 10_000_000)
                            ppo_profile.record("serialize", ticks[1] / 10_000_000)
                            ppo_profile.record("decode", elapsed)
                    else:
                        reply = decode(line)
                    require(reply["id"] == request["id"], "Unexpected reply ID")
                    if reply["ok"] is not True:
                        error = reply["error"]
                        stack = (error.get("details") or {}).get("stack", "")
                        raise RuntimeError(f"{method}: {error['message']}\n{stack[:1800]}")
                    return reply["result"]
                raise RuntimeError("Worker timed out or closed before reply")

            @contextmanager
            def waiting_for_parent():
                # A pooled host has no pending native call between complete trials.
                # Assessments may be separated by minutes. Always bound the next
                # trial and the close handshake, including after an idle interval.
                nonlocal deadline
                deadline.cancel()
                try:
                    yield
                finally:
                    deadline = Timer(30, worker.kill)
                    deadline.start()

            deadline = Timer(30, worker.kill)
            deadline.start()
            try:
                trace = diagnostic(call, waiting_for_parent) if pooled else diagnostic(call)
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
    return dict(seed=last["run"]["seed"], actions=len(trace) - 1, turn=last["combat"]["turn"],
                victory=last["victory"], hp=player["hp"], trace_sha256=hashlib.sha256(encoded).hexdigest())


def check(root, *, seed=SEEDS[0], network=None, loss_check=False, draw_seed=42):
    engine, dll = verified_runtime(root)
    verify(SOURCE / "Sts2.NativeSim.Core/PersistentNativeCombatEnvironment.cs",
           "11E9912762321B4DAB969419549C1854044085D6E0EB5D3100D417EB0468FE72")
    verify(SOURCE / "Sts2.NativeSim.GodotHost/Main.cs",
           "C0019AA5AB7F8FF89F5B4A330B2ADF50E9418E3639726A4D025D5A08A1D5C7E6")
    start = time.perf_counter()
    options = dict(seed=seed, network=network, loss_check=loss_check, draw_seed=draw_seed)
    first = execute(engine, dll, **options)
    second = execute(engine, dll, first, **options)
    return summary(second) | options | dict(pair_seconds=round(time.perf_counter() - start, 3))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("game_root", type=Path)
    parser.add_argument("--seed", choices=SEEDS, default=SEEDS[0])
    parser.add_argument("--draw-seed", type=int, default=42, help="Action sampling seed, not game RNG")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--network", type=int, choices=range(10),
                      help="Untrained initialization index. Default: uniform random legal actions.")
    mode.add_argument("--loss-check", action="store_true", help="Test defeat by ending turns only.")
    parser.add_argument("--isolated-simulator", action="store_true", required=True,
                        help="Confirm a trusted build and OS isolation from real saves")
    try:
        args = parser.parse_args()
        print(json.dumps(check(args.game_root, seed=args.seed, network=args.network,
                               loss_check=args.loss_check, draw_seed=args.draw_seed)))
    except (OSError, subprocess.SubprocessError, KeyError, TypeError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"Battle check failed: {exc}\n")
