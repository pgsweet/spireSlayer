"""Opt-in isolated linked simulator diagnostics and shared two-room case execution."""

import argparse
from collections import Counter
from contextlib import contextmanager
from dataclasses import asdict
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from src.training.linked_policy import VERSION, combat_slots
from src.training.two_fights import check_two_fights, verify_replay
from tests.check_divine_battle import require, run_worker
from tests.check_divine_catalog import BUILD, RUNS, verified_runtime
from tests.check_linked_build import build, verify_sources
from tests.linked_diagnostic import SEEDS, collect


STARTER_CARDS = {"STRIKE_IRONCLAD": 5, "DEFEND_IRONCLAD": 4, "BASH": 1}
STARTER_RELICS = ["BURNING_BLOOD"]


def verify_decision(frame, *, neural=False):
    """Check exact native starter scenario and combat menus for both decision modes."""
    obs = frame["observation"]
    if frame["transition"]["kind"] == "run_reset":
        state = frame["scoring_features"]
        deck = Counter((c["model_id"], c["upgrades"]) for c in state["deck"])
        require(deck == {(name, 0): count for name, count in STARTER_CARDS.items()}
                and state["relics"] == STARTER_RELICS and state["potion_count"] == 0
                and state["current_hp"] == state["max_hp"] == 80 and state["gold"] == 99,
                "Unexpected Ironclad starter loadout")
    if obs["decision"]["kind"] != "combat_action" or "enemy_outcomes" in frame:
        return
    # Neural sampling validates these same slots when building its input.
    if not neural:
        combat_slots(frame)


def diagnostic(call, **options):
    hello = call("hello")
    require(hello["server"] == "sts2-native-sim-godot" and hello["protocol_version"] == 1
            and hello["observation_schema_version"] == 2 and hello["certifying"] is False
            and hello["methods"] == ["hello", "run_reset", "run_step", "close"]
            and all(hello["game_build"][k] == v for k, v in BUILD.items()), "Wrong linked worker")
    def checked_call(method, params):
        frame = call(method, params)
        neural = options.get("network") is not None or options.get("policy") is not None
        verify_decision(frame, neural=neural)
        return frame

    return collect(checked_call, **options)


@contextmanager
def linked_workers(root):
    """One pinned temporary build, fresh process and profile for every call."""
    engine, dll = verified_runtime(root)
    with TemporaryDirectory(dir=RUNS, prefix="linked-") as temp:
        directory = Path(temp)
        build(directory)

        def execute(**options):
            verify_sources(directory)
            return run_worker(engine, dll, directory / "src/Sts2.NativeSim.GodotHost",
                              lambda call: diagnostic(call, **options))

        yield execute


def run_case(execute, *, seed, draw_seed, repeat, card=None, network=None, phased=False, policy=None):
    options = dict(seed=seed, card=card, draw_seed=draw_seed, phased=phased)
    if policy is None:
        options["network"] = network
    else:
        # For an injected population, network is a reporting slot, never an RNG seed.
        options["policy"] = policy
    frames = execute(**options)
    result = (verify_replay(frames, execute(**options, reference=frames))
              if repeat else check_two_fights(frames))
    targeted_plays = sum(
        a["kind"] == "play_card" and a["parameters"]["target_id"] is not None
        for before, after in zip(frames, frames[1:])
        for a in before["legal_actions"] if a["action_id"] == after["transition"]["action_id"]
    )
    summary = dict(seed=seed, draw_seed=draw_seed, replay=repeat, steps=len(frames) - 1, **asdict(result),
                   targeted_plays=targeted_plays, phased=phased,
                   network=network, policy_version=VERSION if network is not None or policy is not None else None,
                   fights=[dict(hp=f["scoring_features"]["current_hp"],
                                deck=len(f["scoring_features"]["deck"]),
                                gold=f["scoring_features"]["gold"], outcomes=f["enemy_outcomes"])
                           for f in frames if "enemy_outcomes" in f])
    if result.card_taken is not None:
        def deck(frame):
            return Counter((c["model_id"], c["upgrades"]) for c in frame["scoring_features"]["deck"])

        (added, upgrades), = (deck(frames[-1]) - deck(frames[0])).elements()
        require(added == result.card_taken, "Unexpected final reward card")
        summary["card_upgrades"] = upgrades
    return summary, frames


def check(root, *, seed, card, repeat, draw_seed, network=None, phased=False):
    with linked_workers(root) as execute:
        summary, _ = run_case(execute, seed=seed, card=card, repeat=repeat,
                              draw_seed=draw_seed, network=network, phased=phased)
        return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--isolated-simulator", required=True, type=Path, metavar="GAME_ROOT")
    parser.add_argument("--seed", choices=SEEDS, default=SEEDS[0])
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--card", type=int, choices=range(3), help="uniform combat, fixed card; default: skip")
    mode.add_argument("--network", type=int, help="untrained policy seed for combat and card reward")
    parser.add_argument("--draw-seed", type=int, default=42, help="action sampling seed")
    parser.add_argument("--phased", action="store_true", help="match the population's three draw streams")
    parser.add_argument("--repeat", action="store_true", help="one independent exact replay")
    args = parser.parse_args()
    if args.phased and args.network is None:
        parser.error("--phased requires --network")
    print(json.dumps(check(args.isolated_simulator, seed=args.seed, card=args.card, repeat=args.repeat,
                           draw_seed=args.draw_seed, network=args.network, phased=args.phased)))
