"""Opt-in isolated linked simulator diagnostic. Never use results for training."""

import argparse
from collections import Counter
from dataclasses import asdict
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from src.training.two_fights import check_two_fights, verify_replay
from tests.check_divine_battle import require, run_worker
from tests.check_divine_catalog import BUILD, RUNS, verified_runtime
from tests.check_linked_build import build, verify_sources
from tests.linked_diagnostic import collect


def verify_decision(frame):
    """Additional checks for the exact native starter scenario, not a policy mask."""
    obs = frame["observation"]
    if frame["transition"]["kind"] == "run_reset":
        state = frame["scoring_features"]
        deck = Counter((c["model_id"], c["upgrades"]) for c in state["deck"])
        require(deck == {("STRIKE_IRONCLAD", 0): 5, ("DEFEND_IRONCLAD", 0): 4, ("BASH", 0): 1}
                and state["relics"] == ["BURNING_BLOOD"] and state["potion_count"] == 0
                and state["current_hp"] == state["max_hp"] == 80 and state["gold"] == 99,
                "Unexpected Ironclad starter loadout")
    if obs["decision"]["kind"] != "combat_action" or "enemy_outcomes" in frame:
        return
    combat = obs["combat"]
    actions = frame["legal_actions"]
    require(combat["phase"] == "Play" and sum(a["kind"] == "end_turn" for a in actions) == 1,
            "Expected a player decision with End Turn")
    hand, = [p["cards"] for p in combat["piles"] if p["name"] == "Hand"]
    cards = {c["net_id"]: c for c in hand}
    require(len(cards) == len(hand) == len({c["instance_id"] for c in hand}), "Ambiguous hand")
    enemies = {c["combat_id"] for c in combat["creatures"] if c["side"] == "Enemy" and c["alive"]}
    seen = set()
    for action in actions:
        if action["kind"] == "end_turn":
            continue
        params = action["parameters"]
        key, target = params["card_id"], params["target_id"]
        require(type(key) is int and key in cards and cards[key]["instance_id"] == params["instance_id"]
                and (key, target) not in seen, "Invalid hand action")
        seen.add((key, target))
        kind = cards[key]["target_type"]
        require((kind == "AnyEnemy" and type(target) is int and target in enemies)
                or (kind in ("Self", "AllEnemies", "None") and target is None), "Invalid target")


def diagnostic(call, **options):
    hello = call("hello")
    require(hello["server"] == "sts2-native-sim-godot" and hello["protocol_version"] == 1
            and hello["observation_schema_version"] == 2 and hello["certifying"] is False
            and hello["methods"] == ["hello", "run_reset", "run_step", "close"]
            and all(hello["game_build"][k] == v for k, v in BUILD.items()), "Wrong linked worker")
    def checked_call(method, params):
        frame = call(method, params)
        verify_decision(frame)
        return frame

    return collect(checked_call, **options)


def check(root, *, seed, card, repeat, draw_seed):
    engine, dll = verified_runtime(root)
    with TemporaryDirectory(dir=RUNS, prefix="linked-") as temp:
        directory = Path(temp)
        build(directory)

        def execute(reference=None):
            verify_sources(directory)
            return run_worker(engine, dll, directory / "src/Sts2.NativeSim.GodotHost",
                              lambda call: diagnostic(call, seed=seed, card=card, draw_seed=draw_seed,
                                                      reference=reference))

        frames = execute()
        result = verify_replay(frames, execute(frames)) if repeat else check_two_fights(frames)
        return dict(seed=seed, draw_seed=draw_seed, replay=repeat, steps=len(frames) - 1, **asdict(result),
                    fights=[dict(hp=f["scoring_features"]["current_hp"],
                                 deck=len(f["scoring_features"]["deck"]),
                                 gold=f["scoring_features"]["gold"], outcomes=f["enemy_outcomes"])
                            for f in frames if "enemy_outcomes" in f])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--isolated-simulator", required=True, type=Path, metavar="GAME_ROOT")
    parser.add_argument("--seed", choices=("SPIRETEST1", "SPIRETEST2"), default="SPIRETEST1")
    parser.add_argument("--card", type=int, choices=range(3), help="zero-based card; default: skip")
    parser.add_argument("--draw-seed", type=int, default=42, help="combat sampling seed")
    parser.add_argument("--repeat", action="store_true", help="one independent exact replay")
    args = parser.parse_args()
    print(json.dumps(check(args.isolated_simulator, seed=args.seed, card=args.card, repeat=args.repeat,
                           draw_seed=args.draw_seed)))
