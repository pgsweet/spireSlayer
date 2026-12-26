"""Check a frozen PPO actor on paired synthetic combat, rest and reward decisions."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

from live import reward_probe
from live.advisor import PPOActor
from src.ppo_checkpoint import Checkpoints
from src.training import act_policy


def _combat(intent, reverse):
    frame = reward_probe._combat(energy=1)
    # Empty belt in all examples. Keep Strike, Defend and End Turn equally legal.
    actions = frame["legal_actions"]
    actions[:] = [a for a in actions if a["kind"] in ("play_card", "end_turn")]
    combat = frame["observation"]["combat"]
    if intent != "Attack":
        combat["creatures"][1]["next_move"]["intents"] = [dict(intent_type=intent, damage=None, repeats=None)]
    if reverse:
        # Keep each synthetic card's ID and targets attached to that card.
        combat["piles"][0]["cards"].reverse()
        combat["playable_targets"].reverse()
    return frame


def _finish(hp, *, second=False, block=0):
    frame = _combat("Attack", False)
    combat = frame["observation"]["combat"]
    combat["creatures"][1].update(hp=hp, block=block)
    if second:
        combat["energy"] = 2
        hand = combat["piles"][0]["cards"]
        hand.append(dict(hand[0], net_id=2, instance_id="hand-2"))
        combat["playable_targets"].append([1])
        frame["legal_actions"].append(dict(action_id="play:2:1", kind="play_card",
                                           parameters=dict(card_id=2, instance_id="hand-2", target_id=1)))
    return frame


def _examples():
    yield "strike_exact", _finish(6)
    yield "strike_short", _finish(7)
    yield "strike_blocked", _finish(6, block=1)
    yield "two_strikes_exact", _finish(12, second=True)
    yield "two_strikes_short", _finish(13, second=True)
    yield "two_strikes_blocked", _finish(12, second=True, block=1)
    for reverse in (False, True):
        for intent, name in (("Attack", "attack12"), ("Buff", "buff"), ("Defend", "defend")):
            yield name + ("_reversed" if reverse else ""), _combat(intent, reverse)
    for hp in (25, 79, 80):
        # The native option IDs are HEAL and SMITH. Both are enabled in this fixture.
        commands = ["HEAL", "SMITH"]
        options = [dict(option_id=key, enabled=True) for key in commands]
        frame = reward_probe._menu("rest_choice", commands, rest_site=dict(selected=False, options=options))
        frame["observation"]["visible"]["current_hp"] = hp
        yield f"rest_hp_{hp}", frame
    yield "gold_only", reward_probe._rewards()
    yield "gold_and_cards", reward_probe._rewards(reward_probe.CARDS)


def scenarios():
    for name, frame in _examples():
        frame["observation"]["visible"].update(boss="VANTOM_BOSS", potions=[None] * 3)
        yield name, frame


def probe(actor):
    frames = dict(scenarios())
    return dict(run_id=actor.run_id, update=actor.update, policy=act_policy.version(actor.model),
                actor_sha256=sha256(act_policy.pack(actor.model)).hexdigest(),
                base_inventory=frames["attack12"]["observation"]["visible"],
                scenarios={name: reward_probe._checked(actor, name, frame) for name, frame in frames.items()},
                limitations=["Synthetic decisions. No gameplay or sampled moves.",
                             "Strike probes compare opening actions. Two Strikes still require a second choice.",
                             "Rest scenarios vary current HP. Both actions are offered at each HP.",
                             "Picking a card first leaves the eventual gold decision unknown."])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=Path("runs/simulator-dashboard"))
    parser.add_argument("--run-id", type=int)
    parser.add_argument("--update", type=int)
    args = parser.parse_args(argv)
    actor = PPOActor(*Checkpoints(args.directory).load_actor(args.run_id, args.update))
    print(json.dumps(probe(actor), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
