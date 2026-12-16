"""Fixed diagnostic branches via an injected RPC transport. No worker launcher or training."""

import random

import numpy as np

from src.training.act_one import _combat, _require, _same_json
from src.training.linked_policy import ACTIONS, INPUTS, encode_linked
from src.training.policy import NeuralPolicy
from src.training.rewards import ActOneTrial
from src.training.room_choices import _coord, room_action_ids
from src.training.two_fights import (
    _credit, _enemy_roster, _inventory, _link, _reward_change, check_two_fights, verify_replay,
)
from tests.check_divine_catalog import BUILD


SEEDS = ("SPIRETEST1", "SPIRETEST2")
LINKED_HIDDEN = 32


def validate_policy(policy):
    _require(type(policy) is NeuralPolicy
             and policy._topology() == (INPUTS, LINKED_HIDDEN, ACTIONS)
             and all(type(p) is np.ndarray and p.dtype == np.float64 for p in policy._parameters()),
             "Expected a finite float64 linked policy with 32 hidden units")


def _route(obs, legal):
    path = obs["map"]
    _require(not obs["terminal"] and obs["decision"]["kind"] == "map_choice"
             and path["visited"] == [] and path.get("current") is None, "Not a fresh map")
    points = {_coord(p["coord"]): p for p in path["points"]}
    _require(len(points) == len(path["points"]), "Duplicate map points")
    for action in legal.values():
        params = action["parameters"]
        start = _coord(params)
        if (action["kind"] != "choose_map" or params["point_type"] != "Monster"
                or points[start]["point_type"] != "Monster"):
            continue
        for child in points[start]["children"]:
            end = _coord(child)
            if points[end]["point_type"] == "Monster" and end[1] == start[1] + 1:
                return action["action_id"], f"choose_map:{end[0]}:{end[1]}"
    raise ValueError("No two consecutive normal rooms")


def _draws(draw_seed, phased):
    if phased:
        # Spawn keys separate action draws from weight initialization even for equal seeds.
        return tuple(np.random.default_rng(s) for s in np.random.SeedSequence(draw_seed).spawn(3))
    # Preserve the original single-run diagnostic and its published replay seeds.
    return (np.random.default_rng(draw_seed),) * 3


def collect(call, *, card=None, network=None, seed=SEEDS[0], draw_seed=42, reference=None,
            phased=False, policy=None):
    """Use supplied weights, a frozen seed, or uniform combat and fixed take/skip."""
    _require(seed in SEEDS
             and type(phased) is bool and (not phased or network is not None or policy is not None)
             and type(draw_seed) is int and 0 <= draw_seed < 2**32
             and (card is None or type(card) is int and card >= 0)
             and (policy is None or network is None and card is None)
             and (network is None or card is None and type(network) is int and network >= 0),
             "Invalid diagnostic")
    if policy is not None:
        validate_policy(policy)
    if reference is not None:
        check_two_fights(reference)
    frames = []
    legal = None
    sampler = random.Random(draw_seed)
    if network is not None:
        policy = NeuralPolicy(INPUTS, ACTIONS, seed=network)
    first_draws, offer_draws, second_draws = _draws(draw_seed, phased)
    evidence = ActOneTrial()

    def receive(action_id=None):
        nonlocal legal
        index = len(frames)
        _require(index <= 170, "Step limit")
        if reference is not None:
            _require(index < len(reference) and (not index or
                     reference[index]["transition"]["action_id"] == action_id), "Different replay action")
        if index:
            _require(action_id in legal, "Action not offered")
            frame = call("run_step", {"action_id": action_id})
            _require(frame["transition"]["action_id"] == action_id, "Wrong action acknowledged")
        else:
            frame = call("run_reset", dict(game_build=BUILD, seed=seed, character="IRONCLAD",
                         ascension=0, encounter="first", current_hp=80, max_hp=80, deck=[],
                         use_character_starting_loadout=True))
        frames.append(frame)
        _, legal = _link(frames, index, legal)
        obs = frame["observation"]
        _require(obs["run"]["seed"] == seed and all(obs["game_build"][k] == v for k, v in BUILD.items()),
                 "Unexpected seed or build")
        if reference is not None:
            for key in ("state_hash", "observation", "scoring_features", "enemy_outcomes"):
                _require(_same_json(frame.get(key), reference[index].get(key)), f"Changed {key}")
        return frame

    try:
        frame = receive()
        route = _route(frame["observation"], legal)
        inventory, _ = _inventory(frame, None)
        for fight, node in enumerate(route):
            draws = second_draws if fight else first_draws
            coord = _coord(legal[node]["parameters"])
            frame = receive(node)
            roster = _enemy_roster(frame["observation"])
            _require(roster and all(c["alive"] is True for c in frame["observation"]["combat"]["creatures"]),
                     "Unexpected opening roster")
            initial = _inventory(frame, coord)
            _require(initial[0] == inventory, "Inventory changed on entry")
            if fight:
                _require(initial == (inventory, slots), "Inventory lost on map entry")
            for step in range(81):
                if step:
                    _require(_enemy_roster(frame["observation"]).items() <= roster.items(),
                             "Unexpected roster change")
                outcome = _combat(frame["observation"], legal)
                inventory, slots = _inventory(frame, coord) if step else initial
                _require(inventory == dict(initial[0], hp=inventory["hp"]) and slots == initial[1],
                         "Unsupported combat inventory change")
                if outcome is not None:
                    _credit(evidence, fight, roster, frame)
                    break
                _require(step < 80 and "enemy_outcomes" not in frame
                         and all(a["kind"] in ("play_card", "end_turn") for a in legal.values()),
                         "Unsupported combat or step limit")
                choice = (sampler.choice(list(legal)) if policy is None else
                          encode_linked(frame).sample(policy, draws))
                frame = receive(choice)
            if fight or not outcome:
                break
            frame = receive("generate_room_rewards")
            _require(_inventory(frame, coord) == (inventory, slots), "Unexpected opening rewards")
            room_action_ids(frame)
            for reward, option in (("gold", 0), ("card", -1 if card is None else card)):
                if reward == "card" and policy is not None:
                    matches = [encode_linked(frame).sample(policy, offer_draws)]
                else:
                    matches = [a["action_id"] for a in frame["legal_actions"]
                               if a["kind"] == "choose_room_reward"
                               and a["parameters"]["option_index"] == option
                               and a["parameters"]["reward_kind"] == ("CardReward" if option == -1 else reward)]
                if not matches and reward == "gold":
                    continue
                _require(len(matches) == 1, "Missing or ambiguous reward branch")
                before = frame["observation"]
                params = legal[matches[0]]["parameters"]
                frame = receive(matches[0])
                room_action_ids(frame)
                new, new_slots = _inventory(frame, coord)
                _require(slots == new_slots, "Unexpected potion change")
                _reward_change(before, frame["observation"], params, inventory, new)
                inventory = new
            frame = receive("leave_room_rewards")
            room_action_ids(frame)
            _require(_inventory(frame, coord)[0] == inventory, "Inventory lost on room exit")
        # Recheck the complete returned trace independently of the streaming pass.
        if reference is None:
            check_two_fights(frames)
        else:
            verify_replay(reference, frames)
        return frames
    except (KeyError, TypeError, AttributeError, IndexError) as exc:
        raise ValueError("Malformed linked diagnostic response") from exc
