"""Compare frozen opening probabilities on matched synthetic Strike hands."""

import argparse
from copy import deepcopy
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from statistics import fmean

import numpy as np

from live import ppo_probe, reward_probe
from live.advisor import PPOActor
from src import behavior_probe
from src.ppo_checkpoint import Checkpoints
from src.training import act_policy, attention, ppo_net
from src.training.act_one import _require


_TOTALS = (3, 5, 6, 7, 8, 10, 11, 12, 13, 14, 18, 25, 38)
_HIGH = (12, 25, 38)
_INTENTS = {"attack": (5, 8, 12), "buff": (None,), "defend": (None,)}
_ACTIONS = ("strike", "defend", "end_turn")


def _hands(frames, strikes, intent):
    frame = deepcopy(frames["strike_exact" if strikes == 1 else "two_strikes_exact"])
    if intent != "attack":
        other = frames[intent]["observation"]["combat"]["creatures"][1]
        frame["observation"]["combat"]["creatures"][1]["next_move"] = deepcopy(other["next_move"])
    swapped = deepcopy(frame)
    combat = swapped["observation"]["combat"]
    # Reversing Strike, Defend, Strike would leave Defend in the middle.
    for items in (combat["piles"][0]["cards"], combat["playable_targets"]):
        items[0], items[1] = items[1], items[0]
    return frame, swapped


def _set_state(frame, energy, total, block, hp, incoming):
    obs = frame["observation"]
    combat = obs["combat"]
    combat["energy"] = energy
    player, foe = combat["creatures"]
    player["hp"] = obs["visible"]["current_hp"] = hp
    foe.update(hp=total - block, block=block)
    foe["next_move"]["intents"][0]["damage"] = incoming


def _score(frozen, frame, energy, total, block, hp, incoming):
    _set_state(frame, energy, total, block, hp, incoming)
    rows = reward_probe._checked(frozen, "combat_grid", frame)
    probs = {r["action_id"]: r["probability"] for r in rows}
    strike = probs["play:0:1"]
    if len(frame["observation"]["combat"]["piles"][0]["cards"]) == 3:
        strike += probs["play:2:1"]
    return strike, probs["play:1:none"], probs["end_turn"]


def _core(strikes, energy, total, block):
    # The compact comparison covers both energy settings at each hand's
    # boundary, plus the dashboard's zero-block intent controls.
    return total in (6 * strikes, 6 * strikes + 1) or (
        strikes == energy == 1 and total in _HIGH and block == 0)


def _means(scores):
    return dict(zip(_ACTIONS, map(fmean, zip(*scores, strict=True)), strict=True))


def _grid(frozen, *, full):
    frames = dict(ppo_probe.scenarios())
    for strikes, intent in product((1, 2), _INTENTS):
        hands = _hands(frames, strikes, intent)
        for energy, total, block, incoming in product((1, 2), _TOTALS, (0, 1, 2), _INTENTS[intent]):
            if not full and not _core(strikes, energy, total, block):
                continue
            pairs = [tuple(_score(frozen, hand, energy, total, block, hp, incoming) for hand in hands)
                     for hp in behavior_probe._PLAYER_HP]
            normal, swapped = zip(*pairs, strict=True)
            gap = max(abs(a - b) for left, right in pairs for a, b in zip(left, right, strict=True))
            yield dict(strikes=strikes, energy=energy, intent=intent, incoming=incoming, total=total, block=block,
                       enemy_hp=total - block, pairs=len(pairs), max_order_gap=gap,
                       normal=_means(normal), swapped=_means(swapped))


def _summary(rows):
    def average(action, strikes, energy, intent, totals, *, high=False):
        return fmean(row["normal"][action] for row in rows
                     if row["strikes"] == strikes and row["energy"] == energy and row["intent"] == intent
                     and row["total"] in totals
                     and (not high or row["block"] == 0 and row["incoming"] in (None, 12)))

    result = {}
    for intent in _INTENTS:
        for strikes, name in ((1, "one"), (2, "two")):
            for delta, boundary in enumerate(("exact", "short")):
                key = f"{name}_{boundary}" + ("" if intent == "attack" else f"_{intent}")
                result[key] = average("strike", strikes, strikes, intent, (6 * strikes + delta,))
        result[f"defend_exact_{intent}"] = average("defend", 1, 1, intent, (6,))
        result[f"defend_high_{intent}"] = average("defend", 1, 1, intent, _HIGH, high=True)
    result["one_extra_energy"] = average("strike", 1, 2, "attack", (6,))
    result["two_one_energy"] = average("strike", 2, 1, "attack", (12,))
    result["max_order_gap"] = max(row["max_order_gap"] for row in rows
                                  if _core(row["strikes"], row["energy"], row["total"], row["block"]))
    return result


def summary(actor):
    """Mean probabilities and maximum paired order gap for the compact grid."""
    return _summary(list(_grid(PPOActor(0, 0, actor), full=False)))


def predictions(state, *, conditioned):
    """Read both action heads from a complete learner. Never assign a score to a move."""
    _require(type(state.actor) is act_policy.V10Policy and type(conditioned) is bool, "Expected a V10 learner")
    frame = dict(ppo_probe.scenarios())["strike_exact"]
    actions = {"strike": "play:0:1", "defend": "play:1:none"}
    result = {}
    for total, name in ((6, "exact"), (7, "short")):
        samples = []
        for block, hp, incoming in product((0, 1, 2), behavior_probe._PLAYER_HP, _INTENTS["attack"]):
            _set_state(frame, 1, total, block, hp, incoming)
            samples.extend(ppo_net.encode(state, frame, key) for key in actions.values())
        batch = attention.Batch(state, samples, v9=conditioned)
        heads = np.exp(-np.logaddexp(0., -batch.outcomes[:, [0, 7, 8, 12]]))
        values = np.column_stack((batch.probs[batch.actions], heads))
        keys = ("chosen", "fight_win", "turn_win" if conditioned else "turn_defeat", "hp_loss", "immediate_defeat")
        result[name] = {key: dict(zip(keys, map(float, values[i::2].mean(axis=0)), strict=True))
                        for i, key in enumerate(actions)}
    return result


def probe(frozen):
    rows = list(_grid(frozen, full=True))
    return dict(run_id=frozen.run_id, update=frozen.update, policy=act_policy.version(frozen.model),
                actor_sha256=sha256(act_policy.pack(frozen.model)).hexdigest(),
                decisions=2 * sum(row["pairs"] for row in rows), summary=_summary(rows), grid=rows,
                player_hp=list(behavior_probe._PLAYER_HP), incoming=list(_INTENTS["attack"]),
                notes=["Synthetic opening probabilities only. No sampled moves or observed kills.",
                       "Total is enemy HP plus block. Exact uses six per Strike and short adds one HP.",
                       "Strike sums both copies when present. A second play requires another decision.",
                       "Rows average player HP. Swapped puts Defend first.",
                       "Summary uses normal order and one energy per Strike unless specified.",
                       "High controls use zero block at 12, 25 and 38 HP, and 12 damage for attacks.",
                       "Unqualified strikes face attacks for 5, 8 and 12 damage.",
                       "Maximum order gap in the summary covers the two boundaries and high controls."])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=Path("runs/simulator-dashboard"))
    parser.add_argument("--run-id", type=int)
    parser.add_argument("--update", type=int)
    parser.add_argument("--predictions", action="store_true", help="Read the latest complete V10 learner only")
    args = parser.parse_args(argv)
    if args.predictions:
        run, state, history, _ = Checkpoints(args.directory).load()
        _require(history and args.run_id in (None, run) and args.update in (None, len(history)),
                 "Predictions require the current learner in this directory")
        row = history[-1]
        result = predictions(state, conditioned=bool(row.get("coverage") or row.get("forecast") or row.get("tactical")))
        print(json.dumps(dict(run=run, update=len(history), predictions=result), indent=2, allow_nan=False))
        return
    frozen = PPOActor(*Checkpoints(args.directory).load_actor(args.run_id, args.update))
    print(json.dumps(probe(frozen), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
