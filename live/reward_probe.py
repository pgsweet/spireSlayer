"""Inspect frozen advisor probabilities on synthetic menus without sampling actions."""

import argparse
from hashlib import sha256
from itertools import permutations
import json
import math
from pathlib import Path
from statistics import fmean

from live.advisor import advise, load_champion

CARDS = ("POMMEL_STRIKE", "SHRUG_IT_OFF", "ANGER")


def inventory():
    deck = ["STRIKE_IRONCLAD"] * 5 + ["DEFEND_IRONCLAD"] * 4 + ["BASH"]
    return dict(current_hp=58, max_hp=80, gold=115, floor=6, boss="VANTOM",
                deck=[dict(model_id=name, upgrades=0) for name in deck],
                relics=["BURNING_BLOOD"], potions=["FIRE_POTION", None, None])


def _frame(kind, **fields):
    visible = inventory()
    obs = dict(schema_version=2, terminal=False, victory=False, visible=visible,
               run=dict(act_index=0, ascension=0, gold=visible["gold"]), decision=dict(kind=kind), **fields)
    return dict(terminated=False, victory=False, observation=obs)


def _menu(kind, commands, **fields):
    return dict(_frame(kind, **fields), build_menu=True, command_ids=commands)


def _rewards(cards=(), *, gold_done=False, cards_done=False):
    rewards = [dict(reward_index=0, kind="gold", resolved=gold_done, options=[])]
    commands = [] if gold_done else ["reward:101", "reward:101:skip"]
    if cards:
        rewards.append(dict(reward_index=1, kind="card", resolved=cards_done,
                            options=[dict(model_id=name) for name in cards]))
        if not cards_done:
            commands.extend(f"reward:102:{i}" for i in range(len(cards)))
            commands.append("reward:102:skip")
    return _menu("room_reward_choice", [*commands, "proceed"], room_rewards=dict(rewards=rewards))


def _combat(energy):
    player = dict(combat_id=0, side="Player", model_id="IRONCLAD", alive=True,
                  hp=58, max_hp=80, block=0, powers=[])
    foe = dict(player, combat_id=1, side="Enemy", model_id="NIBBIT", hp=25, max_hp=43,
               next_move=dict(intents=[dict(intent_type="Attack", damage=12, repeats=1)]))
    card = dict(net_id=0, instance_id="hand-0", model_id="STRIKE_IRONCLAD", target_type="AnyEnemy",
                energy_cost=1, costs_x=False, upgrades=0)
    hand = [card, dict(card, net_id=1, instance_id="hand-1", model_id="DEFEND_IRONCLAD", target_type="Self")]
    combat = dict(phase="Play", turn=2, energy=energy, max_energy=3, creatures=[player, foe],
                  playable_targets=[[1], []], piles=[dict(name="Hand", cards=hand)])
    frame = _frame("combat_action", combat=combat)
    actions = [
        dict(action_id="play:0:1", kind="play_card", parameters=dict(card_id=0, instance_id="hand-0", target_id=1)),
        dict(action_id="play:1:none", kind="play_card", parameters=dict(card_id=1, instance_id="hand-1", target_id=None)),
        dict(action_id="use_potion:0:1", kind="use_potion", parameters=dict(slot=0, model_id="FIRE_POTION", target_id=1)),
        dict(action_id="discard_potion:0", kind="discard_potion", parameters=dict(slot=0, model_id="FIRE_POTION")),
        dict(action_id="end_turn", kind="end_turn", parameters={})]
    frame["legal_actions"] = frame["observation"]["decision"]["legal_actions"] = actions
    return frame


def scenarios():
    yield "gold_only", _rewards()
    yield "gold_and_cards", _rewards(CARDS)
    yield "gold_and_cards_reversed", _rewards(CARDS[::-1])
    yield "gold_resolved", _rewards(CARDS, gold_done=True)
    yield "cards_resolved", _rewards(CARDS, cards_done=True)
    yield "potion_reward", _menu("room_reward_choice", ["reward:103", "reward:103:skip", "proceed"],
        room_rewards=dict(rewards=[dict(reward_index=0, kind="potion", resolved=False,
                                        options=[dict(model_id="BLOCK_POTION")])]))
    yield "treasure", _menu("treasure_relic_choice", ["take:0", "skip"],
        treasure=dict(opened=True, resolved=False, relic_options=[dict(option_index=0, model_id="ANCHOR")]))
    rares = ["DEMON_FORM", "IMPERVIOUS", "BLUDGEON"]
    choice = dict(choice_id="tablet", kind="choose_cards", min_select=0, max_select=1,
                  options=[dict(option_id=f"card-{i}", model_id=card) for i, card in enumerate(rares)])
    tablet = _menu("card_choice", ["cards:done", "cards:0", "cards:1", "cards:2"], outstanding_choice=choice)
    tablet["observation"]["visible"]["relics"].append("HEFTY_TABLET")
    yield "hefty_tablet_optional_rare_before_injury", tablet
    for energy in (1, 3):
        yield f"combat_energy_{energy}", _combat(energy)


def _checked(champion, name, frame):
    rows = advise(champion, frame)
    expected = frame.get("command_ids") or [a["action_id"] for a in frame["legal_actions"]]
    if sorted(r["action_id"] for r in rows) != sorted(expected):
        raise ValueError(f"Incomplete bindings for {name}")
    probabilities = [r["probability"] for r in rows]
    if not all(0 <= p <= 1 for p in probabilities) or not math.isclose(sum(probabilities), 1, abs_tol=1e-6):
        raise ValueError(f"Invalid probabilities for {name}")
    return rows


def _card_order(champion, gold_done):
    # Keep the probability mass on skip, leave and gold in the denominator.
    orders = []
    by_card = {card: [] for card in CARDS}
    for cards in permutations(CARDS):
        rows = _checked(champion, "card_order", _rewards(cards, gold_done=gold_done))
        probs = {r["action_id"]: r["probability"] for r in rows}
        picks = [probs[f"reward:102:{i}"] for i in range(len(cards))]
        orders.append(dict(cards=cards, probabilities=picks))
        for card, probability in zip(cards, picks, strict=True):
            by_card[card].append(probability)
    return dict(orders=orders, mean_by_card={c: fmean(values) for c, values in by_card.items()},
                mean_by_position=[fmean(values) for values in zip(*(r["probabilities"] for r in orders), strict=True)])


def probe(champion):
    results = {name: _checked(champion, name, frame) for name, frame in scenarios()}
    digest = sha256()
    for weights in champion.model._parameters():
        digest.update(weights.tobytes())
    return dict(run_id=champion.run_id, generation=champion.generation, network=champion.network,
                parameter_sha256=digest.hexdigest(), inventory=inventory(), scenarios=results,
                card_order=dict(gold_available=_card_order(champion, False),
                                gold_taken_off_menu=_card_order(champion, True)),
                limitations=["Synthetic single decisions, no sampled actions, transitions or observed play rates.",
                             "Hefty Tablet adds the relic to the base inventory before Injury. Rare cards are examples.",
                             "Playing a card or ending the turn leaves the potion unused for this decision only.",
                             "Command IDs are synthetic. Native button execution is untested."])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Path("runs/simulator-dashboard/act-training.sqlite3"))
    parser.add_argument("--generation", type=int)
    args = parser.parse_args()
    print(json.dumps(probe(load_champion(args.checkpoint, args.generation)), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
