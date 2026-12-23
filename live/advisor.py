"""Read-only Ironclad combat suggestions. Never executes a game action."""

from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
import sqlite3

from src import act_training, frozen_champion
from src.training import act_policy
from src.training.policy import NeuralPolicy


@dataclass(frozen=True)
class Champion:
    run_id: int
    generation: int
    network: int
    model: NeuralPolicy


def load_champion(path, generation=None):
    """Pin a saved parent. Species runs default to their best retained champion."""
    path = Path(path)
    if path.name != "act-training.sqlite3" or path.is_symlink():
        raise ValueError("Expected the campaign checkpoint file")
    if not path.is_file():
        raise FileNotFoundError(path)
    # Read the pointer without holding a lock during the frozen loader's
    # independent verification of the saved results.
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        db.execute("PRAGMA trusted_schema=OFF")
        active = db.execute("SELECT run,gen,spec FROM active WHERE id=1").fetchone()
    if not active:
        raise ValueError("No active campaign")
    run_id, last, spec = active
    if generation is None:
        # Species retention can evict the latest generation. Let the shared
        # loader rank the full run, preserving the latest default elsewhere.
        if not act_training.is_campaign_spec(spec) or act_training.campaign_config(spec).species_size is None:
            generation = last
    model, info = frozen_champion.load_champion(path.parent, generation)
    if info["run_id"] != run_id:
        raise ValueError("Campaign changed while reading champion")
    for weights in model._parameters():
        weights.flags.writeable = False
    return Champion(run_id, info["generation"], info["network"], model)


def _name(value):
    return value.replace("_", " ").title()


def _label(action, cards, creatures):
    kind, params = action["kind"], action["parameters"]
    if kind == "end_turn":
        return "End turn"
    if kind == "play_card":
        position, card = cards[params["instance_id"]]
        level = card["upgrades"]
        suffix = "" if level == 0 else "+" if level == 1 else f"+{level}"
        name = _name(card["model_id"].removesuffix("_IRONCLAD"))
        label = f"{name}{suffix} · {position}"
    elif kind in ("discard_potion", "use_potion"):
        verb = "Discard" if kind == "discard_potion" else "Use"
        label = f"{verb} {_name(params['model_id'])} · {params['slot'] + 1}"
        if kind == "discard_potion":
            return label
    else:
        raise ValueError("Unsupported combat action")
    target = params["target_id"]
    if target is not None:
        creature = creatures[target]
        multiple = sum(c["side"] == "Enemy" and c["alive"] for c in creatures.values()) > 1
        identity = f" #{target}" if multiple and creature["side"] == "Enemy" else ""
        label += f" → {_name(creature['model_id'])}{identity} · {creature['hp']} HP"
    return label


def advise(champion, frame):
    """Return the policy distribution for one complete native combat frame."""
    try:
        obs = frame["observation"]
        if obs["decision"]["kind"] != "combat_action":
            raise ValueError("Expected a combat decision")
        decision = act_policy.encode_act(frame, act_index=obs["run"]["act_index"],
                                         campaign=True, model=champion.model)
        visible = obs["visible"]
        combat = obs["combat"]
        creatures = {c["combat_id"]: c for c in combat["creatures"]}
        player, = [c for c in creatures.values() if c["side"] == "Player"]
        if (player["hp"], player["max_hp"], obs["run"]["gold"]) != (
                visible["current_hp"], visible["max_hp"], visible["gold"]):
            raise ValueError("Conflicting combat and inventory values")
        hand, = [p["cards"] for p in combat["piles"] if p["name"] == "Hand"]
        cards = {c["instance_id"]: (i, c) for i, c in enumerate(hand, 1)}
        actions = {a["action_id"]: a for a in frame["legal_actions"]}
        probabilities = champion.model.probabilities(decision.vector, decision.mask)
        rows = [
            dict(action_id=key, label=_label(actions[key], cards, creatures),
                 probability=float(probabilities[i]))
            for i, key in enumerate(decision.slots) if key is not None
        ]
        return sorted(rows, key=lambda row: row["probability"], reverse=True)
    except (KeyError, TypeError, AttributeError, IndexError, OverflowError) as error:
        raise ValueError("Incomplete combat observation") from error
