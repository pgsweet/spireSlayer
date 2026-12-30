"""Frozen Ironclad campaign decisions. Never executes a game action."""

from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
import sqlite3

from src import act_training, frozen_champion
from src.training import act_menus, act_one, act_policy, act_prompts, room_choices
from src.training.policy import NeuralPolicy


@dataclass(frozen=True)
class Champion:
    run_id: int
    generation: int
    network: int
    model: NeuralPolicy


@dataclass(frozen=True)
class PPOActor:
    run_id: int
    update: int
    model: act_policy.MenuPolicy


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


def _combat_label(action, cards, creatures):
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


def _menu_label(action, obs):
    kind, params = action["kind"], action["parameters"]
    if kind == "choose_map":
        room = {"RestSite": "Rest site"}.get(params["point_type"], params["point_type"])
        return f"{room} · row {params['row']}, column {params['col'] + 1}"
    if kind == "choose_event":
        if "sphere" in obs["event"]:
            tool = obs["event"]["sphere"]["tool"]
            if tool == "Select":
                return params["text_key"].rsplit(".", 1)[-1] + " divination"
            row, column = divmod(params["option_index"], act_menus.SPHERE_EDGE)
            return f"{tool} · row {row + 1}, column {column + 1}"
        title = "Proceed" if params["is_proceed"] else _name(params["text_key"].split(".")[-1])
        return f"{title} · option {params['option_index'] + 1}"
    if kind == "choose_rest":
        return _name(params["option_id"])
    if kind == "buy_shop":
        return f"Buy {_name(params['model_id'] or params['entry_kind'])} · {params['cost']} gold"
    if kind == "choose_treasure":
        return f"Take {_name(params['model_id'])} · option {params['option_index'] + 1}"
    if kind in ("choose_room_reward", "choose_custom_reward"):
        if params["option_index"] == -1:
            return "Skip " + params["reward_kind"].removesuffix("Reward").lower()
        return "Take " + _name(params["model_id"] or params["reward_kind"])
    if kind in ("choose_cards", "choose_option"):
        prompt = obs["outstanding_choice"]
        if not params["option_ids"]:
            return "Done" if prompt.get("selected_ids") else "Skip selection"
        picked = []
        for i, option in enumerate(prompt["options"], 1):
            if option["option_id"] in params["option_ids"]:
                names = [_name(c["model_id"]) for c in option.get("cards", [option])]
                picked.append(f"{' + '.join(names)} · {i}")
        return "Select " + ", ".join(picked)
    if kind in ("leave_event", "leave_shop", "leave_rest", "leave_treasure", "leave_room_rewards",
                "open_treasure", "skip_treasure", "skip_custom_rewards"):
        return kind.replace("_", " ").capitalize()
    raise ValueError("Unsupported campaign action")


def _offers(obs, field):
    """Rebuild the training wire menu from a complete projected room offer."""
    prompt = obs["decision"]["kind"]
    if field in act_menus._BUILDERS:
        yield from act_menus._BUILDERS[field](obs[field], prompt)
    elif field == "room_rewards":
        yield from room_choices._reward_actions(obs)
    elif field == "outstanding_rewards":
        for key, kind, params, _ in act_prompts._rewards(obs[field], prompt):
            yield key, kind, params
    elif field == "outstanding_choice":
        choice = obs[field]
        if prompt == "card_choice" and choice["max_select"] > 1:
            # Multi-select exposes one legal pick at a time, keeping original indexes.
            key, selected = choice["choice_id"], choice["selected_ids"]
            if len(selected) >= choice["min_select"]:
                yield f"choose_cards:{key}:done", "choose_cards", dict(choice_id=key, option_ids=[])
            for i, item in enumerate(choice["options"]):
                if item["option_id"] not in selected:
                    yield (f"choose_cards:{key}:pick:{i}", "choose_cards",
                           dict(choice_id=key, option_ids=[item["option_id"]]))
        else:
            for key, kind, params, _ in act_prompts._selections(choice, prompt, act_policy.MAX_MENU):
                yield key, kind, params
    else:
        raise ValueError("Unsupported projected menu")


def _project(frame):
    """Map one native command per canonical offer. IDs never become model inputs."""
    obs = frame["observation"]
    fields = [f for f in (*act_menus._ROOM_FIELDS, "outstanding_choice", "outstanding_rewards")
              if obs.get(f) is not None]
    if len(fields) != 1:
        raise ValueError("Expected one live decision")
    if "build_menu" not in frame and "command_ids" not in frame:
        return frame, None
    commands = frame.get("command_ids")
    if (frame.get("build_menu") is not True or "legal_actions" in frame or "legal_actions" in obs["decision"]
            or not isinstance(commands, list) or not commands
            or not all(isinstance(k, str) and k.strip() for k in commands) or len(set(commands)) != len(commands)):
        raise ValueError("Invalid live menu commands")
    actions = [dict(action_id=k, kind=kind, parameters=p) for k, kind, p in _offers(obs, fields[0])]
    if len(actions) != len(commands):
        raise ValueError("Incomplete live menu commands")
    # Sphere controls use canonical IDs. A stale fog grid can have the same
    # number of cells but bind a given slot to an entirely different square.
    if fields[0] == "event" and "sphere" in obs["event"] and commands != [a["action_id"] for a in actions]:
        raise ValueError("Conflicting Crystal Sphere controls")
    decision = dict(obs["decision"], legal_actions=actions)
    projected = dict(frame, observation=dict(obs, decision=decision), legal_actions=actions)
    return projected, {a["action_id"]: command for a, command in zip(actions, commands, strict=True)}


def decode(frame, *, model=None):
    """Rebuild the same bindings for live sampling and offline audit labels."""
    try:
        frame, commands = _project(frame)
        obs = frame["observation"]
        decision = act_policy.encode_act(frame, act_index=obs["run"]["act_index"],
                                         campaign=True, model=model)
        actions = frame["legal_actions"]
        if obs["decision"]["kind"] != "combat_action":
            labels = {a["action_id"]: _menu_label(a, obs) for a in actions}
            return decision, labels, commands
        visible = obs["visible"]
        combat = obs["combat"]
        creatures = {c["combat_id"]: c for c in combat["creatures"]}
        _, player = act_one._pilot_view(obs)
        if (player["hp"], player["max_hp"], obs["run"]["gold"]) != (
                visible["current_hp"], visible["max_hp"], visible["gold"]):
            raise ValueError("Conflicting combat and inventory values")
        hand, = [p["cards"] for p in combat["piles"] if p["name"] == "Hand"]
        cards = {c["instance_id"]: (i, c) for i, c in enumerate(hand, 1)}
        labels = {a["action_id"]: _combat_label(a, cards, creatures) for a in actions}
        return decision, labels, commands
    except (KeyError, TypeError, AttributeError, IndexError, OverflowError) as error:
        raise ValueError("Incomplete campaign observation") from error


def advise(champion, frame):
    """Display probabilities without changing the training slot order used for sampling."""
    decision, labels, commands = decode(frame, model=champion.model)
    probabilities = champion.model.probabilities(decision.vector, decision.mask)
    rows = [dict(action_id=commands[key] if commands else key, label=labels[key],
                 probability=float(probabilities[i]))
            for i, key in enumerate(decision.slots) if key is not None]
    return sorted(rows, key=lambda row: row["probability"], reverse=True)


def choose(champion, frame, rng):
    decision, labels, commands = decode(frame, model=champion.model)
    key = decision.sample(champion.model, rng)
    return dict(action_id=commands[key] if commands else key, label=labels[key])
