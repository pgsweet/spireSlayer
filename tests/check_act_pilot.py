"""Opt-in Act 1 pilot. One restricted Windows worker per attempt, no training."""

import argparse
import base64
from collections import Counter
from hashlib import sha256
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from src import ppo_profile
from src.training.act_menus import check_sphere_transition
from src.training.act_one import _check_status, _combat, _pilot_view, _require, _same_json, boss_result
from src.training.act_policy import MenuPolicy, _encode_decision, encode_act, policy
from src.training.act_prompts import check_card_transition
from src.training.campaign_metrics import Metrics
from src.training.act_reward import damage_bonus, fitness
from src.training.rewards import ActOneTrial
from src.training.room_choices import _coord
from src.training import trial_event
from src.training.two_fights import _credit, _enemy_roster, _link, _name, _number
from src.benchmark_worker import _lane, pack_policy, unpack_policy
from src.act_worker import ACT_STEPS
from tests.check_divine_catalog import BUILD, RUNS, verified_runtime
from tests.check_linked import verify_decision
from tests.check_linked_build import build, verify_sources
from tests.linked_diagnostic import SEEDS


_DUMMY_FIGHTS = {f"BATTLEWORN_DUMMY.pages.INITIAL.options.SETTING_{n}": f"BATTLE_FRIEND_V{n}"
                 for n in (1, 2, 3)}


def _event_fight(previous, action, route, *, campaign, act_index):
    """Verify the acknowledged fight option on the current Unknown node."""
    if (action["kind"] != "choose_event" or previous["decision"]["kind"] != "event_choice"
            or not route or route[-1]["point_type"] != "Unknown"):
        return False
    event, key = previous["event"]["model_id"], action["parameters"]["text_key"]
    if event == "DENSE_VEGETATION":
        return key == "DENSE_VEGETATION.pages.REST.options.FIGHT"
    if event == "PUNCH_OFF":
        return campaign and act_index == 0 and key == "PUNCH_OFF.pages.I_CAN_TAKE_THEM.options.FIGHT"
    if event == "BATTLEWORN_DUMMY":
        return campaign and act_index == 2 and key in _DUMMY_FIGHTS
    return (campaign and act_index == 1 and event == "THE_LANTERN_KEY"
            and key == "THE_LANTERN_KEY.pages.KEEP_THE_KEY.options.FIGHT")


def _check_fabricator_clear(frame, legal, player, summons):
    """The native room finished before Fabricator's final bot appeared. Keep it alive."""
    obs = frame["observation"]
    combat = obs["combat"]
    _check_status(combat["creatures"])
    key = _number(combat["settled_minion"])
    foes = [c for c in combat["creatures"] if c["side"] == "Enemy"]
    outcomes = frame.get("enemy_outcomes")
    _require(combat["phase"] == "None" and "reviving" not in combat and "playable_targets" not in combat
             and player["alive"] and not obs["terminal"] and obs["decision"]["kind"] == "combat_action"
             and not obs.get("outstanding_choice") and not obs.get("outstanding_rewards")
             and list(legal.values()) == [dict(action_id="generate_room_rewards",
                                               kind="generate_room_rewards", parameters={})]
             and len(foes) == 1 and foes[0]["alive"] and foes[0]["combat_id"] == key
             and any(p["model_id"] == "MINION_POWER" for p in foes[0]["powers"])
             and summons == [dict(combat_id=key, model_id=foes[0]["model_id"])]
             and isinstance(outcomes, list)
             and any(e["model_id"] == "FABRICATOR" and e["outcome"] == "defeated" for e in outcomes)
             and all(e["outcome"] == ("alive" if e["combat_id"] == key else "defeated") for e in outcomes),
             "Unconfirmed Fabricator room completion")


def _terminal_inventory(frame, boss, won):
    """Read the permanent deck in native order, never the combat piles."""
    state, obs = frame["scoring_features"], frame["observation"]
    hp, maximum = _number(state["current_hp"]), _number(state["max_hp"])
    _require(_number(state["schema_version"]) == 3 and _number(state["ascension"]) == 0
             and hp <= maximum > 0 and (hp > 0) is won
             and isinstance(state["deck"], list) and state["deck"]
             and isinstance(state["relics"], list), "Invalid terminal scoring features")
    deck = [dict(model_id=_name(c["model_id"]), upgrades=_number(c["upgrades"])) for c in state["deck"]]
    relics = [_name(r) for r in state["relics"]]
    if "combat" in obs:
        _, player = _pilot_view(obs)
        source = obs["visible"]
        _require(source["boss"] == boss and _number(source["current_hp"]) == _number(player["hp"]) == hp
                 and _number(source["max_hp"]) == _number(player["max_hp"]) == maximum,
                 "Conflicting terminal combat state")
    else:
        source = obs["run"]
    _require(_same_json(source["deck"], deck) and source["relics"] == relics,
             "Conflicting terminal inventory")
    return dict(hp=hp, max_hp=maximum, deck=deck, relics=relics)


def play(call, model, seed, draw, *, verbose=False, limit=ACT_STEPS, network=None, campaign=False, track=False,
         gradient=None, recorder=None, intervention=None):
    profiling = recorder is not None and ppo_profile.active()
    _require(intervention is None or recorder is not None and recorder.action, "Intervention requires V8 evidence")
    if recorder is not None:
        _require(campaign and track and isinstance(model, MenuPolicy) and gradient is None,
                 "Invalid PPO rollout")
    if gradient is not None:
        _require(campaign and track and isinstance(model, MenuPolicy), "Invalid practice rollout")
    hello = call("hello")
    subset = "Ironclad A0 frozen campaign v1" if campaign else "Ironclad A0 Act 1 pilot v2"
    _require(hello["server"] == "sts2-native-sim-godot" and hello["protocol_version"] == 1
             and hello["observation_schema_version"] == 2 and hello["certifying"] is False
             and hello["supported_subset"] == subset
             and hello["methods"] == ["hello", "run_reset", "run_step", "close"]
             and all(hello["game_build"][k] == v for k, v in BUILD.items()), "Wrong pilot host")
    rng = np.random.default_rng(draw)
    frames, route, decisions = [], [], Counter()
    ledger = ActOneTrial()
    legal = choice = roster = boss_start = None
    fights = elites = 0
    fight_start = None
    trace = sha256()
    encode_trace = json.JSONEncoder(sort_keys=True, allow_nan=False).encode
    first = None
    opening = None
    acts = []
    metrics = Metrics(reward_fights=isinstance(model, MenuPolicy)) if campaign and track else None
    act_index = 0
    cleared = False
    ancient = "NEOW"

    def finish(won, damage=0, *, abandonment=None):
        if campaign:
            inventory = _terminal_inventory(frame, first["boss"], won)
            if metrics is not None:
                inventory["metrics"] = metrics.summary()
            if abandonment is not None:
                inventory["abandonment"] = abandonment
            if not won:
                acts.append(segment(False, inventory["hp"], damage))
            return dict(seed=seed, draw=draw, network=network, acts=acts, steps=i,
                        outcome="victory" if won else "abandoned" if abandonment else "death",
                        trace_sha256=trace.hexdigest(), **inventory)
        result = dict(seed=seed, draw=draw, opening=opening, outcome="boss_clear" if won else "death",
                      boss=first["boss"], fights=fights, points=ledger.enemy_points,
                      route=route, steps=i, trace_sha256=trace.hexdigest(),
                      elites=elites, damage_bonus=damage)
        result["fitness"] = fitness(result)
        if network is None:
            return dict(result, actions=decisions)
        return dict(result, network=network, **_terminal_inventory(frame, first["boss"], won))

    def segment(won, hp, damage=0):
        return dict(act=act_index + 1, ancient=ancient, opening=opening, boss=first["boss"],
                    cleared=won, hp=hp, route=route, fights=fights, kills=ledger.enemy_points,
                    elites=elites, damage_bonus=damage,
                    steps=i, trace_sha256=trace.hexdigest())

    for i in range(limit + 1):
        if not i:
            frame = call("run_reset", dict(game_build=BUILD, seed=seed, character="IRONCLAD",
                         ascension=0, encounter="first", current_hp=80, max_hp=80, deck=[],
                         use_character_starting_loadout=True))
            verify_decision(frame, neural=True)
        else:
            try:
                frame = call("run_step", dict(action_id=choice))
            except RuntimeError as exc:
                exc.add_note(f"Act {act_index + 1}, step {i}, {kind}, action {choice}")
                if kind == "map_choice" and "Unconfirmed first player decision" in str(exc):
                    exc.add_note(f"Entering {legal[choice]['parameters']['point_type']} with "
                                 f"{obs['visible']['current_hp']} HP and relics {obs['visible']['relics']}")
                if ("combat" in obs and ("Unconfirmed combat result" in str(exc)
                                         or "Unexpected combat end" in str(exc)
                                         or "Invalid death/revival sequence" in str(exc)
                                         or "Unconfirmed death or revival" in str(exc))):
                    enemies = [(c["combat_id"], c["model_id"], c["hp"], c.get("powers"))
                               for c in obs["combat"]["creatures"] if c["side"] == "Enemy"]
                    exc.add_note(f"Enemies before action: {enemies}")
                    if "Unexpected combat end" in str(exc) or "Unconfirmed death or revival" in str(exc):
                        actors = [(c["model_id"], c["hp"], c.get("block"), c.get("next_move"), c.get("powers"))
                                  for c in obs["combat"]["creatures"]]
                        exc.add_note(f"Final decision roster: {actors}")
                        exc.add_note(f"Relics: {obs['visible']['relics']}, potions: {obs['visible']['potions']}")
                if kind == "room_reward_choice" and choice in legal and "Reward not confirmed" in str(exc):
                    params = legal[choice]["parameters"]
                    exc.add_note(f"Reward {params.get('reward_kind')} {params.get('model_id')}, "
                                 f"open potion slots {obs['visible']['potions'].count(None)}")
                if kind == "combat_action" and choice in legal and legal[choice]["kind"] == "play_card":
                    params = legal[choice]["parameters"]
                    hand, = [p["cards"] for p in obs["combat"]["piles"] if p["name"] == "Hand"]
                    for card in hand:
                        if (card["net_id"], card["instance_id"]) == (params["card_id"], params["instance_id"]):
                            exc.add_note(f"Selected card: {card['model_id']}")
                raise
            _require(frame["transition"]["action_id"] == choice, "Wrong step acknowledged")
        frames.append(frame)
        trace.update(encode_trace([choice, frame["state_hash"], frame.get("enemy_outcomes")]).encode())
        advancing = choice == "advance_act"
        if advancing:
            _require(campaign and cleared and act_index < 2, "Unverified act advance")
            act_index += 1
            first = opening = None
            route, fights, ledger = [], 0, ActOneTrial()
            elites = 0
            cleared = False
        action, legal = _link(frames, i, legal, allow_prompt=True, act_index=act_index)
        obs = frame["observation"]
        kind = obs["decision"]["kind"]
        summons = frame["transition"].get("enemy_summons")
        if summons is not None:
            _require(campaign and "combat" in obs and isinstance(summons, list) and summons,
                     "Unexpected enemy summons")
        initial = frame["transition"].get("opening_enemies")
        opening_loss = action and action["kind"] == "choose_map" and kind == "terminal"
        if opening_loss:
            # A first-turn effect can kill the player before the policy sees a
            # hand. Require both sides of the HP transition and the native roster.
            previous = frames[i - 1]["observation"]
            combat = obs.get("combat", {})
            _require(campaign and roster is None and previous["decision"]["kind"] == "map_choice"
                     and action["parameters"]["point_type"] in ("Monster", "Unknown", "Elite")
                     and _number(previous["visible"]["current_hp"]) > 0
                     and obs["terminal"] and not legal and obs.get("outstanding_choice") is None
                     and obs.get("outstanding_rewards") is None and isinstance(initial, list) and initial
                     and combat.get("phase") == "Play" and _number(combat["turn"]) == 1
                     and any(c["side"] == "Enemy" and c["alive"] for c in combat["creatures"]),
                     "Unconfirmed opening defeat")
        elif initial is not None:
            from_map = (action and action["kind"] == "choose_map"
                        and action["parameters"]["point_type"] in ("Monster", "Unknown", "Elite", "Boss"))
            from_dummy = (action and action["kind"] == "choose_event" and act_index == 2
                          and frames[i - 1]["observation"]["event"]["model_id"] == "BATTLEWORN_DUMMY"
                          and obs.get("combat", {}).get("phase") == "None" and not summons
                          and isinstance(initial, list) and len(initial) == 1
                          and initial[0]["model_id"] == _DUMMY_FIGHTS.get(action["parameters"]["text_key"]))
            _require(campaign and roster is None and (from_map or from_dummy)
                     and kind in ("combat_action", "card_choice") and not obs["terminal"]
                     and "combat" in obs and (obs["combat"]["phase"] in ("None", "Play")
                          or (kind == "card_choice" and obs["combat"]["phase"] == "Start"))
                     and _number(obs["combat"]["turn"]) == 1 and isinstance(initial, list) and initial,
                     f"Unexpected opening roster in Act {act_index + 1}, step {i}, {kind}, "
                     f"phase {obs.get('combat', {}).get('phase')}, turn {obs.get('combat', {}).get('turn')}, "
                     f"after {choice}")
        event_fight = False
        abandonment = None
        if i:
            previous = frames[i - 1]["observation"]
            check_card_transition(previous, action, obs)
            if action["kind"] == "choose_event" or "abandoned" in obs or "confirmation" in (obs.get("event") or {}):
                abandonment = trial_event.check_transition(previous, action, obs, campaign=campaign,
                                                           act_index=act_index, route=route)
            if action["kind"] == "choose_event" and previous["event"]["model_id"] == "CRYSTAL_SPHERE":
                check_sphere_transition(previous["event"], action, obs["event"])
            if metrics is not None:
                metrics.observe(previous, action, obs)
            # An event fight stays on the existing map node. Check the acknowledged
            # option before discarding the event frame, without changing the mask.
            event_fight = _event_fight(previous, action, route, campaign=campaign, act_index=act_index)
        # Retain the initial identity and the current fight (including boss entry).
        # Older observations are large and no longer needed for transition checks.
        if i > 1 and roster is None and not (action and action["kind"] == "choose_map"
                                              and action["parameters"]["point_type"] == "Boss"):
            frames[i - 1] = None
        state = frame["scoring_features"]
        _require(obs["run"]["seed"] == seed and all(obs["game_build"][k] == v for k, v in BUILD.items())
                 and type(state["act_index"]) is int and state["act_index"] == act_index
                 and state["character"] == "IRONCLAD", "Wrong run")
        if not i:
            _require(kind == "event_choice" and obs["event"]["model_id"] == "NEOW"
                     and obs["visible"]["floor"] == 0, "Missing Neow opening")
        if advancing:
            ancient = _name(obs["event"]["model_id"])
            _require(kind == "event_choice" and obs["visible"]["floor"] == 1, "Missing Ancient")
            if verbose:
                print("Act", act_index + 1, ancient, "HP", state["current_hp"], file=sys.stderr)
        if first is None and kind == "map_choice":
            _require(opening and action["kind"] == "leave_event", "Invalid opening exit")
            first = obs["map"]
            if verbose:
                print(seed, first["boss"], obs["visible"]["relics"], file=sys.stderr, flush=True)
        if action and action["kind"] == "choose_map":
            node = action["parameters"]
            route.append(node)
            if node["point_type"] == "Boss":
                _require(kind == "combat_action" or (kind == "card_choice" and "combat" in obs
                         and obs.get("outstanding_choice")), "Boss did not start")
                boss_start = i - 1
                if recorder is not None:
                    recorder.progress(route, ledger.enemy_points, elites)
        if route:
            _require((state["map_col"], state["map_row"]) == _coord(route[-1])
                     and state["act_floor"] == route[-1]["row"] + 1, "Wrong room")
        if kind == "act_transition":
            _require(campaign and cleared and act_index < 2 and action["kind"] == "leave_room_rewards"
                     and not obs["terminal"] and not obs.get("outstanding_choice")
                     and not obs.get("outstanding_rewards") and _same_json(frame["legal_actions"], [
                         dict(action_id="advance_act", kind="advance_act", parameters={})]),
                     "Invalid act transition")
            choice = "advance_act"
            continue
        if kind == "map_choice":
            _require(not cleared, "Unexpected map after boss")
            path = obs["map"]
            _require([_coord(p) for p in path["visited"]] == list(map(_coord, route))
                     and path["points"] == first["points"] and path["boss"] == first["boss"],
                     "Map or path changed")
            if recorder is not None:
                recorder.progress(route, ledger.enemy_points, elites)
        if kind == "run_terminal":
            _require(route and roster is None and boss_start is None and obs["terminal"] and not legal
                     and type(state["current_hp"]) is int and state["current_hp"] == 0,
                     "Unconfirmed noncombat death")
            return finish(False, abandonment=abandonment)
        if "combat" in obs:
            if roster is None:
                _require(event_fight or (action and action["kind"] == "choose_map"), "Unexpected combat entry")
                roster = {}
                probed = initial is not None
                fights += 1
                if metrics is not None:
                    metrics.enter_fight()
                fight_start = i
            visible = _enemy_roster(obs)
            _require(visible or initial or i != fight_start, "Missing initial enemies")
            # The probe sees the initial roster before turn-start effects.
            # Once supplied, only verified spawns can extend that roster.
            evidence = initial + (summons or []) if initial else summons
            for summon in evidence or ():
                key = _number(summon["combat_id"])
                _require(key not in roster and all(c["combat_id"] != key or c["side"] == "Enemy"
                         for c in obs["combat"]["creatures"]), "Reused summon ID")
                roster[key] = _name(summon["model_id"])
            for key, name in visible.items():
                _require((not probed or key in roster) and roster.setdefault(key, name) == name,
                         "Reused combat ID")
            view, player = _pilot_view(obs)
            if "settled_minion" in obs["combat"]:
                _require(campaign and act_index == 2 and boss_start is None and probed and i > fight_start
                         and [e["model_id"] for e in frames[fight_start]["transition"]["opening_enemies"]] == ["FABRICATOR"]
                         and action["kind"] == "end_turn", "Unexpected settled minion")
                _check_fabricator_clear(frame, legal, player, summons)
                won = True  # _credit below still verifies every ID, summon and final status.
            else:
                won = None if obs.get("outstanding_choice") else _combat(view, legal, act_index=act_index)
            if opening_loss:
                _require(won is False, "Unconfirmed opening defeat")
            elif initial and obs["combat"]["phase"] in ("Start", "Play"):
                _check_status(obs["combat"]["creatures"])
                _require(won is None and player["alive"] and legal
                         and not obs.get("outstanding_rewards")
                         and kind == ("card_choice" if obs.get("outstanding_choice") else "combat_action")
                         and (any(c["side"] == "Enemy" and c["alive"] for c in obs["combat"]["creatures"])
                              or (kind == "combat_action" and obs["combat"].get("reviving") is True)),
                         "Invalid active opening")
            elif initial:
                _require(won and all(row["outcome"] == "defeated" for row in frame["enemy_outcomes"]),
                         "Unconfirmed opening victory")
            if won is not None:
                previous_points = ledger.enemy_points
                try:
                    _credit(ledger, fights, roster, frame)
                except (KeyError, ValueError) as exc:
                    exc.add_note(f"Act {act_index + 1}, step {i}, fight {fights}, observed {roster}, "
                                 f"outcomes {frame.get('enemy_outcomes')}")
                    raise
                confirmed_kill = ledger.enemy_points > previous_points
                _require((state["current_hp"] > 0) is won, "Inconsistent player result")
                roster = None
                if boss_start is not None:
                    _require(boss_result(frames[boss_start:], act_index=act_index,
                                         validate_prompt=lambda f: encode_act(
                                             f, act_index=act_index, campaign=campaign, model=model)) is won,
                             "Boss check disagrees")
                    _require(not won or confirmed_kill, "No confirmed boss-room defeat")
                    if metrics is not None:
                        metrics.record_boss(frames[boss_start:])
                if recorder is not None:
                    if recorder.long_term:
                        for key, stat in (("current_hp", "hp"), ("max_hp", "max_hp")):
                            _require(_number(state[key]) == _number(obs["visible"][key]) == _number(player[stat]),
                                     "Conflicting post-fight HP")
                    recorder.fight_result(won, act=act_index, depth=len(route), hp=state["current_hp"],
                                          maximum=state.get("max_hp"), frames=frames)
                if not won:
                    return finish(False, damage_bonus(frames, fight_start))
                if route[-1]["point_type"] == "Elite" and confirmed_kill:
                    elites += 1
                if recorder is not None:
                    recorder.progress(route, ledger.enemy_points, elites, cleared=boss_start is not None)
                if boss_start is not None:
                    if not campaign:
                        return finish(True)
                    acts.append(segment(True, _terminal_inventory(frame, first["boss"], True)["hp"]))
                    if act_index == 2:
                        return finish(True)
                    cleared, boss_start = True, None
                for j in range(fight_start, i):
                    frames[j] = None
                choice = "generate_room_rewards"
                if i == limit:
                    break
                continue
            _require("enemy_outcomes" not in frame, "Premature outcome")
        else:
            _require(roster is None and boss_start is None, "Abandoned combat")
        if i == limit:
            break
        try:
            if profiling:
                start = perf_counter()
            decision = _encode_decision(frame, legal, act_index, campaign=campaign, model=model)
            if profiling:
                ppo_profile.record("encoding", perf_counter() - start)
            if metrics is not None:
                metrics.offer(obs, decision.slots, legal)
            if profiling:
                start = perf_counter()
            choice = (decision.sample(model, rng) if gradient is None else
                      decision.sample(model, rng, gradient=gradient))
            if profiling:
                ppo_profile.record("inference", perf_counter() - start)
            if recorder is not None and not decision.forced:
                if intervention is not None and intervention.matches(len(recorder.rows), act_index, kind, obs, route):
                    choice = intervention.choose(trace, decision.slots, choice)
                if recorder.long_term:
                    _require(max(0, _number(obs["visible"]["floor"]) - 1) == len(route),
                             "Decision floor disagrees with route")
                recorder.record(frame, choice, act_index, step=i)
        except ValueError as exc:
            exc.add_note(f"Act {act_index + 1}, step {i}, {kind}, after {choice}, legal={len(legal)}")
            if "event" in obs:
                exc.add_note(f"Event: {obs['event']['model_id']}")
            if kind == "combat_action" and str(exc) == "Missing intents":
                for c in obs["combat"]["creatures"]:
                    if c["side"] == "Enemy" and c["alive"] and not c["next_move"]["intents"]:
                        exc.add_note(f"Missing intent for {c['model_id']}: {c['next_move']}, {c['powers']}")
            raise
        selected = legal[choice]
        if (not i or advancing) and kind == "event_choice":
            opening = selected["parameters"]["text_key"].split(".")[-1]
        decisions[selected["kind"]] += 1
        if verbose and kind != "combat_action":
            print(i, choice, file=sys.stderr, flush=True)
    raise ValueError("Act action budget exhausted; no result")


def pilot_request(call, request):
    _require(isinstance(request, list) and len(request) in (5, 6), "Invalid pilot request")
    if len(request) == 6:
        from src.act_worker import _trial
        return _trial(play, call, request)
    seed, draw, network, data, verbose = request
    _require(seed in SEEDS and type(draw) is int and 0 <= draw < 2**32
             and type(network) is int and 0 <= network < 25 and type(verbose) is bool,
             "Invalid pilot request")
    parent = None if data is None else unpack_policy(base64.b64decode(data, validate=True))
    return play(call, policy(network, parent), seed, draw, verbose=verbose)


def check(root, *, network, draw, seeds, repeat, fresh, verbose):
    parent = None
    if not fresh:
        from src.dashboard import _read
        from src.linked_training import load
        models, state = load(RUNS / "simulator-dashboard/linked-training.bin", _read)
        parent = base64.b64encode(pack_policy(models[network])).decode("ascii")
        print("Combat initialization: generation", len(state["history"]), "slot", network, flush=True)
    verified_runtime(root)
    with TemporaryDirectory(dir=RUNS, prefix="act-") as temp:
        directory = Path(temp)
        build(directory, act=True)
        for seed in seeds:
            def execute():
                verify_sources(directory, act=True)
                with _lane(root, directory, act=True) as send:
                    return send([seed, draw, network, parent, verbose])

            result = execute()
            if repeat:
                _require(execute() == result, "Different pilot result on replay")
            print(json.dumps(result, allow_nan=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--isolated-simulator", type=Path, required=True)
    parser.add_argument("--network", type=int, choices=range(25), default=0)
    parser.add_argument("--draw", type=int, default=42)
    parser.add_argument("--seeds", nargs="+", choices=SEEDS, default=SEEDS)
    parser.add_argument("--repeat", action="store_true")
    parser.add_argument("--fresh", action="store_true")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()
    check(args.isolated_simulator, network=args.network, draw=args.draw, seeds=args.seeds,
          repeat=args.repeat, fresh=args.fresh, verbose=args.verbose)
