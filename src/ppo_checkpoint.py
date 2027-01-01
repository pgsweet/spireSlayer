"""Independent, transactional PPO checkpoints. No writes to the genetic campaign."""

from contextlib import closing, contextmanager
from hashlib import sha256
import json
import math
import re
import sqlite3

from . import act_worker, behavior_probe, measurements
from .act_training import CAMPAIGN_HOSTS
from .training import act_policy, counterfactual, ppo, ppo_inventory, practice_maps
from .training.act_one import _require
from .training.storage import unique_fields
from tests.check_divine_catalog import BUILD
from tests.check_linked_build import (ACT_PIN, CAMPAIGN_PIN, PRE_ACTION_CAMPAIGN, PRE_COMBAT_CAMPAIGN,
                                      PRE_CONTEXT_ACT, PRE_CONTEXT_CAMPAIGN,
                                      PRE_ENCOUNTERS_CAMPAIGN, PRE_FAST_ACT, PRE_FAST_CAMPAIGN, PRE_GROUP_CAMPAIGN,
                                      PRE_PROFILE_CAMPAIGN, PRE_RECOVERY_HOSTS, PRE_TRIAL_HOSTS, RETURNING_HOSTS,
                                      OPENING_HOSTS, THORNS_HOSTS)

LIMIT = 2500
REPEATS = 2
GAMES = REPEATS * len(act_worker.TRAINING_POOL)
RETRIES = 3  # Original draw stride and whole-batch retry limit. Bound to existing checkpoints.
INTERVAL = measurements.INTERVAL
CAMPAIGN_INTERVAL = 100
CAMPAIGN_DRAW = 72001
WINDOW = 25
REVISITS = 10
METRICS = ("policy_loss", "value_loss", "entropy", "kl", "decisions")
MIXED_SCHEMA = 13
V9_SCHEMA = 14
SLOW_SCHEMA = 15
V10_SCHEMA = 16
WEIGHTED_SCHEMA = 17
FOCUSED_SCHEMA = 18
TACTICAL_SCHEMA = 19
COVERAGE_SCHEMA = 20
FORECAST_SCHEMA = 21
BOSS_REPLAY_SCHEMA = 22
BALANCED_REPLAY_SCHEMA = 23
_V10_SCHEMAS = (V10_SCHEMA, WEIGHTED_SCHEMA, FOCUSED_SCHEMA, TACTICAL_SCHEMA,
                COVERAGE_SCHEMA, FORECAST_SCHEMA, BOSS_REPLAY_SCHEMA, BALANCED_REPLAY_SCHEMA)
_MIXED_SCHEMAS = (MIXED_SCHEMA, V9_SCHEMA, SLOW_SCHEMA, *_V10_SCHEMAS)
_ACTION_POLICIES = (act_policy.ACTION_VERSION, act_policy.V10_VERSION)


def _objective(schema):
    return dict(v9=schema == V9_SCHEMA, slow=schema == SLOW_SCHEMA,
                v10=schema in _V10_SCHEMAS, weighted=schema == WEIGHTED_SCHEMA, focused=schema == FOCUSED_SCHEMA,
                tactical=schema == TACTICAL_SCHEMA, coverage=schema == COVERAGE_SCHEMA,
                forecast=schema == FORECAST_SCHEMA, boss_replay=schema == BOSS_REPLAY_SCHEMA,
                balanced_replay=schema == BALANCED_REPLAY_SCHEMA)


def _check_objective(mixed, v9, slow, v10, weighted, focused, tactical, coverage, forecast, boss_replay,
                     balanced_replay):
    flags = (v9, slow, v10)
    variants = (weighted, focused, tactical, coverage, forecast, boss_replay, balanced_replay)
    _require(all(type(f) is bool for f in flags) and sum(flags) <= 1 and (mixed is True or not any(flags))
             and all(type(f) is bool for f in variants) and sum(variants) <= 1 and (not any(variants) or v10),
             "Invalid mixed PPO objective")


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


_ACTION_HOSTS = (PRE_GROUP_CAMPAIGN, PRE_PROFILE_CAMPAIGN, CAMPAIGN_PIN)
_COMBAT_HOSTS = (PRE_ACTION_CAMPAIGN, *_ACTION_HOSTS)
_CONTEXT_HOSTS = (PRE_COMBAT_CAMPAIGN, *_COMBAT_HOSTS)
_EVALUATORS = {PRE_CONTEXT_CAMPAIGN: PRE_CONTEXT_ACT, **dict.fromkeys(_CONTEXT_HOSTS, ACT_PIN)}


def _check_source(run, source):
    if source is not None:
        fields = {"run_id", "update", "actor_sha256"}
        _require(isinstance(source, dict) and source.keys() in (
                     fields, fields | {"parent_update"}, fields | {"via_run_id", "via_update"})
                 and ("via_run_id" not in source or (type(source["via_run_id"]) is int
                      and 0 < source["via_run_id"] < 2**52 and source["via_run_id"] not in (run, source["run_id"])
                      and type(source["via_update"]) is int and 1 <= source["via_update"] <= LIMIT
                      and type(source["update"]) is int and source["update"] % INTERVAL == 0))
                 and type(source["run_id"]) is int and 0 < source["run_id"] < 2**52 and source["run_id"] != run
                 and type(source["update"]) is int and 1 <= source["update"] <= LIMIT
                 and ("parent_update" not in source or (type(source["parent_update"]) is int
                      and source["update"] % INTERVAL == 0 and source["update"] < source["parent_update"] <= LIMIT))
                 and isinstance(source["actor_sha256"], str) and re.fullmatch("[0-9a-f]{64}", source["actor_sha256"]),
                 "Invalid mixed PPO source")


def _check_active_source(db, source, *, v10=False, require_v10=False):
    """Legacy comparison stores can import separately. New samplers need a local active V10."""
    active = db.execute("SELECT run,n FROM learners ORDER BY id DESC LIMIT 1").fetchone()
    if require_v10:
        _require(active and json.loads(_saved_spec(db, *active))["schema"] in _V10_SCHEMAS,
                 "Replay requires an active V10 source")
    if "via_run_id" in source:
        _require(v10 and active == (source["via_run_id"], source["via_update"]), "Stale PPO parent selection")
        saved = json.loads(_saved_spec(db, *active))
        recorded = saved.get("source")
        _require(saved["schema"] in _V10_SCHEMAS and recorded and all(
            recorded[k] == source[k] for k in ("run_id", "update", "actor_sha256")), "Stale PPO parent policy")
        row = db.execute("SELECT actor, fingerprint FROM batches WHERE run=? AND n=? AND assessment IS NOT NULL",
                         (source["run_id"], source["update"])).fetchone()
        _require(row and type(row[0]) is bytes and sha256(row[0]).digest() == row[1] == bytes.fromhex(
            source["actor_sha256"]), "Missing or changed PPO parent policy")
        actor = act_policy.unpack(row[0])
        _require(type(actor) is act_policy.V10Policy, "Expected a V10 parent")
        return actor
    if active is None:
        return
    _require(active == (source["run_id"], source.get("parent_update", source["update"])), "Stale PPO warm start")
    row = db.execute("SELECT fingerprint, actor IS NOT NULL AND assessment IS NOT NULL, record FROM batches "
                     "WHERE run=? AND n=?", (active[0], source["update"])).fetchone()
    _require(row and row[0] == bytes.fromhex(source["actor_sha256"]) and ("parent_update" not in source or row[1]),
             "Stale PPO warm start")
    parent = json.loads(row[2], object_pairs_hook=unique_fields)
    _require(isinstance(parent, dict) and parent.get("policy") in _ACTION_POLICIES
             and (v10 or parent["policy"] == act_policy.ACTION_VERSION)
             and (not require_v10 or parent["policy"] == act_policy.V10_VERSION), "Incompatible PPO warm start")


def _spec(campaign=CAMPAIGN_PIN, *, extended=False, relic_bonus=False, overflow=False, attention=False,
          context=False, combat=False, action=False, mixed=False, source=None, area_hosts=None,
          v9=False, slow=False, v10=False, weighted=False, focused=False, tactical=False, coverage=False,
          forecast=False, boss_replay=False, balanced_replay=False):
    _check_objective(mixed and area_hosts != PRE_RECOVERY_HOSTS, v9, slow, v10, weighted, focused, tactical,
                     coverage, forecast, boss_replay, balanced_replay)
    spec = dict(schema=1, learning=ppo.VERSION, policy=act_policy.MENU_VERSION, build=BUILD,
                campaign=campaign, evaluation=_EVALUATORS.get(campaign, PRE_FAST_ACT),
                reward="campaign-progress-v1",
                maps=act_worker.TRAINING_POOL, repeats=REPEATS, retries=RETRIES,
                interval=INTERVAL, holdouts=act_worker.HOLDOUTS, assessment_draw=measurements.DRAW)
    if extended:
        spec.update(schema=2, credit="strategic-gae-v1", bonus=ppo.RELIC_BONUS if relic_bonus else 0,
                    schedule="late-acts-v1", games=GAMES, repeats=1, pool=act_worker.PPO_POOL,
                    window=WINDOW, revisits=REVISITS, campaign_holdouts=act_worker.PPO_HOLDOUTS,
                    campaign_interval=CAMPAIGN_INTERVAL, campaign_draw=CAMPAIGN_DRAW)
        if overflow:
            spec["extra_reserves"] = act_worker.PPO_RESERVES - RETRIES
    if attention:
        spec.update(schema=4 if extended else 3, learning=ppo.ATTENTION_VERSION,
                    policy=act_policy.ATTENTION_VERSION, outcome_weight=ppo.OUTCOME_WEIGHT)
    if context:
        _require(attention and campaign in _CONTEXT_HOSTS, "Wrong V6 host")
        spec.update(schema=6 if extended else 5, learning=ppo.CONTEXT_VERSION, policy=act_policy.CONTEXT_VERSION)
        if extended:
            spec.update(schedule=practice_maps.VERSION, window=practice_maps.WINDOW, revisits=practice_maps.REVISITS)
    if combat:
        _require(context and campaign in _COMBAT_HOSTS, "Wrong V7 host or policy")
        spec.update(schema=8 if extended else 7, learning=ppo.COMBAT_VERSION, policy=act_policy.COMBAT_VERSION)
        if extended:
            spec.update(schedule=practice_maps.COMBAT_VERSION, revisits=practice_maps.COMBAT_REVISITS,
                        pool=act_worker.COMBAT_POOL, campaign_holdouts=act_worker.COMBAT_HOLDOUTS)
    if action:
        _require(combat and campaign in _ACTION_HOSTS, "Wrong V8 host or policy")
        spec.update(schema=10 if extended else 9, learning=ppo.ACTION_VERSION, policy=act_policy.ACTION_VERSION)
        if campaign != PRE_GROUP_CAMPAIGN:
            spec.update(schema=12 if extended else 11, learning=ppo.TURN_VERSION)
        if extended:
            spec.update(schedule=practice_maps.ACTION_VERSION, pool=act_worker.ACTION_POOL)
    if boss_replay or balanced_replay:
        _require(source and "via_run_id" not in source, "Replay requires a direct V10 source")
        _require(area_hosts is None or area_hosts == RETURNING_HOSTS, "Unknown replay host")
    _require(coverage or forecast or not source or "via_run_id" not in source, "Previous policy requires Coverage or Forecast replay")
    if mixed:
        _require(action and extended and not relic_bonus and campaign == CAMPAIGN_PIN, "Invalid mixed PPO settings")
        _require(area_hosts is None or area_hosts in (OPENING_HOSTS, RETURNING_HOSTS) or
                 (not forecast and area_hosts == THORNS_HOSTS) or
                 (not (tactical or coverage or forecast) and area_hosts in (PRE_RECOVERY_HOSTS, PRE_TRIAL_HOSTS)), "Unknown mixed PPO host")
        # Keep the common base pin, and bind both derived builds in slot order.
        # Act 1 assessments retain their historical pin and player history.
        spec.update(schema=MIXED_SCHEMA, schedule="uniform-mixed-v1", revisits=0, window=0,
                    prior_runs=1, slot_order=act_worker.MIXED_AREAS,
                    area_hosts=area_hosts if area_hosts is not None else RETURNING_HOSTS, source=source)
    if v9:
        spec.update(schema=V9_SCHEMA, credit="action-conditioned-v1", menu_lambda=ppo.MENU_LAMBDA,
                    rate=ppo.V9_RATE, exploration=ppo.EXPLORATION, drift=ppo.DRIFT)
    elif slow:
        spec.update(schema=SLOW_SCHEMA, rate=ppo.PILOT_RATE)
    elif v10:
        spec.update(schema=V10_SCHEMA, learning=ppo.V10_VERSION, policy=act_policy.V10_VERSION,
                    rate=ppo.V10_RATE, replay=counterfactual.V10, pairs_per_area=counterfactual.V10_PER_AREA,
                    pair_credit="health-balanced-v1")
        if weighted:
            spec.update(schema=WEIGHTED_SCHEMA, drift=ppo.DRIFT, pair_credit="health-conditional-v1")
        elif focused:
            spec.update(schema=FOCUSED_SCHEMA, focus_step=ppo.FOCUS_STEP)
        elif tactical:
            spec.update(schema=TACTICAL_SCHEMA, replay=counterfactual.TACTICAL,
                        pairs_per_area=counterfactual.TACTICAL_PER_AREA, focus_step=ppo.FOCUS_STEP,
                        credit="paired-turn-win-v1", menu_lambda=ppo.MENU_LAMBDA,
                        prediction_step=ppo.PAIR_PREDICTION_STEP)
        elif coverage or forecast or boss_replay or balanced_replay:
            spec.update(schema=COVERAGE_SCHEMA, replay=counterfactual.COVERAGE,
                        pairs_per_area=counterfactual.COVERAGE_PER_AREA, focus_step=ppo.FOCUS_STEP,
                        credit="paired-combat-gaps-v1", menu_lambda=ppo.LAMBDA,
                        prediction_step=ppo.PAIR_PREDICTION_STEP, separate_health=True)
            if forecast or boss_replay or balanced_replay:
                spec.update(schema=FORECAST_SCHEMA, credit="turn-baseline-v1", forecast_weight=ppo.FORECAST_WEIGHT)
            if boss_replay:
                spec.update(schema=BOSS_REPLAY_SCHEMA, replay=counterfactual.BOSS_REPLAY,
                            pairs_per_area=counterfactual.BOSS_REPLAY_PER_AREA)
            elif balanced_replay:
                spec.update(schema=BALANCED_REPLAY_SCHEMA, replay=counterfactual.BALANCED_REPLAY,
                            pairs_per_area=counterfactual.BALANCED_REPLAY_PER_AREA)
    return _json(spec)


def _specs(attention=False, context=False, combat=False, action=False, *, mixed=False, source=None,
           area_hosts=None, v9=False, slow=False, v10=False, weighted=False, focused=False, tactical=False,
           coverage=False, forecast=False, boss_replay=False, balanced_replay=False):
    """Canonical checkpoint specs keyed by the recording host and training options."""
    _check_objective(mixed, v9, slow, v10, weighted, focused, tactical, coverage, forecast, boss_replay, balanced_replay)
    if mixed:
        return {(CAMPAIGN_PIN, True, False, overflow):
                _spec(extended=True, overflow=overflow, attention=attention, context=context,
                      combat=combat, action=action, mixed=True, source=source, area_hosts=area_hosts,
                      v9=v9, slow=slow, v10=v10, weighted=weighted, focused=focused, tactical=tactical,
                      coverage=coverage, forecast=forecast, boss_replay=boss_replay, balanced_replay=balanced_replay)
                for overflow in (False, True)}
    if attention:
        hosts = _ACTION_HOSTS if action else _COMBAT_HOSTS if combat else _CONTEXT_HOSTS if context else _EVALUATORS
        return {(host, expanded, bonus, overflow):
                _spec(host, extended=expanded, relic_bonus=bonus, overflow=overflow, attention=True,
                      context=context, combat=combat, action=action)
                for host in hosts
                for expanded, bonus, overflow in ((False, False, False), (True, False, False),
                                                   (True, True, False), (True, False, True), (True, True, True))}
    specs = {(host, False, False, False): _spec(host) for host in CAMPAIGN_HOSTS}
    # Earlier hosts did not support expanded maps or campaign assessments.
    for host in (PRE_FAST_CAMPAIGN, PRE_ENCOUNTERS_CAMPAIGN, *_EVALUATORS):
        for bonus in (False, True):
            specs[host, True, bonus, False] = _spec(host, extended=True, relic_bonus=bonus)
            if host != PRE_FAST_CAMPAIGN:
                specs[host, True, bonus, True] = _spec(host, extended=True, relic_bonus=bonus, overflow=True)
    return specs


def _saved_spec(db, run, n):
    """Validate the active learner under the write transaction before updating it."""
    row = db.execute("SELECT spec FROM learners WHERE run=? AND n=? AND id=(SELECT max(id) FROM learners)",
                     (run, n)).fetchone()
    _require(row, "Stale PPO checkpoint")
    saved = json.loads(row[0], object_pairs_hook=unique_fields)
    _require(isinstance(saved, dict), "Stale PPO checkpoint")
    if saved.get("schema") in _MIXED_SCHEMAS:
        source = saved.get("source")
        _check_source(run, source)
        formats = (_specs(True, True, True, True, mixed=True, source=source,
                          area_hosts=saved.get("area_hosts"), **_objective(saved["schema"])),)
    else:
        formats = (_specs(), _specs(True), _specs(True, True), _specs(True, True, True), _specs(True, True, True, True))
    _require(any(row[0] in specs.values() for specs in formats), "Stale PPO checkpoint")
    return row[0]


def _maps(run, n, retry, history):
    """Uniform exploration plus distinct later-act maps from recent training only."""
    _require(len(history) == n - 1, "Wrong schedule history")
    prefix = f"ppo-maps-v1/{run}/{n}/0/".encode()

    def rank(seed):
        return sha256(prefix + seed.encode()).digest()

    recent = history[-WINDOW:]
    pools = {i: {s for row in recent for s in row["_late"][i]} for i in (2, 3)}
    _require(pools[2] | pools[3] <= set(act_worker.PPO_POOL + act_worker.TRAINING_POOL),
             "Unknown curriculum map")
    deep = sorted(pools[3], key=rank)[:REVISITS // 2]
    revisit = deep + sorted(pools[2] - set(deep), key=rank)[:REVISITS - len(deep)]
    fresh = sorted(set(act_worker.PPO_POOL) - set(revisit), key=rank)
    start = retry * GAMES
    return (revisit + fresh)[start:start + GAMES], len(revisit)


def _practice(run, n, retry, history, context, combat, action):
    if action:
        return practice_maps.maps(act_worker.ACTION_POOL, run, n, retry, history)
    if combat:
        return practice_maps.maps(act_worker.COMBAT_POOL, run, n, retry, history)
    if context:
        return practice_maps.maps(act_worker.PPO_POOL, run, n, retry, history)
    return _maps(run, n, retry, history)


def schedule(run, n, retry, *, history=None, context=False, combat=False, action=False, mixed=False):
    """A distinct action stream per slot and attempt, preserving all historical draws."""
    limit = RETRIES if history is None else act_worker.PPO_RESERVES
    _require(type(run) is int and 0 < run < 2**52 and type(n) is int and 1 <= n <= LIMIT
             and type(retry) is int and 0 <= retry <= limit, "Invalid PPO schedule")
    _require(type(mixed) is bool and (not mixed or (action is True and history is not None and len(history) == n - 1)),
             "Invalid mixed PPO schedule")
    if retry <= RETRIES:
        offset = ((n - 1) * (1 + RETRIES) + retry) * GAMES
        start = 1_000_000 + run % (2**32 - 1_000_000 - LIMIT * (1 + RETRIES) * GAMES)
    else:
        # Extra per-slot attempts fit between the frozen evaluation draws
        # (71001 and 72001) and the original training range.
        extra = act_worker.PPO_RESERVES - RETRIES
        offset = ((n - 1) * extra + retry - RETRIES - 1) * GAMES
        start = 100_000 + run % (900_000 - LIMIT * extra * GAMES)
    if mixed:
        # Draw one permutation for all slots and reserves. History-dependent
        # revisits would break the pairing between fresh and transferred actors.
        seeds = practice_maps._action_order(run, n)[retry * GAMES:(retry + 1) * GAMES]
    else:
        seeds = (act_worker.TRAINING_POOL * REPEATS if history is None
                 else _practice(run, n, retry, history, context, combat, action)[0])
    return [(seed, start + offset + i) for i, seed in enumerate(seeds)]


def validate_batch(run, n, retry, cases, *, history=None, context=False, combat=False, action=False, mixed=False):
    _require(len(cases) == GAMES, "Incomplete PPO batch")
    options = dict(history=history, context=context, combat=combat, action=action, mixed=mixed)
    final = schedule(run, n, retry, **options)
    rounds = [schedule(run, n, i, **options) for i in range(retry)] if history is not None else []
    rounds.append(final)
    attempts = []
    for i, case in enumerate(cases):
        act_worker.validate_case(case, ppo=history is not None, action=action)
        pair = case["seed"], case["draw"]
        choices = [r[i] for r in rounds]
        _require("acts" in case and case["network"] == 0 and pair in choices,
                 "Mismatched PPO rollout")
        attempts.append(choices.index(pair))
    _require(max(attempts) == len(rounds) - 1, "Inconsistent PPO retry count")
    if history is not None:
        width = 0 if mixed else _practice(run, n, 0, history, context, combat, action)[1]
        return dict(curriculum=attempts[:width].count(0), replacements=sum(attempts))


def _campaign_counts(rows):
    valid = [case for case in rows if case["outcome"] != "invalid"]
    abandoned = sum(c["outcome"] == "abandoned" for c in valid)
    return dict(valid=len(valid), invalid=len(rows) - len(valid),
                **(dict(abandoned=abandoned) if abandoned else {}),
                clears=sum(c["acts"][0]["cleared"] for c in valid),
                act3=sum(len(c["acts"]) == 3 for c in valid),
                victories=sum(c["outcome"] == "victory" for c in valid))


def _areas(rows):
    # Slice before filtering invalid campaigns so the original area is preserved.
    width = len(act_worker.MIXED_AREAS)
    groups = (rows[i::width] for i in range(width))
    return {name: dict(games=len(group), **_campaign_counts(group))
            for name, group in zip(act_worker.MIXED_AREAS, groups, strict=True)}


def summary(n, retry, cases, metrics, plan=None, *, attention=False, context=False, combat=False,
            action=False, decisions=None, baseline=None, mixed=False, source=None,
            v9=False, slow=False, v10=False, weighted=False, focused=False, tactical=False,
            coverage=False, forecast=False, boss_replay=False, balanced_replay=False, pairs=None):
    """Results describe the frozen collector, before this update's optimizer step."""
    _check_objective(mixed, v9, slow, v10, weighted, focused, tactical, coverage, forecast, boss_replay, balanced_replay)
    if v10:
        counterfactual.validate_counts(pairs, weighted=weighted or focused, tactical=tactical,
                                       coverage=coverage or forecast or boss_replay or balanced_replay)
    else:
        _require(pairs is None, "Unexpected PPO replay counts")
    steps = sum(c["steps"] for c in cases)
    expected = set(METRICS) | ({"outcome_loss"} if attention else set())
    _require(isinstance(metrics, dict) and set(metrics) == expected
             and all(type(x) in (int, float) and math.isfinite(x) for x in metrics.values())
             and (not attention or metrics["outcome_loss"] >= 0)
             and type(metrics["decisions"]) is int and 0 < metrics["decisions"] <= steps,
             "Invalid PPO statistics")
    if combat:
        from .training import decision_stats
        decision_stats.validate(decisions, metrics["decisions"])
    else:
        _require(decisions is None, "Unexpected combat diagnostics")
    if baseline is not None:
        behavior_probe.validate(baseline)
    inventory = ppo_inventory.summarize(cases)
    abandoned = sum(c["outcome"] == "abandoned" for c in cases)

    def visits(act):
        return sum(counts["attempts"] for (index, _), counts in inventory["bosses"].items() if index == act)

    first = [c["acts"][0] for c in cases]
    late = {i: sorted({c["seed"] for c in cases if len(c["acts"]) >= i}) for i in (2, 3)}
    # Track skippable groups separately from confirmed bonus-eligible pickups.
    offers = {}
    if all("metrics" in c for c in cases):
        offers = {k: sum(c["metrics"][k] for c in cases) for k in ("relic_offered", "relic_skipped")}
    return dict(update=n, games=len(cases), steps=steps, retries=retry, _late=late, **offers,
                **(dict(abandoned=abandoned) if abandoned else {}),
                **(dict(mixed=True, source=source, areas=_areas(cases)) if mixed else {}),
                **(dict(v9=True) if v9 else {}),
                **(dict(slow=True) if slow else {}),
                **(dict(v10=True, pairs=pairs) if v10 else {}),
                **(dict(weighted=True) if weighted else {}),
                **(dict(focused=True) if focused else {}),
                **(dict(tactical=True) if tactical else {}),
                **(dict(coverage=True) if coverage else {}),
                **(dict(forecast=True) if forecast else {}),
                **(dict(boss_replay=True) if boss_replay else {}),
                **(dict(balanced_replay=True) if balanced_replay else {}),
                **practice_maps.summary(cases), **({"context": True} if context else {}),
                **({"combat": True, "behavior": decisions} if combat else {}),
                **({"action": True} if action else {}),
                **({"_baseline": baseline} if baseline is not None else {}),
                fitness=sum(c["fitness"] for c in cases) / (10 * len(cases)),
                floor=sum(len(a["route"]) for a in first) / len(cases),
                bosses=visits(1), boss2=visits(2), boss3=visits(3), _inventory=inventory,
                clears=sum(a["cleared"] for a in first), act3=sum(len(c["acts"]) >= 3 for c in cases),
                victories=sum(c["outcome"] == "victory" for c in cases), **metrics, **(plan or {}))


def campaign_summary(n, rows, *, combat=False, mixed=False):
    panel = act_worker.COMBAT_HOLDOUTS if combat else act_worker.PPO_HOLDOUTS
    _require(isinstance(rows, list) and len(rows) == len(panel),
             "Incomplete campaign assessment")
    for case, seed in zip(rows, panel, strict=True):
        _require(isinstance(case, dict) and case.get("seed") == seed, "Unexpected campaign assessment seed")
        if case == dict(seed=seed, outcome="invalid"):
            continue
        act_worker.validate_case(case, ppo_eval=True)
        _require(case["network"] == 0 and case["draw"] == CAMPAIGN_DRAW, "Wrong campaign assessment draw")
    return dict(update=n, **_campaign_counts(rows), **(dict(mixed=True, areas=_areas(rows)) if mixed else {}))


def rotating_panel(n):
    """Ten consecutive seeds per group. Skip the 200-seed prefixes and the comparison tail."""
    _require(type(n) is int and 0 < n <= LIMIT and n % CAMPAIGN_INTERVAL == 0, "Unexpected rotating assessment")
    start = 200 + 10 * (n // CAMPAIGN_INTERVAL - 1)
    _require(start + 10 <= 950, "Rotating assessment exhausted")
    return tuple(seed for g in act_worker.PPO_GROUP_IDS for seed in act_worker.evaluation_group(g)[start:start + 10])


def generalization_summary(n, rows):
    panel = rotating_panel(n)
    _require(isinstance(rows, dict) and rows.keys() == set(act_worker.MIXED_AREAS),
             "Missing rotating assessment area")
    combined = []
    for group in rows.values():
        _require(isinstance(group, list) and len(group) == len(panel), "Incomplete rotating assessment")
        for seed, case in zip(panel, group, strict=True):
            _require(isinstance(case, dict) and case.get("seed") == seed and type(case.get("draw")) is int
                     and case["draw"] == act_worker.PPO_GROUP_DRAW, "Wrong rotating assessment assignment")
            if case.get("outcome") == "invalid":
                _require(case.keys() == {"seed", "draw", "outcome", "reason"}
                         and case["reason"] in (*act_worker.EvaluationFailure.REASONS, "worker_exchange"),
                         "Invalid rotating assessment failure")
            else:
                act_worker.validate_case(case, ppo_eval=True, independent=True, action=True)
        combined.extend(group)
    boss3 = sum(c["acts"][2]["route"][-1]["point_type"] == "Boss" for c in combined
                if c["outcome"] != "invalid" and len(c["acts"]) == 3)
    return dict(update=n, **_campaign_counts(combined), boss3=boss3,
                areas={area: _campaign_counts(group) for area, group in rows.items()})


def _assessment(n, rows, *, full=False, combat=False, action=False, mixed=False, v10=False):
    if action:
        _require(isinstance(rows, dict) and rows.keys() == {"probe", "results"}, "Missing combat probe")
        behavior_probe.validate(rows["probe"])
        return dict(_assessment(n, rows["results"], full=full, combat=True, mixed=mixed, v10=v10),
                    probe=rows["probe"])
    if full:
        required = {"act1", "campaign"}
        rotating = mixed and v10 and isinstance(rows, dict) and "generalization" in rows
        if rotating:
            required.add("generalization")
        _require(isinstance(rows, dict) and rows.keys() == required, "Missing campaign panel")
        campaign = campaign_summary(n, rows["campaign"], combat=combat, mixed=mixed)
        valid = [case for case in rows["campaign"] if case["outcome"] != "invalid"]
        report = ppo_inventory.combine([ppo_inventory.summarize(valid)])
        result = dict(_assessment(n, rows["act1"]), campaign=campaign, _inventory=report)
        if rotating:
            result["generalization"] = generalization_summary(n, rows["generalization"])
        return result
    result = measurements._summary(dict(generation=n, network=0), rows)
    return dict(result, update=n)


def _digest(run, n, spec, data, payload):
    return sha256(_json([run, n, spec]).encode() + data.encode() + payload).digest()


def _create_tables(db):
    db.execute("CREATE TABLE IF NOT EXISTS learners "
               "(id INTEGER PRIMARY KEY, run INTEGER UNIQUE, n INTEGER, spec TEXT, state BLOB, digest BLOB)")
    db.execute("CREATE TABLE IF NOT EXISTS batches "
               "(run INTEGER, n INTEGER, record TEXT, actor BLOB, fingerprint BLOB, digest BLOB, "
               "assessment TEXT, assessment_digest BLOB, PRIMARY KEY(run,n))")
    db.execute("CREATE TABLE IF NOT EXISTS learner_archive "
               "(run INTEGER, n INTEGER, spec TEXT, state BLOB, digest BLOB, PRIMARY KEY(run,n))")


def _archive(db, run, n, spec):
    previous, checksum = db.execute("SELECT state,digest FROM learners WHERE run=? AND n=?", (run, n)).fetchone()
    _require(type(previous) is bytes and _digest(run, n, spec, "", previous) == checksum, "Invalid PPO state")
    saved = db.execute("INSERT INTO learner_archive(run,n,spec,state,digest) VALUES (?,?,?,?,?)",
                       (run, n, spec, previous, checksum))
    _require(saved.rowcount == 1, "Missing PPO archive")


class Checkpoints:
    """One active learner per run, full case evidence, periodic learners and frozen actors."""

    def __init__(self, directory):
        self.path = directory / "ppo-training.sqlite3"

    def _connect(self):
        _require(not self.path.is_symlink(), "Unexpected PPO database link")
        db = sqlite3.connect(self.path)
        db.execute("PRAGMA trusted_schema=OFF")
        return db

    def save(self, run, n, state, retry, cases, metrics, *, history=None, relic_bonus=False, pickups=0,
             upgrade=False, decisions=None, baseline=None, mixed=False, source=None,
             v9=False, slow=False, v10=False, weighted=False, focused=False, tactical=False,
             coverage=False, forecast=False, boss_replay=False, balanced_replay=False, pairs=None):
        action = isinstance(state.actor, act_policy.ActionPolicy)
        _require(isinstance(state.actor, act_policy.V10Policy) == v10, "Wrong V10 policy")
        _require(not action or state.turn is not None, "Missing PPO turn projection")
        _require((baseline is not None) == (action and upgrade), "Missing or unexpected V8 baseline")
        combat = isinstance(state.actor, act_policy.CombatPolicy)
        attention = isinstance(state.actor, act_policy.AttentionPolicy)
        context = isinstance(state.actor, act_policy.ContextPolicy)
        _require(type(upgrade) is bool and (not upgrade or (context and n > 1)), "Invalid PPO upgrade")
        _require((mixed or source is None) and not (mixed and (upgrade or relic_bonus)), "Invalid mixed PPO settings")
        _check_source(run, source)
        objective = dict(v9=v9, slow=slow, v10=v10, weighted=weighted, focused=focused, tactical=tactical,
                         coverage=coverage, forecast=forecast, boss_replay=boss_replay, balanced_replay=balanced_replay)
        counts = validate_batch(run, n, retry, cases, history=history, context=context, combat=combat, action=action,
                                mixed=mixed)
        extended = history is not None
        _require(type(relic_bonus) is bool and (extended or not relic_bonus)
                 and type(pickups) is int and 0 <= pickups <= metrics["decisions"], "Invalid PPO options")
        record = dict(campaign=CAMPAIGN_PIN, retries=retry, cases=cases, metrics=metrics,
                      plan=dict(extended=False))
        if extended:
            record["plan"] = dict(extended=True, relic_bonus=relic_bonus, pickups=pickups, **counts)
        if context:
            record["policy"] = act_policy.version(state.actor)
        if combat:
            record["decisions"] = decisions
        if baseline is not None:
            record["baseline"] = baseline
        if mixed:
            record.update(mixed=True, source=source, area_hosts=RETURNING_HOSTS)
        if v10:
            record["pairs"] = pairs
        stats = summary(n, retry, cases, metrics, record["plan"], attention=attention, context=context,
                        combat=combat, decisions=decisions, action=action, baseline=baseline, mixed=mixed,
                        source=source, pairs=pairs, **objective)
        spec = _spec(extended=extended, relic_bonus=relic_bonus, overflow=retry > RETRIES,
                     attention=attention, context=context, combat=combat, action=action,
                     mixed=mixed, source=source, **objective)
        raw = _json(record)
        payload = ppo.pack(state)
        actor = act_policy.pack(state.actor)
        fingerprint = sha256(actor).digest()
        frozen = actor if n % INTERVAL == 0 else None
        with closing(self._connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            _create_tables(db)
            data = (n, spec, payload, _digest(run, n, spec, "", payload), run)
            if n == 1:
                if source is not None:
                    _check_active_source(db, source, v10=v10, require_v10=boss_replay or balanced_replay)
                db.execute("INSERT INTO learners(n,spec,state,digest,run) VALUES (?,?,?,?,?)", data)
            else:
                previous = _saved_spec(db, run, n - 1)
                previous_version = act_policy.version(state.actor) - int(upgrade)
                formats = _specs(attention, previous_version >= act_policy.CONTEXT_VERSION,
                                 previous_version >= act_policy.COMBAT_VERSION,
                                 previous_version in _ACTION_POLICIES, mixed=mixed, source=source,
                                 area_hosts=json.loads(previous).get("area_hosts"),
                                 **objective)
                _require(previous in formats.values(), "Cannot change PPO model on resume")
                # The latest state is already durable. Archive it just before
                # replacement, including when advancing an older-format store.
                if (n - 1) % CAMPAIGN_INTERVAL == 0:
                    _archive(db, run, n - 1, previous)
                changed = db.execute("UPDATE learners SET n=?, spec=?, state=?, digest=? WHERE run=? AND n=? AND spec=?",
                                     (*data, n - 1, previous))
                _require(changed.rowcount == 1, "Stale PPO checkpoint")
            db.execute("INSERT INTO batches(run,n,record,actor,fingerprint,digest) VALUES (?,?,?,?,?,?)",
                       (run, n, raw, frozen, fingerprint, _digest(run, n, spec, raw, fingerprint)))
        return stats

    def assess(self, run, n, fingerprint, rows):
        _require(n % INTERVAL == 0, "Unexpected PPO assessment")
        with closing(self._connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            spec = _saved_spec(db, run, n)
            saved = json.loads(spec)
            full = "campaign_interval" in saved and n % CAMPAIGN_INTERVAL == 0
            stats = _assessment(n, rows, full=full, combat=saved["policy"] >= act_policy.COMBAT_VERSION,
                                action=saved["policy"] in _ACTION_POLICIES,
                                mixed=saved["schema"] in _MIXED_SCHEMAS, v10=saved["schema"] in _V10_SCHEMAS)
            # A pending panel can outlive an upgrade. Bind the actual evaluation
            # hosts to the report without rewriting the original collector spec.
            if saved["evaluation"] != ACT_PIN or (full and saved["campaign"] != CAMPAIGN_PIN):
                rows = dict(evaluation=ACT_PIN, campaign_host=CAMPAIGN_PIN if full else None, rows=rows)
            elif full and "area_hosts" in saved and saved["area_hosts"] != RETURNING_HOSTS:
                rows = dict(area_hosts=RETURNING_HOSTS, rows=rows)
            raw = _json(rows)
            changed = db.execute("UPDATE batches SET assessment=?, assessment_digest=? "
                                 "WHERE run=? AND n=? AND fingerprint=? AND assessment IS NULL",
                                 (raw, _digest(run, n, spec, raw, fingerprint), run, n, fingerprint))
            _require(changed.rowcount == 1, "Stale PPO assessment")
        return stats

    def load(self):
        if not self.path.exists() and not self.path.is_symlink():
            return 0, None, [], []
        with self._snapshot() as (_, learner):
            return learner

    def load_parent(self, source):
        """Read only the retained V10 actor named by the current learner's own provenance."""
        _check_source(None, source)
        _require(source and "via_run_id" in source, "Missing PPO parent selection")
        with self._reader() as db:
            return _check_active_source(db, source, v10=True)

    def parent_policy(self, run, update, source):
        """Detached archives and unretained warm starts have no selectable parent."""
        if not source or source["update"] % INTERVAL:
            return None
        parent = {k: source[k] for k in ("run_id", "update", "actor_sha256")}
        try:
            self.load_parent(dict(parent, via_run_id=run, via_update=update))
        except (ValueError, KeyError, TypeError, OSError, sqlite3.Error, OverflowError, RecursionError):
            return None
        return parent

    def load_actor(self, run_id=None, update=None):
        """Freeze one exact actor from the active run without opening the store for writing."""
        _require((run_id is None or type(run_id) is int and 0 < run_id < 2**52)
                 and (update is None or type(update) is int and 1 <= update <= LIMIT),
                 "Invalid PPO selection")
        with self._snapshot() as (db, learner):
            run, state, history, assessments = learner
            _require(run_id is None or run_id == run, "PPO run changed. Refresh Live Play.")
            n = len(history) if update is None else update
            if n == len(history):
                actor = state.actor
            else:
                _require(any(row["update"] == n for row in assessments), "PPO update is not retained")
                # The same read transaction verified this blob against its original batch.
                raw, = db.execute("SELECT actor FROM batches WHERE run=? AND n=?", (run, n)).fetchone()
                actor = act_policy.unpack(raw)
            expected = type(state.actor)
            if expected is act_policy.ActionPolicy and not history[n - 1].get("action"):
                expected = act_policy.CombatPolicy
            if expected is act_policy.CombatPolicy and not history[n - 1].get("combat"):
                expected = act_policy.ContextPolicy
            if expected is act_policy.ContextPolicy and not history[n - 1].get("context"):
                expected = act_policy.AttentionPolicy
            _require(type(actor) is expected, "Unexpected PPO actor")
            for weights in actor._parameters():
                weights.flags.writeable = False
            return run, n, actor

    @contextmanager
    def _reader(self):
        _require(self.path.is_file() and not self.path.is_symlink(), "Missing or linked PPO checkpoint")
        with closing(sqlite3.connect(self.path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
            db.execute("PRAGMA trusted_schema=OFF")
            db.execute("BEGIN")
            yield db

    @contextmanager
    def _snapshot(self):
        # An unfinished SQLite cursor can hold the file open on Windows
        # after a failed history check, even after closing its connection.
        with self._reader() as db, closing(db.cursor()) as records:
            row = db.execute("SELECT run,n,spec,state,digest FROM learners ORDER BY id DESC LIMIT 1").fetchone()
            _require(row is not None, "Missing PPO state")
            run, last, spec, payload, digest = row
            schedule(run, last, 0)
            v10 = type(payload) is bytes and payload.startswith(ppo._V10_TAG)
            action = v10 or (type(payload) is bytes and payload.startswith((ppo._ACTION_TAG, ppo._TURN_TAG)))
            combat = action or (type(payload) is bytes and payload.startswith(ppo._COMBAT_TAG))
            context = combat or (type(payload) is bytes and payload.startswith(ppo._CONTEXT_TAG))
            attention = context or (type(payload) is bytes and payload.startswith(ppo._ATTENTION_TAG))
            specs = _specs(attention)
            v6 = _specs(True, True) if context else specs
            v7 = _specs(True, True, True) if combat else v6
            saved = json.loads(spec, object_pairs_hook=unique_fields)
            _require(isinstance(saved, dict), "Invalid PPO state")
            objective = _objective(saved.get("schema"))
            _require(v10 == objective["v10"], "Inconsistent V10 format")
            mixed = saved.get("schema") in _MIXED_SCHEMAS
            source = saved.get("source")
            _check_source(run, source)
            current = _specs(True, True, True, True, mixed=mixed, source=source, **objective) if action else v7
            # Records are signed with the builds used at collection. Older mixed
            # learners can advance to the current hosts, never the reverse.
            hosts = (PRE_RECOVERY_HOSTS, PRE_TRIAL_HOSTS, THORNS_HOSTS, OPENING_HOSTS, RETURNING_HOSTS)
            formats_by_host = [None] * (len(hosts) - 1) + [current]
            if mixed:
                first = 0 if saved["schema"] == MIXED_SCHEMA else 1
                if objective["boss_replay"] or objective["balanced_replay"]:
                    first = len(hosts) - 1
                elif objective["forecast"]:
                    first = 3
                elif objective["tactical"] or objective["coverage"]:
                    first = 2
                for i in range(first, len(hosts) - 1):
                    formats_by_host[i] = _specs(True, True, True, True, mixed=True, source=source,
                                                area_hosts=hosts[i], **objective)
            _require(any(formats and spec in formats.values() for formats in formats_by_host)
                     and digest == _digest(run, last, spec, "", payload), "Invalid PPO state")
            state = ppo.unpack(payload)
            if action:
                _require((state.turn is not None) == (saved["learning"] in (ppo.TURN_VERSION, ppo.V10_VERSION)),
                         "Inconsistent PPO turn projection")
            history, assessments = [], []
            records.execute("SELECT n,record,actor,fingerprint,digest,assessment,assessment_digest "
                            "FROM batches WHERE run=? ORDER BY n", (run,))
            # The original host (index zero) is the sole format without a host marker.
            previous = 0
            last_policy = None
            host_index = 0
            for n, raw, frozen, fingerprint, checksum, report, check in records:
                record = json.loads(raw, object_pairs_hook=unique_fields)
                _require(isinstance(record, dict) and ("campaign" not in record or
                         record["campaign"] in CAMPAIGN_HOSTS[1:]), "Unknown PPO campaign host")
                index = CAMPAIGN_HOSTS.index(record["campaign"], 1) if "campaign" in record else 0
                _require(index >= previous, "PPO campaign host went backwards")
                previous = index
                detailed = "policy" in record
                default = act_policy.ATTENTION_VERSION if attention else act_policy.MENU_VERSION
                version = record.get("policy", default)
                immediate = version in _ACTION_POLICIES
                _require((version == act_policy.V10_VERSION) == v10 and ("pairs" in record) == v10,
                         "Inconsistent V10 history")
                if mixed:
                    _check_source(run, record.get("source"))
                    _require(immediate and record.get("mixed") is True and "source" in record
                             and record["source"] == source, "Invalid mixed PPO history")
                    _require("area_hosts" not in record or record["area_hosts"] in hosts[1:],
                             "Unexpected mixed PPO hosts")
                    position = hosts.index(record.get("area_hosts", PRE_RECOVERY_HOSTS))
                    _require(position >= host_index and formats_by_host[position], "Mixed PPO hosts went backwards")
                    host_index = position
                else:
                    _require(not {"mixed", "source", "area_hosts"}.intersection(record), "Unexpected mixed PPO history")
                has_combat = immediate or version == act_policy.COMBAT_VERSION
                _require(type(version) is int and (not detailed or version in
                         (act_policy.CONTEXT_VERSION, act_policy.COMBAT_VERSION, *_ACTION_POLICIES))
                         and version <= act_policy.version(state.actor)
                         and ("decisions" in record) == has_combat
                         and ("baseline" in record) == (immediate and last_policy == act_policy.COMBAT_VERSION)
                         and ("baseline" not in record or record["baseline"] is not None)
                         and (last_policy is None or version in (last_policy, last_policy + 1)),
                         "Invalid PPO model transition")
                last_policy = version
                plan = record.get("plan")
                if "plan" in record and not (isinstance(plan, dict) and plan.keys() == {"extended"}
                                             and plan["extended"] is False):
                    _require(isinstance(plan, dict)
                             and plan.keys() == {"extended", "relic_bonus", "pickups", "curriculum", "replacements"}
                             and plan["extended"] is True and type(plan["relic_bonus"]) is bool
                             and type(plan["pickups"]) is int and 0 <= plan["pickups"] <= record["metrics"]["decisions"]
                             and type(plan["curriculum"]) is type(plan["replacements"]) is int,
                             "Invalid expanded PPO plan")
                extended = plan is not None and plan["extended"]
                retry = record["retries"]
                _require(type(retry) is int, "Invalid PPO retry count")
                formats = current if immediate else v7 if has_combat else v6 if detailed else specs
                if mixed:
                    formats = formats_by_host[host_index]
                batch_spec = formats.get((CAMPAIGN_HOSTS[index], extended, extended and plan["relic_bonus"],
                                          retry > RETRIES))
                _require(batch_spec is not None, "Invalid expanded PPO host")
                _require(n == len(history) + 1 and checksum == _digest(run, n, batch_spec, raw, fingerprint)
                         and (frozen is not None) == (n % INTERVAL == 0)
                         and (frozen is None or sha256(frozen).digest() == fingerprint),
                         "Invalid PPO history")
                cases = record["cases"]
                counts = validate_batch(run, n, retry, cases, history=history if extended else None,
                                        context=detailed, combat=has_combat, action=immediate, mixed=mixed)
                if extended:
                    _require(counts.items() <= plan.items(), "Mismatched PPO curriculum counts")
                history.append(summary(n, retry, cases, record["metrics"], plan, attention=attention, context=detailed,
                                       combat=has_combat, decisions=record.get("decisions"), action=immediate,
                                       baseline=record.get("baseline"), mixed=mixed, source=source,
                                       pairs=record.get("pairs"), **objective))
                if n == last:
                    _require(batch_spec == spec and sha256(act_policy.pack(state.actor)).digest() == fingerprint,
                             "Changed PPO actor or host")
                if report is not None:
                    _require(frozen is not None and check == _digest(run, n, batch_spec, report, fingerprint),
                             "Invalid PPO assessment")
                    full = extended and n % CAMPAIGN_INTERVAL == 0
                    rows = json.loads(report, object_pairs_hook=unique_fields)
                    if isinstance(rows, dict) and "area_hosts" in rows:
                        _require(mixed and full and rows.keys() == {"area_hosts", "rows"}
                                 and rows["area_hosts"] in hosts[host_index + 1:], "Invalid mixed assessment hosts")
                        host_index = hosts.index(rows["area_hosts"])
                        rows = rows["rows"]
                    if isinstance(rows, dict) and "evaluation" in rows:
                        _require(rows.keys() == {"evaluation", "campaign_host", "rows"}
                                 and any(index < CAMPAIGN_HOSTS.index(host) and rows["evaluation"] == evaluator
                                         and rows["campaign_host"] == (host if full else None)
                                         for host, evaluator in _EVALUATORS.items()),
                                 "Invalid resumed assessment host")
                        rows = rows["rows"]
                    assessments.append(_assessment(n, rows, full=full, combat=has_combat, action=immediate,
                                                   mixed=mixed, v10=v10))
                else:
                    _require(check is None and (n == last or frozen is None), "Missing PPO assessment")
            _require(len(history) == last, "Incomplete PPO history")
            yield db, (run, state, history, assessments)
