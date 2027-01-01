"""Evaluate frozen champions and validate complete campaign training results."""

import argparse
from contextlib import contextmanager
from hashlib import sha256
import json
from pathlib import Path

from src import act_worker, benchmark_worker
from src.frozen_champion import load_champion
from src.training import act_policy, campaign_metrics, trial_event
from src.training.act_one import _require
from src.training.act_reward import fitness
from tests.check_divine_catalog import RUNS
from tests.check_linked_build import verify_sources


@contextmanager
def prepared(root):
    with act_worker._read_lease(root), benchmark_worker.prepared(root, act=True, campaign=True) as runtime:
        yield runtime


def _play_campaign(call, request, *, ppo=False, ppo_eval=False, independent=False, **options):
    from tests.check_act_pilot import play

    def campaign(*args, **kwargs):
        return play(*args, **kwargs, campaign=True, limit=act_worker.CAMPAIGN_STEPS, track=True, **options)

    return act_worker._trial(campaign, call, request, campaign=True, ppo=ppo, ppo_eval=ppo_eval,
                             independent=independent)


def frozen_request(call, request):
    return _play_campaign(call, request)


def paired_request(call, request, *, timings=None):
    """Two complete native runs on one mixed training lane, one decision changed."""
    from src.training import counterfactual as cf, rollout
    act_worker.validate_mixed_request(request)
    _require(request[5] in cf.VERSIONS, "Expected paired training request")
    trial = [*request[:5], request[-1]]
    fork = cf.Intervention(request[1], request[5])

    def play_branch(exchange, trial):
        from .ppo_profile import timed
        recorder = rollout.Recorder(outcomes=True, long_term=True, combat=True, action=True)
        result, digest = _play_campaign(exchange, trial, ppo=True, recorder=recorder, intervention=fork)
        case = training_case(result)
        act_worker.validate_case(case, ppo=True, action=True)
        with timed("packet"):
            return case, digest, recorder.pack(case, digest)

    def collect():
        if timings is None:
            return play_branch(call, trial)
        result, metrics = _profile_game(play_branch, call, trial)
        timings.append(metrics)
        return result

    base = collect()
    if fork.original is None:
        return (*base, [])
    try:
        other, digest, packet = collect()
    except (RuntimeError, ValueError) as exc:
        # Keep the verified base when the second native trial failed. The
        # caller must close the lane before scheduling another campaign.
        raise IncompleteBranch(base) from exc
    _require(fork.changed and digest == base[1], "Missing counterfactual intervention")
    trace = fork.original[0]
    return (*base, [other, packet, trace, cf.binding(base[0], other, digest, trace, version=request[5])])


class IncompleteBranch(RuntimeError):
    """An invalid alternative cannot invalidate the already completed control."""


def _profile_game(play, call, request):
    from .ppo_profile import collect, timed

    def exchange(*args):
        with timed("simulation"):
            return call(*args)

    with collect() as timing:
        result = play(exchange, request)
    return result, dict(timing)


def profiled_request(call, request):
    """Add parallel diagnostics outside the signed case and compressed evidence."""
    result, metrics = _profile_game(training_request, call, request)
    return *result, metrics


def training_request(call, request):
    if len(request) == 7:
        from src.training import rollout
        from src.training.reinforce import Gradient

        trial = [*request[:5], request[-1]]
        if request[5] in (act_worker.PPO_EVAL, act_worker.PPO_TEST):
            result, digest = _play_campaign(call, trial, ppo_eval=True, independent=request[5] == act_worker.PPO_TEST)
            return training_case(result), digest
        if request[5] == rollout.VERSION:
            action = request[3] in (act_policy.ACTION_VERSION, act_policy.V10_VERSION)
            combat = action or request[3] == act_policy.COMBAT_VERSION
            context = combat or request[3] == act_policy.CONTEXT_VERSION
            recorder = rollout.Recorder(outcomes=context or request[3] == act_policy.ATTENTION_VERSION,
                                        long_term=context, combat=combat, action=action)
            result, digest = _play_campaign(call, trial, ppo=True, recorder=recorder)
            case = training_case(result)
            from .ppo_profile import timed
            with timed("packet"):
                return case, digest, recorder.pack(case, digest)
        _require(request[5] == act_worker.PRACTICE and request[3] == act_policy.MENU_VERSION,
                 "Invalid campaign practice request")
        gradient = Gradient()
        result, digest = _play_campaign(call, trial, gradient=gradient)
        case = training_case(result)
        return case, digest, act_worker.pack_gradient(case, digest, gradient)
    result, digest = frozen_request(call, request)
    return training_case(result), digest


def training_case(result):
    """Preserve compact summaries for the dashboard and score every finished act once."""
    acts = result["acts"]
    last = acts[-1]
    score = sum(fitness(dict(route=a["route"], points=a["kills"], elites=a["elites"],
                             outcome="boss_clear" if a["cleared"] else result["outcome"],
                             damage_bonus=a["damage_bonus"])) for a in acts)
    return dict(result, fitness=score, opening=acts[0]["opening"], boss=last["boss"], route=last["route"],
                clears=sum(a["cleared"] for a in acts), points=sum(a["kills"] for a in acts),
                fights=sum(a["fights"] for a in acts), elites=sum(a["elites"] for a in acts),
                damage_bonus=last["damage_bonus"])


def validate_training(case, *, ppo=False, ppo_eval=False, independent=False, action=False):
    fields = {"acts", "boss", "clears", "damage_bonus", "deck", "draw", "elites", "fights",
              "fitness", "hp", "max_hp", "network", "opening", "outcome", "points",
              "relics", "route", "seed", "steps", "trace_sha256"}
    stage_fields = {"act", "ancient", "boss", "cleared", "damage_bonus", "elites", "fights",
                    "hp", "kills", "opening", "route", "steps", "trace_sha256"}
    abandoned = isinstance(case, dict) and case.get("outcome") == "abandoned"
    if abandoned:
        fields.add("abandonment")
    _require(isinstance(case, dict) and case.keys() in (fields, fields | {"metrics"}) and
             all(type(case[k]) is int for k in ("clears", "damage_bonus", "elites", "fights",
                                                 "fitness", "hp", "points", "steps")),
             "Invalid campaign fields")
    # Segment counters are cumulative. The host budgets the entire campaign,
    # so a long act may use more than a third of the available steps.
    _require(0 < case["steps"] <= act_worker.CAMPAIGN_STEPS, "Exceeded campaign step budget")
    acts = case["acts"]
    _require(isinstance(acts, list) and 1 <= len(acts) <= 3 and
             all(isinstance(a, dict) and a.keys() == stage_fields and
                 type(a["act"]) is int and type(a["steps"]) is int for a in acts),
             "Invalid campaign stages")
    won = case["outcome"] == "victory"
    _require((case["outcome"] in ("death", "victory") or abandoned and (ppo or ppo_eval))
             and (not won or len(acts) == 3)
             and acts[0]["ancient"] == "NEOW" and acts[-1]["hp"] == case["hp"]
             and acts[-1]["trace_sha256"] == case["trace_sha256"]
             and acts[-1]["steps"] == case["steps"], "Invalid campaign ending")
    prior = 0
    for index, a in enumerate(acts, 1):
        _require(a["act"] == index and a["cleared"] is (index < len(acts) or won)
                 and act_worker._model_id(a["ancient"]), "Out of order campaign")
        # Reuse the single-act evidence checks. Earlier acts may have a different max HP.
        stage = {key: case[key] for key in ("seed", "network", "draw", "deck", "relics")}
        stage.update(route=a["route"], boss=a["boss"], opening=a["opening"], fights=a["fights"],
                     steps=a["steps"] - prior, trace_sha256=a["trace_sha256"], hp=a["hp"],
                     max_hp=case["max_hp"] if index == len(acts) else a["hp"],
                     outcome="boss_clear" if a["cleared"] else case["outcome"], points=a["kills"],
                     elites=a["elites"], damage_bonus=a["damage_bonus"])
        stage["fitness"] = fitness(stage)
        act_worker.validate_case(stage, stage_number=index, campaign_stage=True, ppo=ppo, ppo_eval=ppo_eval,
                                 independent=independent, action=action)
        prior = a["steps"]
    _require(case == training_case(case), "Campaign totals do not match")
    if abandoned:
        trial_event.validate_abandonment(case)
    if "metrics" in case:
        campaign_metrics.validate(case["metrics"], acts)


def evaluate(runtime, model, info, seed, draw):
    root, directory, digest = runtime
    verify_sources(directory, act=True, campaign=True)
    _require(benchmark_worker._host_digest(directory) == digest, "Campaign host changed")
    data = act_worker.pack_policy(model)
    fingerprint = sha256(data).hexdigest()
    network = info["network"]
    with benchmark_worker._lane(root, directory, act=True, campaign=True) as send:
        result, after = send([seed, draw, network, act_policy.version(model), fingerprint, data])
    _require(fingerprint == after and (result["seed"], result["draw"], result["network"])
             == (seed, draw, network), "Wrong frozen policy or trial")
    acts = result["acts"]
    _require(1 <= len(acts) <= 3 and [a["act"] for a in acts] == list(range(1, len(acts) + 1))
             and all(a["cleared"] is True for a in acts[:-1])
             and acts[-1]["trace_sha256"] == result["trace_sha256"], "Invalid campaign history")
    won = result["outcome"] == "victory"
    _require(result["outcome"] in ("victory", "death") and acts[-1]["cleared"] is won
             and (not won or len(acts) == 3) and (result["hp"] > 0) is won, "Invalid campaign result")
    for case in info["cases"]:
        if (seed, draw) == (case["seed"], case["draw"]):
            if "acts" in case:
                replay = training_case(result)
                if "metrics" not in case:
                    replay.pop("metrics", None)
                elif "bosses" not in case["metrics"] and "metrics" in replay:
                    # Historical trials predate boss-entry observations.
                    replay["metrics"] = {k: v for k, v in replay["metrics"].items() if k != "bosses"}
                elif (len(saved := case["metrics"].get("bosses", ())) == 3 and "phases" not in saved[2]
                      and len(rows := replay.get("metrics", {}).get("bosses", ())) == 3 and "phases" in rows[2]):
                    # Older Test Subject visits lack the down/revive diagnostic.
                    last = {k: v for k, v in rows[2].items() if k != "phases"}
                    replay["metrics"] = dict(replay["metrics"], bosses=[*rows[:2], last])
                _require(replay == case, "Saved campaign did not match")
            else:
                _require(acts[0]["trace_sha256"] == case["trace_sha256"], "Saved Act 1 trace did not match")
    return dict(result, generation=info["generation"], policy_sha256=fingerprint)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--isolated-simulator", type=Path, required=True)
    parser.add_argument("--history", type=Path, default=RUNS / "simulator-dashboard")
    parser.add_argument("--generation", type=int)
    parser.add_argument("--seeds", nargs="+", choices=act_worker.TRAINING_POOL)
    parser.add_argument("--draw", type=int, help="override the recorded action draw")
    parser.add_argument("--repeat", action="store_true")
    args = parser.parse_args()
    model, info = load_champion(args.history, args.generation)
    draw = info["cases"][0]["draw"] if args.draw is None else args.draw
    if not 0 <= draw < 2**32:
        parser.error("Expected an unsigned 32-bit draw")
    with prepared(args.isolated_simulator) as runtime:
        for seed in args.seeds or [case["seed"] for case in info["cases"]]:
            result = evaluate(runtime, model, info, seed, draw)
            if args.repeat:
                _require(result == evaluate(runtime, model, info, seed, draw), "Campaign replay diverged")
            print(json.dumps(result, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
