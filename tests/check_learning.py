"""Opt-in matched PPO experiments. No dashboard saves or evaluation-driven updates."""

import argparse
from collections import Counter
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
from threading import Event
from time import perf_counter

import numpy as np

from src import act_worker, ppo_checkpoint as store, ppo_evaluation
from src.training import act_policy, attention, counterfactual as cf, ppo
from src.training.act_one import _require
from tests.check_divine_catalog import RUNS
from tests.check_linked_build import RETURNING_HOSTS


def _write(file, **data):
    print(json.dumps(data, allow_nan=False), file=file, flush=True)


def _save(folder, label, state):
    payload = ppo.pack(state)
    _require(ppo.pack(ppo.unpack(payload)) == payload, "Learner reload failed")
    with (folder / (label + ".bin")).open("xb") as file:
        file.write(payload)
    return sha256(payload).hexdigest()


def _load(folder, label, expected):
    raw = (folder / f"{label}.bin").read_bytes()
    _require(sha256(raw).hexdigest() == expected, "Changed experiment state")
    return ppo.unpack(raw)


def comparison_modes(rate_only):
    return ("control", "rate") if rate_only else ("control", "rate", "outcomes", "branches")


def _evaluate(args):
    actors = {}
    modes = ("prompts",) if args.mode == "evaluate-prompts" else comparison_modes(args.rate_only)
    for mode in modes:
        folder = args.folder / mode
        info, *rows = [json.loads(line) for line in (folder / "results.jsonl").read_text().splitlines()]
        if not actors:
            source = info["source"]
            initial = _load(folder, "initial", source)
            if args.mode != "evaluate-prompts":
                actors["source"] = initial.actor
        _require(info["source"] == source and info["mode"] == mode and info["run"] == args.run_id
                 and info["backend"] == args.backend and info["updates"] == args.updates
                 and [r["update"] for r in rows] == list(range(1, args.updates + 1)),
                 "Unmatched or incomplete learning arm")
        actors[mode] = _load(folder, args.updates, rows[-1]["checkpoint"]).actor
    for area in act_worker.MIXED_AREAS:
        with act_worker.prepared(args.isolated_simulator, campaign=True, returning_area=area) as lanes:
            for name, actor in actors.items():
                cases = []
                for group in act_worker.PPO_GROUP_IDS:
                    cases.extend(act_worker.run_ppo_holdout(
                        lanes, actor, act_worker.PPO_GROUP_DRAW, lambda *_: None, Event(),
                        independent=True, group=group, per_group=50))
                summary = ppo_evaluation._summary(cases)
                with (args.folder / f"{area}-{name}.json").open("x") as output:
                    _write(output, area=area, host=RETURNING_HOSTS[area], mode=name,
                           actor=sha256(act_policy.pack(actor)).hexdigest(), cases=cases)
                print(area, name, summary["valid"], [a["cleared"] for a in summary["acts"]], flush=True)


def _verify(args, state):
    """Check that enabling a fork never changes a sampled control trial."""
    count = cf.PROMPTS_PER_AREA
    schedule = store.schedule(args.run_id, 1, 0, history=[], action=True, mixed=True)[:count * 2]
    version = cf.PROMPTS if args.mode == "verify-prompts" else cf.VERSION
    with act_worker.prepared_mixed(args.isolated_simulator) as lanes:
        def collect(pairs):
            rows = act_worker.run_rollouts(lanes, state.actor, schedule, lambda *_: None, Event(),
                                           critic=state.critic, pairs_per_area=pairs, pair_version=version)
            _require(not any(path.failed_alternative for _, path in rows), "Unverified alternative during replay")
            return [case for case, _ in rows], [path.contrast for _, path in rows if path.contrast]
        first = collect(count)
        control = collect(0)
        repeat = collect(count)
        _require(first == repeat and first[1] and first[0] == control[0] and not control[1],
                 "Missing pairs or changed native replay")
        print("Verified", len(control[0]), "controls,", len(first[1]), "paired interventions",
              dict(Counter(p.kind for p in first[1])))


def _reset_variants(state, paths):
    """Same on-policy decisions, different optimizer or value initialization."""
    yield "continue", state, paths
    fresh = ppo.upgrade_turn(ppo.initialize(state.actor))
    yield "adam_reset", replace(fresh, critic=state.critic, turn=state.turn), paths
    # A zero value head predicts zero for every original observation. Reuse
    # the verified encoder output but recompute GAE and targets from scratch.
    zero = [replace(path, critic=fresh.critic.copy(), samples=[replace(s, value=0.) for s in path.samples])
            for path in paths]
    yield "warm", fresh, zero


def _drift(state, paths):
    samples = [s for path in paths for s in path.samples]
    total = changes = 0
    for i in range(0, len(samples), ppo.MINIBATCH):
        batch = attention.Batch(state, samples[i:i + ppo.MINIBATCH])
        a, b = batch.old, batch.probs
        total += np.abs(a - b).sum() / 2
        # A tied action can swap rank from collector/learner roundoff alone.
        best_a = a >= a.max(axis=1, keepdims=True) - 1e-12
        best_b = b >= b.max(axis=1, keepdims=True) - 1e-12
        changes += np.count_nonzero(~(best_a & best_b).any(axis=1))
    return dict(mean_tv=float(total / len(samples)), top_change=float(changes / len(samples)))


def _reset_check(args):
    """Compare a single next update at each independently retained control state."""
    folder = args.folder / "control"
    info, *records = [json.loads(line) for line in (folder / "results.jsonl").read_text().splitlines()]
    run = info["run"]
    _require(args.backend == info["backend"] and len(records) == info["updates"] == 100,
             "Need a completed 100-update control")
    with act_worker.prepared_mixed(args.isolated_simulator) as lanes:
        stop = Event()
        for n in (25, 50, 75):
            state = _load(folder, n, records[n - 1]["checkpoint"])
            original = records[n]["cases"]
            pairs = [(row[0], row[1]) for row in original]
            rows = act_worker.run_rollouts(lanes, state.actor, pairs, lambda *_: None, stop, critic=state.critic)
            cases, paths = zip(*rows, strict=True)
            _require([c["trace_sha256"] for c in cases] == [row[2] for row in original], "Control replay changed")
            models = {"before": state}
            for name, source, evidence in _reset_variants(state, paths):
                models[name], _ = ppo.update(source, evidence, [run, n + 1], stop, extended=True,
                                              backend=args.backend)
            for name, model in models.items():
                panel = act_worker.run_ppo_holdout(lanes, model.actor, store.CAMPAIGN_DRAW, lambda *_: None, stop)
                summary = ppo_evaluation._summary(panel)
                print(json.dumps(dict(update=n, mode=name, **_drift(model, paths), valid=summary["valid"],
                                      clears=[a["cleared"] for a in summary["acts"]])), flush=True)


def _prediction_error(model, paths, *, conditioned):
    """Compare the first seven heads on the same decisions and observed labels."""
    samples = [sample for path in paths for sample in path.samples]
    labels = np.array([y[:7] for path in paths for y in path.outcomes])
    # Batch recomputes the learned embeddings with this model's tables.
    logits = np.vstack([attention.Batch(model, samples[i:i + ppo.MINIBATCH], v9=conditioned).outcomes[:, :7]
                        for i in range(0, len(samples), ppo.MINIBATCH)])
    probs = np.exp(-np.logaddexp(0., -logits))
    mask = labels != -1
    errors = np.where(mask, (probs - labels)**2, 0.)
    keys = ("fight", "act", "win", "hp", "boss", "five_rooms", "progress")
    return {key: float(err.sum() / m.sum()) if m.any() else None
            for key, err, m in zip(keys, errors.T, mask.T, strict=True)}


def _predictions(args):
    """Freeze all learners and compare predictions on a reference policy's campaigns."""
    learners = {}
    used = set()
    for mode in comparison_modes(args.rate_only):
        folder = args.folder / mode
        info, *rows = [json.loads(line) for line in (folder / "results.jsonl").read_text().splitlines()]
        if not learners:
            reference = _load(folder, "initial", info["source"])
            source = info["source"]
        _require(source == info["source"] and info["mode"] == mode and len(rows) == args.updates,
                 "Unmatched prediction experiment")
        learners[mode] = _load(folder, args.updates, rows[-1]["checkpoint"])
        used.update(c[0] for row in rows for c in row["cases"])
    maps = sorted(set(act_worker.ACTION_POOL) - used, key=lambda seed: sha256(seed.encode()).digest())
    _require(len(maps) >= 320, "Insufficient unused training maps")
    trials = [(seed, 60000000 + i) for i, seed in enumerate(maps[:320])]
    with act_worker.prepared_mixed(args.isolated_simulator) as lanes:
        rows = act_worker.run_rollouts(lanes, reference.actor, trials[:40], lambda *_: None, Event(),
                                       reserves=[trials[i:i+40] for i in range(40, 320, 40)], critic=reference.critic)
    paths = [p for _, p in rows]
    for mode, learner in learners.items():
        print(json.dumps(dict(mode=mode, games=len(paths), decisions=sum(map(len, paths)),
                              mse=_prediction_error(learner, paths, conditioned=mode == "outcomes"))))


def _run(args, folder, state, *, replay=None, update=ppo.update):
    run = args.run_id
    cancel = Event()
    start = perf_counter()
    with act_worker.prepared_mixed(args.isolated_simulator) as lanes:
        with (folder / "results.jsonl").open("x") as log:
            _write(log, mode=args.mode, run=run, updates=args.updates, setup=perf_counter() - start,
                   source=_save(folder, "initial", state), backend=args.backend)
            history = []
            for n in range(1, args.updates + 1):
                begin = perf_counter()
                options = dict(history=history, context=True, combat=True, action=True, mixed=True)
                batches = [store.schedule(run, n, i, **options) for i in range(act_worker.PPO_RESERVES + 1)]
                paired = {"branches": 4, "prompts": cf.PROMPTS_PER_AREA}.get(args.mode, 0)
                version = cf.PROMPTS if args.mode == "prompts" else cf.VERSION
                if replay is not None:
                    paired, version = replay
                rows = act_worker.run_rollouts(lanes, state.actor, batches[0], lambda *_: None, cancel,
                                               reserves=batches[1:], critic=state.critic,
                                               pairs_per_area=paired, pair_version=version)
                cases, paths = zip(*rows, strict=True)
                depths = {draw: i for i, batch in enumerate(batches) for _, draw in batch}
                depth = max(depths[c["draw"]] for c in cases)
                plan = store.validate_batch(run, n, depth, cases, **options)
                choices = Counter()
                for path, case in zip(paths, cases, strict=True):
                    _require(0 < len(path) <= case["steps"] and sum(path.rewards) == case["fitness"],
                             "Incomplete training evidence")
                    choices.update(path.diagnostics)
                pairs = [dict(slot=i, **vars(path.contrast)) for i, path in enumerate(paths)
                         if path.contrast is not None]
                reached = len(pairs) + sum(p.failed_alternative for p in paths)
                collected = perf_counter()
                extras = {}
                if replay is None and args.mode != "control":
                    extras["experiment"] = args.mode
                state, stats = update(state, paths, [run, n], cancel, extended=True,
                                      backend=args.backend, **extras)
                learned = perf_counter()
                history.append({})  # Uniform mixed draws use the position only.
                checkpoint = _save(folder, str(n), state) if n % 25 == 0 or n == args.updates else None
                _write(log, update=n, checkpoint=checkpoint, choices=choices, metrics=stats, reached=reached,
                       rollout_s=collected - begin, learn_s=learned - collected, seconds=perf_counter() - begin,
                       replacements=plan["replacements"], pairs=pairs, cases=[
                           [c["seed"], c["draw"], c["trace_sha256"], c["fitness"],
                            sum(a["cleared"] for a in c["acts"]), c["steps"]] for c in cases])
                if n == 1 or n % 5 == 0 or n == args.updates:
                    print(args.mode, n, round(learned - start, 2), "s", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--isolated-simulator", type=Path, required=True)
    parser.add_argument("--folder", type=Path, required=True)
    parser.add_argument("--mode", choices=["control", "rate", "outcomes", "branches", "evaluate", "verify", "reset",
                                           "predictions", "prompts", "verify-prompts", "evaluate-prompts"],
                        required=True)
    parser.add_argument("--history", type=Path)
    parser.add_argument("--update", type=int, default=500)
    parser.add_argument("--run-id", type=int, default=1976002)
    parser.add_argument("--updates", type=int, default=100)
    parser.add_argument("--backend", choices=["cuda", "numpy"], default="numpy")
    parser.add_argument("--rate-only", action="store_true", help="Compare only control and rate with the source")
    args = parser.parse_args()
    if args.rate_only and args.mode not in ("evaluate", "predictions"):
        parser.error("--rate-only applies to evaluate and predictions")
    _require(args.folder.resolve().is_relative_to(RUNS.resolve()) and 1 <= args.updates <= 100,
             "Use an isolated runs directory and 1 to 100 updates")
    if args.mode in ("evaluate", "evaluate-prompts"):
        return _evaluate(args)
    if args.mode == "reset":
        return _reset_check(args)
    if args.mode == "predictions":
        return _predictions(args)
    folder = args.folder / args.mode
    if args.mode == "control":
        _require(args.history is not None, "Supply a read-only source with --history")
        _, _, actor = store.Checkpoints(args.history).load_actor(update=args.update)
        _require(type(actor) is act_policy.ActionPolicy, "Need a V8 actor")
        state = ppo.upgrade_turn(ppo.initialize(actor))
    else:
        control = args.folder / "control"
        with (control / "results.jsonl").open() as log:
            info = json.loads(next(log))
        _require(info["run"] == args.run_id and info["updates"] == args.updates
                 and info["backend"] == args.backend, "Unmatched experiment")
        state = _load(control, "initial", info["source"])
    if args.mode in ("verify", "verify-prompts"):
        return _verify(args, state)
    folder.mkdir(parents=True)
    _run(args, folder, state)


if __name__ == "__main__":
    main()
