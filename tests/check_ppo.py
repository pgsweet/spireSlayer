"""Disposable PPO pilot, matched comparison or frozen replay on restricted campaign workers."""

import argparse
from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path
import sqlite3
from statistics import median
from tempfile import TemporaryDirectory
from threading import Event
from time import perf_counter

from src import act_worker, holdout, ppo_checkpoint as store
from src.dashboard import Runs
from src.ppo_training import PPOTraining
from src.training import act_policy, ppo
from src.training.act_one import _require
from tests import check_hybrid
from tests.check_curriculum import HOLDOUT_DRAW, _paired
from tests.check_divine_catalog import RUNS


def replay(root, run, directory, draws, *, extended=None):
    """Reproduce selected failures from the next batch without training or saving."""
    _require(1 <= len(draws) <= store.GAMES and all(type(d) is int for d in draws)
             and len(set(draws)) == len(draws), "Expected distinct PPO draws")
    path = store.Checkpoints(directory).path
    _require(path.is_file() and not path.is_symlink(), "Missing PPO checkpoint")
    with TemporaryDirectory(dir=RUNS) as temp:
        copy = store.Checkpoints(Path(temp))
        with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as source, \
                closing(sqlite3.connect(copy.path)) as target:
            source.backup(target)
        saved, state, history, _ = copy.load()
    _require(run == saved and state is not None, "Wrong PPO run")
    _require(not history[-1].get("mixed"), "Single-host draw replay requires an original PPO run")
    n = len(history) + 1
    if extended is None:
        extended = history[-1].get("extended", False)
    retries = act_worker.PPO_RESERVES if extended else store.RETRIES
    seeds = {draw: seed for retry in range(retries + 1)
             for seed, draw in store.schedule(run, n, retry, history=history if extended else None,
                                               context=isinstance(state.actor, act_policy.ContextPolicy),
                                               combat=isinstance(state.actor, act_policy.CombatPolicy),
                                               action=isinstance(state.actor, act_policy.ActionPolicy))}
    _require(all(d in seeds for d in draws), "Draw outside next PPO update")
    pairs = [(seeds[d], d) for d in draws]
    with act_worker.prepared(root, campaign=True) as lanes:
        def collect():
            return act_worker.run_rollouts(lanes, state.actor, pairs, lambda *_: None, Event())

        first = collect()
        _require(len(first) == len(pairs) and first == collect(), "Changed PPO replay on worker reuse")
    cases = [{k: row[k] for k in ("seed", "draw", "outcome", "steps", "trace_sha256")} for row, _ in first]
    return dict(run_id=run, update=n, cases=cases)


def compare_bonus(root, run, directory, updates):
    """Branch twice from the same learner. Never save either arm to the source."""
    _require(1 <= updates <= 25, "Expected 1 to 25 comparison updates")
    path = store.Checkpoints(directory).path
    _require(path.is_file() and not path.is_symlink(), "Missing PPO checkpoint")
    with TemporaryDirectory(dir=RUNS) as temp:
        arms = {}
        with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as source:
            source.execute("BEGIN")
            for name in ("outcomes", "bonus"):
                folder = Path(temp) / name
                folder.mkdir()
                with closing(sqlite3.connect(store.Checkpoints(folder).path)) as db:
                    source.backup(db)
                job = PPOTraining(Runs(folder), (root,))
                _require(not job.mixed, "Mixed training excludes the relic bonus")
                _require(job.run_id == run and job.state and not job._due()
                         and job.update + updates <= store.LIMIT, "Expected a complete resumable PPO update")
                job.extended, job.relic_bonus = True, name == "bonus"
                arms[name] = job
        start = arms["outcomes"].update
        report = {}
        with act_worker.prepared(root, campaign=True) as lanes:
            for name, job in arms.items():
                times = []
                for i in range(updates):
                    before = perf_counter()
                    job._batch(lanes)
                    times.append(perf_counter() - before)
                    if job._due():
                        with act_worker.prepared(root) as panel:
                            job._assess(panel, lanes)
                _require(ppo.pack(job.state) == ppo.pack(job.store.load()[1]), "Comparison learner changed on load")
                rows = act_worker.run_ppo_holdout(lanes, job.state.actor, store.CAMPAIGN_DRAW,
                                                    lambda *_: None, Event())
                totals = {k: sum(r[k] for r in job.history[start:])
                          for k in ("pickups", "relic_offered", "relic_skipped", "replacements")}
                report[name] = dict(seconds=times, **totals,
                                    panel=store.campaign_summary(job.update, rows, combat=job.combat))
        return dict(start=start, updates=updates, games_per_arm=updates * store.GAMES, arms=report)


def compare_context(root, run, directory, updates, *, combat=False, action=False):
    """Time adjacent models on disposable copies, each with its own expanded schedule."""
    if action:
        baseline, target, source_type, upgrade = "v7", "v8", act_policy.CombatPolicy, ppo.upgrade_action
    elif combat:
        baseline, target, source_type, upgrade = "v6", "v7", act_policy.ContextPolicy, ppo.upgrade_combat
    else:
        baseline, target, source_type, upgrade = "v5", "v6", act_policy.AttentionPolicy, ppo.upgrade
    _require(type(updates) is int and 2 <= updates <= store.INTERVAL, "Expected 2 to 25 updates")
    path = store.Checkpoints(directory).path
    _require(path.is_file() and not path.is_symlink(), "Missing PPO checkpoint")
    with TemporaryDirectory(dir=RUNS) as temp:
        jobs = {}
        with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as source:
            source.execute("BEGIN")
            for name in (baseline, target):
                folder = Path(temp) / name
                folder.mkdir()
                with closing(sqlite3.connect(store.Checkpoints(folder).path)) as destination:
                    source.backup(destination)
                job = PPOTraining(Runs(folder), (root,))
                _require(job.run_id == run and job.state and type(job.state.actor) is source_type
                         and not job._due() and job.update + updates <= store.LIMIT,
                         f"Expected a complete {baseline} learner")
                job.extended, job.context = True, name != "v5"
                job.combat, job.action = name in ("v7", "v8"), name == "v8"
                jobs[name] = job
        start = jobs[baseline].update
        arms = {}
        for name, job in jobs.items():
            began = perf_counter()
            with act_worker.prepared(root, campaign=True) as lanes:
                build = perf_counter() - began
                actor = upgrade(job.state).actor if name == target else job.state.actor
                times = []
                for _ in range(updates):
                    before = perf_counter()
                    job._batch(lanes)
                    times.append(perf_counter() - before)
                    print(name, job.update, job.history[-1]["decisions"], round(times[-1], 3), flush=True)
                    if job._due():
                        with act_worker.prepared(root) as panel:
                            job._assess(panel, lanes)
                saved, state, history, reports = job.store.load()
                _require(saved == run and history == job.history and reports == job.assessments
                         and ppo.pack(state) == ppo.pack(job.state), "Changed PPO learner on reload")
                if start % store.INTERVAL == 0:
                    previous = job.store.load_actor(run, start)[2]
                    _require(type(previous) is source_type, "Lost prior actor")
                with closing(sqlite3.connect(job.store.path)) as db:
                    raw, = db.execute("SELECT record FROM batches WHERE run=? AND n=?", (run, start+1)).fetchone()
                cases = json.loads(raw)["cases"][:4]
                pairs = [(row["seed"], row["draw"]) for row in cases]

                def replay(pool):
                    return act_worker.run_rollouts(pool, actor, pairs, lambda *_: None, Event())

                warm = replay(lanes)
                with act_worker._Lanes(lanes.runtime, len(pairs), campaign=True) as cold:
                    _require([c for c, _ in warm] == cases and warm == replay(cold) == replay(cold),
                             "Cold and reused PPO trajectories disagree")
                totals = {k: sum(r[k] for r in history[start:])
                          for k in ("steps", "decisions", "curriculum", "replacements", "act3", "victories")}
                arms[name] = dict(build=build, seconds=times, warm_median=median(times[1:]),
                                  training=sum(times), **totals)
                if job.combat:
                    from src.training import decision_stats
                    arms[name]["behavior"] = decision_stats.combine([r["behavior"] for r in history[start:]])
                if action:
                    from src import behavior_probe
                    arms[name]["probe"] = behavior_probe.measure(state.actor)
        return dict(run_id=run, start=start, games_per_arm=updates * store.GAMES, arms=arms)


def compare_attention(root, run, updates):
    """Separate pools and disposable optimizers. Pin the original paired maps for both arms."""
    from live import ppo_probe

    _require(type(run) is int and 0 < run < 2**52 and type(updates) is int and 2 <= updates <= store.INTERVAL,
             "Expected a run ID and 2 to 25 attention comparison updates")
    arms = {}
    for name in ("v4", "v5"):
        started = perf_counter()
        with TemporaryDirectory(dir=RUNS) as temp, act_worker.prepared(root, campaign=True) as lanes:
            build = perf_counter() - started
            job = PPOTraining(Runs(Path(temp)), (root,))
            job.run_id, job.attention = run, name == "v5"
            times = []
            assessment_seconds = 0.0
            for _ in range(updates):
                start = perf_counter()
                job._batch(lanes)
                times.append(perf_counter() - start)
                row = job.history[-1]
                _require(not row["retries"], "A retry changed the paired action streams")
                print(name, job.update, row["decisions"], round(times[-1], 3), flush=True)
                if job._due():
                    before = perf_counter()
                    with act_worker.prepared(root) as panel:
                        job._assess(panel)
                    assessment_seconds += perf_counter() - before
            restored = PPOTraining(Runs(Path(temp)), (root,))
            _require(restored.attention == job.attention and restored.history == job.history
                     and restored.assessments == job.assessments and ppo.pack(restored.state) == ppo.pack(job.state),
                     "Attention comparison did not reload")
            actor = restored.state.actor
            pairs = store.schedule(run, updates, 0)[:4]

            def replay(pool):
                return act_worker.run_rollouts(pool, actor, pairs, lambda *_: None, Event())

            warm = replay(lanes)
            with act_worker._Lanes(lanes.runtime, len(pairs), campaign=True) as cold:
                _require(warm == replay(cold) == replay(cold), "Cold and reused PPO trajectories disagree")
            arms[name] = dict(build=build, first=times[0], warm_median=median(times[1:]), training=sum(times),
                              steps=sum(row["steps"] for row in job.history),
                              decisions=sum(row["decisions"] for row in job.history),
                              assessments=job.assessments, assessment_seconds=assessment_seconds,
                              probes=ppo_probe.probe(ppo_probe.PPOActor(run, updates, actor))["scenarios"],
                              actor=sha256(act_policy.pack(actor)).hexdigest(),
                              outcome_loss=job.history[-1].get("outcome_loss"))
    return dict(run_id=run, games_per_arm=updates * store.GAMES, arms=arms)


def _learner(root, run, updates):
    with TemporaryDirectory(dir=RUNS) as temp, act_worker.prepared(root, campaign=True) as lanes:
        folder = Path(temp)
        job = PPOTraining(Runs(folder), (root,))
        job.run_id = run
        times = []
        for n in range(1, updates + 1):
            start = perf_counter()
            job._batch(lanes)
            times.append(perf_counter() - start)
            _require(not job.history[-1]["retries"], "A retry invalidated the matched game count")
            if job._due():
                # Keep dashboard assessment and checkpoint semantics. No selection on these scores.
                with act_worker.prepared(root) as panel:
                    job._assess(panel)
            if n in (1, updates) or n % store.INTERVAL == 0:
                resumed = PPOTraining(Runs(folder), (root,))
                _require(not resumed.blocked and resumed.run_id == job.run_id
                         and resumed.history == job.history and resumed.assessments == job.assessments
                         and ppo.pack(resumed.state) == ppo.pack(job.state), "Changed PPO state after restart")
                job = resumed
                print(f"PPO update {n}, {sum(times):.2f}s training", flush=True)
        weights = act_policy.pack(job.state.actor)
        digest = sha256(weights).hexdigest()
        report = dict(updates=updates, games=sum(row["games"] for row in job.history),
                      decisions=sum(row["decisions"] for row in job.history), optimizer_steps=job.state.step,
                      first=times[0], warm_median=median(times[1:]), training=sum(times),
                      assessments=job.assessments, digest=digest)
        return report, (dict(generation="ppo", network=0), digest, weights)


def experiment(root, run, *, compare=False):
    _require(type(run) is int and 0 < run < 2**52, "Invalid pilot run")
    # 42 x 40 = 14 x 120 = 24 x 70. Include qualification and practice in training costs.
    updates = 42 if compare else store.INTERVAL
    report, model = _learner(root, run, updates)
    results = dict(run_id=run, training=dict(ppo=report))
    if compare:
        _require(report["games"] == 1680, "Unmatched trial count")
        models = [model]
        for name in check_hybrid.LENGTHS:
            with act_worker.prepared(root, campaign=True) as lanes:
                results["training"][name], model = check_hybrid._arm(lanes, root, run, name)
                models.append(model)
        with act_worker.prepared(root) as lanes:
            results["act1_holdout"] = [
                _paired(holdout.compare(lanes, models, draw), arms=results["training"], draw=draw)
                for draw in (HOLDOUT_DRAW, HOLDOUT_DRAW + 1)
            ]
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--isolated-simulator", type=Path, required=True)
    parser.add_argument("--run-id", type=int, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--compare", action="store_true",
                      help="Match training game counts with hybrid and evolution, then compare two frozen draws.")
    mode.add_argument("--replay-next", type=Path, metavar="DIRECTORY",
                      help="Load a read-only checkpoint snapshot and replay next-update draws twice.")
    mode.add_argument("--compare-bonus", type=Path, metavar="DIRECTORY",
                      help="Compare expanded training with and without the relic reward on two disposable copies.")
    mode.add_argument("--compare-attention", action="store_true",
                      help="Run fresh V4 and V5 models on paired maps and draws, including reload and reuse checks.")
    mode.add_argument("--compare-context", type=Path, metavar="DIRECTORY",
                      help="Compare continued V5 and upgraded V6 on disposable copies of a V5 learner.")
    mode.add_argument("--compare-combat", type=Path, metavar="DIRECTORY",
                      help="Compare continued V6 and upgraded V7 on disposable copies of a V6 learner.")
    mode.add_argument("--compare-action", type=Path, metavar="DIRECTORY",
                      help="Compare continued V7 and upgraded V8 on disposable copies of a V7 learner.")
    parser.add_argument("--updates", type=int, help="Additional updates per arm, default 3.")
    parser.add_argument("--expanded", action="store_true", help="Replay the expanded schedule on a legacy save.")
    parser.add_argument("--draw", type=int, nargs="+", help="Draw numbers for --replay-next.")
    args = parser.parse_args()
    if bool(args.replay_next) != bool(args.draw):
        parser.error("--replay-next and --draw must be used together")
    adjacent = args.compare_context or args.compare_combat or args.compare_action
    comparison = args.compare_bonus or args.compare_attention or adjacent
    if args.expanded and not args.replay_next or args.updates is not None and not comparison:
        parser.error("--expanded requires --replay-next and --updates requires a PPO comparison.")
    if adjacent:
        result = compare_context(args.isolated_simulator, args.run_id, adjacent,
                                 3 if args.updates is None else args.updates,
                                 combat=bool(args.compare_combat), action=bool(args.compare_action))
    elif args.compare_attention:
        result = compare_attention(args.isolated_simulator, args.run_id, 3 if args.updates is None else args.updates)
    elif args.compare_bonus:
        result = compare_bonus(args.isolated_simulator, args.run_id, args.compare_bonus,
                               3 if args.updates is None else args.updates)
    elif args.replay_next:
        result = replay(args.isolated_simulator, args.run_id, args.replay_next, args.draw,
                        extended=True if args.expanded else None)
    else:
        result = experiment(args.isolated_simulator, args.run_id, compare=args.compare)
    print(json.dumps(result, allow_nan=False))
