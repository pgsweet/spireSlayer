"""Opt-in paired learning pilots using temporary stores and restricted native workers."""

import argparse
from collections import Counter
from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from threading import Event
from unittest.mock import patch

from src import act_worker, ppo_checkpoint as store, ppo_evaluation
from src.dashboard import Runs
from src.ppo_training import PPOTraining
from src.training import act_policy, ppo
from src.training.act_one import _require
from tests.check_divine_catalog import RUNS


def _emit(**data):
    print(json.dumps(data, allow_nan=False), flush=True)


def _first_offer(path):
    for frame, _, _ in path:
        obs = frame["observation"]
        if obs["run"]["act_index"] != 0:
            break
        for reward in (obs.get("room_rewards") or {}).get("rewards", ()):
            if reward["kind"] == "card" and not reward["resolved"]:
                return tuple(card["model_id"] for card in reward["options"])


def _verify(root, source, run):
    saved, update, actor = source.load_actor()
    bosses = dict(overgrowth={"CEREMONIAL_BEAST_BOSS", "THE_KIN_BOSS", "VANTOM_BOSS"},
                  underdocks={"LAGAVULIN_MATRIARCH_BOSS", "SOUL_FYSH_BOSS", "WATERFALL_GIANT_BOSS"})
    batches = [store.schedule(run, 1, i, history=[], action=True, mixed=True)[:16]
               for i in range(act_worker.PPO_RESERVES + 1)]
    with act_worker.prepared_mixed(root) as lanes:
        def collect():
            return act_worker.run_rollouts(lanes, actor, batches[0], lambda *_: None, Event(),
                                           reserves=batches[1:])

        first = collect()
        _require(len(first) == len(batches[0]) and first == collect(), "Mixed traces changed on reuse")
        for i, area in enumerate(act_worker.MIXED_AREAS):
            group = first[i::len(act_worker.MIXED_AREAS)]
            observed = {case["acts"][0]["boss"] for case, _ in group}
            offers = [offer for _, path in group if (offer := _first_offer(path))]
            _emit(area=area, bosses=sorted(observed), first_offers=len(offers), distinct=len(set(offers)))
            _require(observed <= bosses[area] and len(set(offers)) > 1, "Check area and reward variation")
        cases = act_worker.run_ppo_holdout(lanes, actor, store.CAMPAIGN_DRAW, lambda *_: None, Event())
        _emit(source_run=saved, reused=len(first), replacements=sum(
            c["draw"] != d for (c, _), (_, d) in zip(first, batches[0], strict=True)),
            panel=store.campaign_summary(update, cases, combat=True, mixed=True))


def _arm(root, folder, run, updates, cuda, source=None):
    if source:
        with closing(sqlite3.connect(source.path.resolve().as_uri() + "?mode=ro", uri=True)) as original, \
                closing(sqlite3.connect(store.Checkpoints(folder).path)) as copy:
            original.backup(copy)
    job = PPOTraining(Runs(folder), (root,), cuda=cuda)
    _require(not job.blocked and job.run_id != run, "Invalid pilot source or duplicate run ID")
    baseline = job.state.actor if source else None
    # Use the same run ID in independent stores to match slot order, draws and optimizer RNG.
    with patch("src.ppo_training.secrets") as generator:
        generator.randbelow.return_value = run - 1
        started = job.request(job.update, job.run_id, updates=updates, fresh=True, mixed=True,
                              warm=True if source else None, action=True, attention=True,
                              extended=True, relic_bonus=False)
    _require(started == run, "Pilot did not start")
    return baseline, *_finish(job, root, folder, run, updates, cuda, "warm" if source else "fresh")


def _compare(root, folder, run, updates, cuda, selection, v9=False, *, v10=False, slow=False):
    # Import the same actor into two empty stores. Unlike a dashboard warm
    # start, the V8 control may also import a mixed policy for this comparison.
    parent, n, actor = selection
    _require(type(actor) is act_policy.ActionPolicy and parent != run, "Expected a separate V8 policy")
    job = PPOTraining(Runs(folder), (root,), cuda=cuda)
    _require(not job.blocked and not job.run_id, "Expected an empty comparison store")
    job.run_id = run
    job.source = dict(run_id=parent, update=n, actor_sha256=sha256(act_policy.pack(actor)).hexdigest())
    job.state = ppo.initialize(actor)
    job.extended = job.attention = job.context = job.combat = job.action = job.mixed = True
    job.v9, job.v10, job.slow = v9, v10, slow
    name = "v10" if v10 else "slow" if slow else "v9" if v9 else "v8"
    _require(job.request(0, run, updates=updates) == run, "Pilot did not start")
    return _finish(job, root, folder, run, updates, cuda, name)


def _finish(job, root, folder, run, updates, cuda, name):
    job.runs.worker.join()
    _require(job.status == "completed" and job.update == updates, job.error or "Incomplete job")
    restored = PPOTraining(Runs(folder), (root,), cuda=cuda)
    _require(restored.run_id == run and restored.mixed and restored.v9 == job.v9 and restored.source == job.source
             and restored.v10 == job.v10 and restored.slow == job.slow and restored.weighted == job.weighted
             and restored.focused == job.focused and restored.tactical == job.tactical
             and restored.coverage == job.coverage and restored.forecast == job.forecast
             and restored.boss_replay == job.boss_replay and restored.balanced_replay == job.balanced_replay
             and ppo.pack(restored.state) == ppo.pack(job.state) and restored.history == job.history
             and restored.assessments == job.assessments, "Changed mixed learner after reload")
    summary = job.profile.view()
    timing = {key: summary[key] for key in ("setup_s", "first_s", "warm_mean_s", "evaluation_s", "elapsed_s")}
    steps = sum(row["steps"] for row in job.history)
    with closing(sqlite3.connect(job.store.path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        slots = [(case["seed"], case["draw"]) for raw, in db.execute(
            "SELECT record FROM batches WHERE run=? ORDER BY n", (run,))
                 for case in json.loads(raw)["cases"]]
    _require(len(slots) == updates * store.GAMES, "Incomplete paired schedule")
    choices, pairs = Counter(), Counter()
    for row in job.history:
        choices.update(row["behavior"])
        pairs.update(row.get("pairs", {}))
    _emit(arm=name, run=run, source=job.source, updates=updates,
          backend=job.v8_backend, games=len(slots), steps=steps, steps_s=steps/sum(job.profile.times),
          retries=sum(r["replacements"] for r in job.history), phases=summary["phases"],
          clears=sum(r["clears"] for r in job.history), behavior=choices, pairs=pairs, reload=True, **timing)
    return restored.state.actor, slots


def _evaluate(root, actors):
    for area in act_worker.MIXED_AREAS:
        results = {}
        with act_worker.prepared(root, campaign=True, returning_area=area) as lanes:
            for name, actor in actors.items():
                cases = []
                for group in act_worker.PPO_GROUP_IDS:
                    cases.extend(act_worker.run_ppo_holdout(
                        lanes, actor, act_worker.PPO_GROUP_DRAW, lambda *_: None, Event(),
                        independent=True, group=group, per_group=50))
                results[name] = {c["seed"]: c["acts"][0]["cleared"] for c in cases if c["outcome"] != "invalid"}
                stats = ppo_evaluation._summary(cases)
                _emit(area=area, model=name, valid=stats["valid"], invalid=stats["invalid"],
                      bosses=[a["reached_boss"] for a in stats["acts"]],
                      clears=[a["cleared"] for a in stats["acts"]])
        common = set.intersection(*(set(rows) for rows in results.values()))
        _emit(area=area, paired=len(common), act1={k: sum(r[s] for s in common) for k, r in results.items()})
        if len(results) == 2:
            a, b = results
            _emit(area=area, unique_clears={k: sum(r[s] and results[a][s] != results[b][s] for s in common)
                                            for k, r in results.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--isolated-simulator", type=Path, required=True)
    parser.add_argument("--history", type=Path, required=True)
    parser.add_argument("--updates", type=int, choices=range(2, 26), default=5)
    parser.add_argument("--run-id", type=int, default=1976001)
    parser.add_argument("--cuda", action="store_true")
    parser.add_argument("--compare-v9", type=int, metavar="UPDATE",
                        help="Compare V8 and V9 from one retained policy on training and separate frozen panels.")
    parser.add_argument("--verify-only", action="store_true",
                        help="Check reward diversity, area, worker reuse and recurring panel without learning.")
    args = parser.parse_args()
    root, source = args.isolated_simulator, store.Checkpoints(args.history)
    _require(source.path.is_file() and not source.path.is_symlink() and 0 < args.run_id < 2**52,
             "Expected a saved learner and valid comparison ID")
    if args.verify_only:
        return _verify(root, source, args.run_id)
    with TemporaryDirectory(dir=RUNS) as first, TemporaryDirectory(dir=RUNS) as second:
        if args.compare_v9 is not None:
            selection = source.load_actor(update=args.compare_v9)
            v8, a = _compare(root, Path(first), args.run_id, args.updates, args.cuda, selection, False)
            v9, b = _compare(root, Path(second), args.run_id, args.updates, args.cuda, selection, True)
            _emit(matched_slots=sum(x == y for x, y in zip(a, b, strict=True)), total=len(a))
            return _evaluate(root, dict(v8=v8, v9=v9))
        baseline, warm, a = _arm(root, Path(first), args.run_id, args.updates, args.cuda, source)
        _, fresh, b = _arm(root, Path(second), args.run_id, args.updates, args.cuda)
        _emit(matched_slots=sum(x == y for x, y in zip(a, b, strict=True)), total=len(a))
        _evaluate(root, dict(baseline=baseline, warm=warm, fresh=fresh))


if __name__ == "__main__":
    main()
