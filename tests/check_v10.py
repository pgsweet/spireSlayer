"""Compare V10 to lower-rate V8 or another V10 objective on an isolated schedule and panel."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from threading import Event
from unittest.mock import patch

from src import act_worker, ppo_archive, ppo_checkpoint as store, ppo_evaluation
from src.dashboard import Runs
from src.ppo_training import PPOTraining
from src.training import act_policy, counterfactual as cf, ppo
from src.training.act_one import _require
from tests.check_divine_catalog import RUNS
from tests.check_linked_build import RETURNING_HOSTS
from tests.check_mixed_ppo import _compare, _emit, _finish


def verify(root, actor, run, version=cf.V10):
    state = ppo.initialize(actor)
    if type(actor) is act_policy.ActionPolicy:
        state = ppo.upgrade_v10(state)
    schedule = store.schedule(run, 1, 0, history=[], action=True, mixed=True)[:16]
    with act_worker.prepared_mixed(root) as lanes:
        def collect(pairs):
            rows = act_worker.run_rollouts(lanes, state.actor, schedule, lambda *_: None, Event(),
                                           critic=state.critic, pairs_per_area=pairs, pair_version=version)
            _require(not any(t.failed_alternative for _, t in rows), "Unverified alternative during replay")
            return [c for c, _ in rows], [t.contrast for _, t in rows if t.contrast]

        first = collect(len(schedule) // 2)
        control = collect(0)
        repeat = collect(len(schedule) // 2)
        _require(first == repeat and first[1] and first[0] == control[0] and not control[1],
                 "Missing pairs or changed campaign on worker reuse")
        _emit(reused=len(first[0]), pairs=Counter(pair.kind for pair in first[1]))


def panel(actor, *, secondary=False, third=False):
    """Three disjoint sets of 50 per group. Keep the final panel sealed."""
    _require(not (secondary and third), "Choose one development panel")
    start = 850 if third else 900 if secondary else 950
    return tuple(seed for group in act_worker.PPO_GROUP_IDS
                 for seed in act_worker.evaluation_panel(actor, group=group, per_group=1000)[start:start + 50])


def evaluate(root, folder, actors, *, secondary=False, third=False):
    seeds = panel(actors["source"], secondary=secondary, third=third)
    results = {name: {} for name in actors}
    for area in act_worker.MIXED_AREAS:
        with act_worker.prepared(root, campaign=True, returning_area=area) as lanes:
            for name, actor in actors.items():
                raw = act_policy.pack(actor)
                cases = act_worker._run_trials(lanes, {0: actor}, act_worker.PPO_GROUP_DRAW, lambda *_: None,
                                               Event(), seeds, ppo_eval=True, independent=True)
                _require(len(cases) == len(seeds) and {c["seed"] for c in cases} == set(seeds)
                         and raw == act_policy.pack(actor), "Incomplete or changed frozen evaluation")
                with (folder / f"{area}-{name}.json").open("x") as output:
                    json.dump(dict(area=area, host=RETURNING_HOSTS[area], mode=name,
                                   actor=sha256(raw).hexdigest(), cases=cases), output, allow_nan=False)
                results[name].update({(area, c["seed"]): c for c in cases if c["outcome"] != "invalid"})
                _emit(area=area, model=name, valid=sum(c["outcome"] != "invalid" for c in cases))
    shared = set.intersection(*(set(rows) for rows in results.values()))
    _require(shared, "No matched results")
    for name, rows in results.items():
        report = ppo_evaluation._summary([rows[key] for key in shared])
        _emit(model=name, matched=len(shared), bosses=[a["reached_boss"] for a in report["acts"]],
              clears=[a["cleared"] for a in report["acts"]])


def _cases(folder, run):
    with store.Checkpoints(folder)._reader() as db:
        return [c for record, in db.execute("SELECT record FROM batches WHERE run=? ORDER BY n", (run,))
                for c in json.loads(record)["cases"]]


def _warm(args, arm, selection, name):
    """Start each V10 comparison via the same warm request as the dashboard."""
    root, run = args.isolated_simulator, args.run_id
    parent, update, actor = selection
    ppo_archive.restore(store.Checkpoints(args.history), arm, update, run_id=parent)
    job = PPOTraining(Runs(arm), (root,), cuda=args.cuda)
    _require(not job.blocked and job.v10 and job.run_id != run, "Expected a V10 parent in a separate store")
    with patch("src.ppo_training.secrets") as generator:
        generator.randbelow.return_value = run - 1
        child = job.request(update, parent, updates=args.updates, fresh=True, mixed=True, warm=True,
                            attention=True, action=True, extended=True, relic_bonus=False, **{name: True})
    _require(child == run, "Warm request failed")
    result = _finish(job, root, arm, run, args.updates, args.cuda, name)
    _require(job.weighted == (name == "weighted") and job.focused == (name == "focused") and
             job.tactical == (name == "tactical") and job.coverage == (name == "coverage") and
             job.forecast == (name == "forecast") and job.boss_replay == (name == "boss_replay") and
             job.balanced_replay == (name == "balanced_replay") and
             job.source["actor_sha256"] == sha256(act_policy.pack(actor)).hexdigest(), "Unexpected comparison job")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--isolated-simulator", type=Path, required=True)
    parser.add_argument("--history", type=Path, required=True)
    parser.add_argument("--source", type=int, default=500)
    parser.add_argument("--folder", type=Path, required=True)
    parser.add_argument("--updates", type=int, choices=range(2, 101), default=25)
    parser.add_argument("--run-id", type=int, default=2136002)
    parser.add_argument("--cuda", action="store_true")
    parser.add_argument("--timing-only", action="store_true",
                        help="Verify paired training and reload without running the frozen development panel.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--boss-replay", dest="alternative", action="store_const", const="boss_replay",
                      help="Compare Forecast and Boss replay from a single mixed V10 checkpoint.")
    mode.add_argument("--balanced-replay", dest="alternative", action="store_const", const="balanced_replay",
                      help="Compare Boss and Balanced replay from a single mixed V10 checkpoint.")
    mode.add_argument("--repeat-v10", type=Path, metavar="PREVIOUS",
                      help="Repeat only V10 and check its campaign traces against a previous comparison.")
    for name in ("weighted", "focused", "tactical", "coverage"):
        mode.add_argument("--" + name, dest="alternative", action="store_const", const=name,
                          help=f"Compare {'focused' if name in ('tactical', 'coverage') else 'targeted'} and {name} replay from one complete V10 checkpoint.")
    args = parser.parse_args()
    root, folder, run = args.isolated_simulator, args.folder.resolve(), args.run_id
    _require(folder.parent == RUNS.resolve() and not folder.exists() and 0 < run < 2**52,
             "Use a new directory directly under runs/ and a valid run ID")
    selection = store.Checkpoints(args.history).load_actor(update=args.source)
    _require(type(selection[2]) is (act_policy.V10Policy if args.alternative else act_policy.ActionPolicy),
             "Wrong source policy for comparison")
    if args.repeat_v10:
        reference = args.repeat_v10 / "v10"
        old_run, state, history, _ = store.Checkpoints(reference).load()
        _require(old_run == run and len(history) == args.updates and history[-1].get("v10")
                 and history[-1]["source"] == dict(run_id=selection[0], update=selection[1],
                     actor_sha256=sha256(act_policy.pack(selection[2])).hexdigest()), "Mismatched V10 reference")
    actors, slots, initial = {"source": selection[2]}, {}, {}
    folder.mkdir()
    protocol = {"tactical": cf.TACTICAL, "coverage": cf.COVERAGE,
                "boss_replay": cf.BOSS_REPLAY, "balanced_replay": cf.BALANCED_REPLAY}.get(args.alternative, cf.V10)
    verify(root, selection[2], run, protocol)
    control = {cf.V10: "v10", cf.BOSS_REPLAY: "forecast", cf.BALANCED_REPLAY: "boss_replay"}.get(protocol, "focused")
    other = args.alternative or "slow"
    for name in (control, other):
        arm = folder / name
        if args.alternative:
            actors[name], slots[name] = _warm(args, arm, selection, name)
        else:
            arm.mkdir()
            actors[name], slots[name] = _compare(root, arm, run, args.updates, args.cuda, selection,
                                                  v10=name == "v10", slow=name == "slow")
        cases = _cases(arm, run)
        if args.repeat_v10:
            previous = _cases(reference, run)
            matched = sum(a == b for a, b in zip(previous, cases, strict=True))
            _emit(identical_cases=matched, total=len(cases),
                  identical_actor=act_policy.pack(actors[name]) == act_policy.pack(state.actor))
            _require(matched == len(cases), "Different V10 trial after replay")
            return
        initial[name] = cases[:store.GAMES]
    _require(initial[other] == initial[control], "V10 transfer changed the first batch")
    _emit(initial=len(initial[control]), matched=sum(a == b for a, b in zip(*slots.values(), strict=True)),
          total=len(slots[control]))
    if not args.timing_only:
        evaluate(root, folder, actors)


if __name__ == "__main__":
    main()
