"""Compare observed turn endings on the same mixed training draws, with learning disabled."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from threading import Event

from src import act_worker, ppo_checkpoint as store
from src.training import act_policy, decision_stats, ppo
from src.training.act_one import _require
from tests.check_divine_catalog import RUNS


def compare(groups):
    _require(len(groups) > 1, "Need two or more frozen policies")
    common = set.intersection(*(set(rows) for rows in groups.values()))
    _require(common, "No common draws")
    return {name: dict(matched=len(common), unmatched=len(rows) - len(common),
                       behavior=decision_stats.combine([rows[key] for key in sorted(common)]))
            for name, rows in groups.items()}


def load_model(path):
    """Read a verified store or the last complete learner of a disposable comparison."""
    if not (path / "ppo-training.sqlite3").exists() and (path / "results.jsonl").is_file():
        from tests.check_learning import _load
        with (path / "results.jsonl").open() as report:
            header, *rows = map(json.loads, report)
        n = len(rows)
        _require(header["mode"] == path.name and n == header["updates"] and 2 <= n <= 100
                 and all(row["update"] == i for i, row in enumerate(rows, 1)),
                 "Incomplete experiment")
        state = _load(path, str(n), rows[-1]["checkpoint"])
        run = header["run"]
    else:
        run, state, rows, _ = store.Checkpoints(path).load()
    _require(state and type(state.actor) is act_policy.V10Policy, "Expected a V10 learner")
    return run, len(rows), state


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--isolated-simulator", type=Path, required=True)
    parser.add_argument("--folder", type=Path, required=True)
    parser.add_argument("--history", type=Path, nargs="+", required=True)
    parser.add_argument("--run-id", type=int, required=True)
    parser.add_argument("--batches", type=int, choices=range(1, 26), default=5)
    args = parser.parse_args()
    folder = args.folder.resolve()
    _require(folder.parent == RUNS.resolve() and not folder.exists(), "Use a new directory under runs/")
    models = {}
    for path in args.history:
        _require(path.name not in models, "Use distinct V10 checkpoint folders")
        models[path.name] = load_model(path)
    _require(len(models) > 1, "Need two or more frozen policies")
    folder.mkdir()
    groups = {}
    with act_worker.prepared_mixed(args.isolated_simulator) as lanes:
        for name, (run, update, state) in models.items():
            original = sha256(ppo.pack(state)).hexdigest()
            evidence = groups[name] = {}
            with (folder / (name + ".jsonl")).open("x") as log:
                print(json.dumps(dict(source=run, update=update, learner=original, run=args.run_id)), file=log)
                for n in range(1, args.batches + 1):
                    options = dict(action=True, mixed=True, history=[{}] * (n - 1))
                    draws = [store.schedule(args.run_id, n, i, **options)
                             for i in range(act_worker.PPO_RESERVES + 1)]
                    rows = act_worker.run_rollouts(lanes, state.actor, draws[0], lambda *_: None, Event(),
                                                   reserves=draws[1:], critic=state.critic)
                    ranks = {d: i for i, batch in enumerate(draws) for _, d in batch}
                    store.validate_batch(args.run_id, n, max(ranks[c["draw"]] for c, _ in rows),
                                         [c for c, _ in rows], **options)
                    for slot, (case, path) in enumerate(rows):
                        key = (slot % 2, case["seed"], case["draw"])
                        _require(key not in evidence and "strict" in path.diagnostics
                                 and sum(path.rewards) == case["fitness"], "Incomplete turn evidence")
                        evidence[key] = path.diagnostics
                        print(json.dumps(dict(key=key, trace=case["trace_sha256"], counts=path.diagnostics)), file=log)
                    log.flush()
                    print(name, n, flush=True)
            _require(sha256(ppo.pack(state)).hexdigest() == original, "Frozen learner changed")
    result = compare(groups)
    with (folder / "comparison.json").open("x") as log:
        json.dump(result, log, indent=2, allow_nan=False)
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
