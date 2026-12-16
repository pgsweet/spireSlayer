"""Compare frozen linked policies on common two-room scenarios. No selection or training."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
from queue import SimpleQueue
import sys
from threading import Event

from src.training.act_one import _decision, _require
from src.training.linked_policy import VERSION
from src.training.storage import atomic_output
from tests.check_divine_catalog import BUILD, RUNS
from tests.check_linked import linked_workers, run_case
from tests.linked_diagnostic import SEEDS, _route


REPORT = RUNS / "linked-population.json"
MAX_CASES = 64
MAX_WORKERS = 4
BENCHMARK_NETWORKS = list(range(25))
BENCHMARK_DRAWS = [0, 1, 42, 73]


def _schedule(networks, draws, *, workers=1, dashboard=False):
    _require(type(workers) is int and 1 <= workers <= MAX_WORKERS,
             f"Expected 1 to {MAX_WORKERS} workers")
    for values in (networks, draws):
        _require(isinstance(values, (list, tuple, range)) and values
                 and len(values) <= MAX_CASES
                 and all(type(x) is int and 0 <= x < 2**32 for x in values)
                 and len(set(values)) == len(values), "Expected unique unsigned 32-bit seeds")
    total = len(networks) * len(SEEDS) * len(draws)
    benchmark = dashboard and list(networks) == BENCHMARK_NETWORKS and list(draws) == BENCHMARK_DRAWS
    _require(len(networks) >= 2 and (total <= MAX_CASES or benchmark),
             f"Expected at least two networks and at most {MAX_CASES} cases")
    return [(seed, draw, network) for seed in SEEDS for draw in draws for network in networks]


def _opening(frames, seed):
    # Draws must not change the reset or the first hand. Later state depends on decisions.
    first = frames[0]
    _require(first["observation"]["run"]["seed"] == seed, "Wrong game seed")
    route = _route(first["observation"], _decision(first))
    visited = [f["transition"]["action_id"] for f in frames if f["transition"]["kind"] == "choose_map"]
    _require(visited == list(route[:len(visited)]), "Changed diagnostic route")
    evidence = [{k: frame[k] for k in ("state_hash", "observation", "scoring_features")}
                for frame in frames[:2]]
    payload = json.dumps([route, evidence], sort_keys=True, allow_nan=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()


def _summarize(cases):
    return dict(trials=len(cases), first_losses=sum(not c["first_won"] for c in cases),
                second_losses=sum(c["second_won"] is False for c in cases),
                both_won=sum(c["second_won"] is True for c in cases),
                card_takes=sum(c["card_taken"] is not None for c in cases),
                card_skips=sum(c["first_won"] and c["card_taken"] is None for c in cases),
                enemy_points=sum(c["enemy_points"] for c in cases))


def evaluate(execute, *, networks, draws, repeat=False, progress=None, workers=1, cancelled=None):
    """Report completions on the caller thread; return cases in schedule order.

    Cancellation stops new launches, including replays. Wait for active workers
    before returning control to the owner of the shared build.
    """
    schedule = _schedule(networks, draws, workers=workers, dashboard=True)
    openings, results = {}, {}
    stopped = Event()

    def check_cancelled():
        if cancelled is not None and cancelled():
            raise InterruptedError("Linked population cancelled")

    def guarded_execute(**options):
        check_cancelled()  # A requested replay also starts a fresh process.
        if stopped.is_set():
            raise InterruptedError("Linked population stopped")
        return execute(**options)

    def run(seed, draw, network):
        case, frames = run_case(guarded_execute, seed=seed, draw_seed=draw, network=network,
                                repeat=repeat, phased=True)
        return case, _opening(frames, seed)

    # Only the caller validates shared openings and publishes progress. Drain ready
    # completions before refilling so an already reported failure stops submission.
    ready = SimpleQueue()

    def completed(future):
        # Queue the original error before stopping other workers between replays.
        ready.put(future)
        if not future.cancelled() and future.exception() is not None:
            stopped.set()

    pending = {}
    submitted = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        try:
            while len(results) < len(schedule):
                while (submitted < len(schedule) and len(pending) < workers
                       and not stopped.is_set() and ready.empty()):
                    check_cancelled()
                    key = schedule[submitted]
                    future = pool.submit(run, *key)
                    pending[future] = key
                    future.add_done_callback(completed)
                    submitted += 1
                future = ready.get()
                key = pending.pop(future)
                seed, draw, network = key
                try:
                    case, opening = future.result()
                    check_cancelled()
                    _require(openings.setdefault(seed, opening) == opening, "Opening diverged")
                    results[key] = case
                    if progress:
                        progress(len(results), len(schedule), case)
                except Exception as exc:
                    exc.add_note(f"Invalid batch at {seed}, draw {draw}, network {network} "
                                 f"after {len(results)}/{len(schedule)} trials. No report written.")
                    raise
            check_cancelled()
        finally:
            stopped.set()
            for future in pending:
                future.cancel()

    cases = [results[key] for key in schedule]
    openings = {seed: openings[seed] for seed in SEEDS}
    candidates = [dict(network=n, **_summarize([c for c in cases if c["network"] == n]))
                  for n in networks]
    totals = Counter(c["enemy_points"] for c in candidates)
    scenarios = []
    for seed in SEEDS:
        for draw in draws:
            group = [c for c in cases if c["seed"] == seed and c["draw_seed"] == draw]
            scenarios.append(dict(seed=seed, draw_seed=draw, **_summarize(group),
                                  distinct_scores=len({c["enemy_points"] for c in group})))
    return dict(schema_version=1, mode="frozen_two_fights", policy_version=VERSION,
                game_build=BUILD, opening_sha256=openings, repeat=repeat, phased=True,
                **_summarize(cases), candidates=candidates,
                distinct_totals=len(totals), tied_candidates=sum(v for v in totals.values() if v > 1),
                scenarios=scenarios, cases=cases)


def _progress(index, total, case):
    print(f"[{index}/{total}] {case['seed']} draw={case['draw_seed']} network={case['network']} "
          f"points={case['enemy_points']}", file=sys.stderr, flush=True)


def check(root, *, networks, draws, repeat=False, output=None, workers=1):
    _schedule(networks, draws, workers=workers)  # Keep the CLI capped before the native build.
    with linked_workers(root) as execute:
        report = evaluate(execute, networks=networks, draws=draws, repeat=repeat, progress=_progress,
                          workers=workers)
    if output is not None:
        with atomic_output(output) as stream:
            stream.write(json.dumps(report, allow_nan=False, indent=2).encode())
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--isolated-simulator", required=True, type=Path, metavar="GAME_ROOT")
    parser.add_argument("--networks", nargs="+", type=int, default=[0, 1, 2], help="initialization seeds")
    parser.add_argument("--draws", nargs="+", type=int, default=[42], help="common sampling seeds")
    parser.add_argument("--workers", type=int, choices=range(1, MAX_WORKERS + 1), default=1)
    parser.add_argument("--repeat", action="store_true", help="verify every case in another worker")
    parser.add_argument("--save", action="store_true", help="replace runs/linked-population.json on success")
    args = parser.parse_args()
    report = check(args.isolated_simulator, networks=args.networks, draws=args.draws,
                   repeat=args.repeat, workers=args.workers, output=REPORT if args.save else None)
    print(json.dumps({k: v for k, v in report.items() if k not in ("cases", "game_build")}))
