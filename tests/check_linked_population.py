"""Compare frozen linked policies on common two-room scenarios. No selection or training."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

from src.training.act_one import _decision, _require
from src.training.linked_policy import VERSION
from src.training.storage import atomic_output
from tests.check_divine_catalog import BUILD, RUNS
from tests.check_linked import linked_workers, run_case
from tests.linked_diagnostic import SEEDS, _route


REPORT = RUNS / "linked-population.json"
MAX_CASES = 64


def _schedule(networks, draws):
    for values in (networks, draws):
        _require(isinstance(values, (list, tuple)) and values
                 and all(type(x) is int and 0 <= x < 2**32 for x in values)
                 and len(set(values)) == len(values), "Expected unique unsigned 32-bit seeds")
    total = len(networks) * len(SEEDS) * len(draws)
    _require(len(networks) >= 2 and total <= MAX_CASES,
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


def evaluate(execute, *, networks, draws, repeat=False, progress=None):
    """Either return the full Cartesian product or raise. Replays never become trials."""
    schedule = _schedule(networks, draws)
    openings, cases = {}, []
    for seed, draw, network in schedule:
        try:
            case, frames = run_case(execute, seed=seed, draw_seed=draw, network=network,
                                    repeat=repeat, phased=True)
            opening = _opening(frames, seed)
            _require(openings.setdefault(seed, opening) == opening, "Opening diverged")
        except Exception as exc:
            exc.add_note(f"Invalid batch at {seed}, draw {draw}, network {network} "
                         f"after {len(cases)}/{len(schedule)} trials. No report written.")
            raise
        cases.append(case)
        if progress:
            progress(len(cases), len(schedule), case)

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


def check(root, *, networks, draws, repeat, output=None):
    _schedule(networks, draws)  # Reject an oversized batch before the native build.
    with linked_workers(root) as execute:
        report = evaluate(execute, networks=networks, draws=draws, repeat=repeat, progress=_progress)
    if output is not None:
        with atomic_output(output) as stream:
            stream.write(json.dumps(report, allow_nan=False, indent=2).encode())
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--isolated-simulator", required=True, type=Path, metavar="GAME_ROOT")
    parser.add_argument("--networks", nargs="+", type=int, default=[0, 1, 2], help="initialization seeds")
    parser.add_argument("--draws", nargs="+", type=int, default=[42], help="common sampling seeds")
    parser.add_argument("--repeat", action="store_true", help="verify every case in another worker")
    parser.add_argument("--save", action="store_true", help="replace runs/linked-population.json on success")
    args = parser.parse_args()
    report = check(args.isolated_simulator, networks=args.networks, draws=args.draws,
                   repeat=args.repeat, output=REPORT if args.save else None)
    print(json.dumps({k: v for k, v in report.items() if k not in ("cases", "game_build")}))
