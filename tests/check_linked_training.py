"""Opt-in Windows audit: reload weights and compare against initialization without breeding."""

import argparse
from pathlib import Path
from threading import Event

from src import linked_training as lt
from src.dashboard import _read
from tests.check_divine_catalog import RUNS


def check(root):
    path = RUNS / "simulator-dashboard/linked-training.bin"
    trained, state = lt.load(path, _read)
    generation = len(state["history"])
    if generation == 0 or state["validated_generation"] != generation:
        raise ValueError("Complete a training block before auditing")
    print(f"Loaded generation {generation}", flush=True)
    initial = lt._initial(state.get("run_id", 0))
    stop = Event()
    with lt.workers.prepared(root) as runtime:
        for start in (10000, 10004):
            draws = list(range(start, start + 4))
            for label, models in (("initial", initial), ("trained", trained)):
                cases = []

                def progress(i, total, case):
                    cases.append(lt._verified_case(case))

                hashes = lt.workers.run_population(runtime, models, draws, progress, stop)
                if hashes != state["openings"]:
                    raise ValueError("Opening changed since training")
                _, summary = lt.score(cases, hashes, draws)
                print(f"{draws}: {label} {summary}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--isolated-simulator", type=Path, required=True)
    check(parser.parse_args().isolated_simulator)
