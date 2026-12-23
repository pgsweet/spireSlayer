"""Common campaign trials for a single candidate, separate from generation scores."""

from src import act_worker as worker
from src.training.act_one import _require

DRAW = 84001


def _check_slot(network):
    _require(type(network) is int and 0 <= network < max(worker.species.SIZES),
             "Invalid qualification network")


def evaluate(runtime, model, network, cancelled):
    """Run once per training map on the prepared hosts. Publish only a complete panel."""
    _require(isinstance(runtime, worker._Lanes) and runtime.campaign and runtime.lanes,
             "Expected prepared campaign lanes")
    _check_slot(network)
    cases = worker._run_trials(runtime, {network: model}, DRAW, lambda *_: None,
                               cancelled, worker.TRAINING_POOL)
    by_seed = {case["seed"]: case for case in cases}
    return [by_seed[seed] for seed in worker.TRAINING_POOL]


def summary(cases, network):
    """Validate a full qualification panel and return totals in the training ledger's units."""
    _check_slot(network)
    _require(isinstance(cases, list) and len(cases) == len(worker.TRAINING_POOL),
             "Expected a complete qualification panel")
    for seed, case in zip(worker.TRAINING_POOL, cases, strict=True):
        _require(isinstance(case, dict) and "acts" in case, "Expected campaign result")
        worker.validate_case(case)
        _require((case["seed"], case["draw"], case["network"]) == (seed, DRAW, network),
                 "Wrong qualification case")
    return dict(fitness=sum(c["fitness"] for c in cases),
                clears=sum(c["clears"] for c in cases), maps=len(cases))
