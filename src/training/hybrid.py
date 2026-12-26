"""Two private practice trajectories per parent, before frozen campaign evaluation."""

from hashlib import sha256
import logging

import numpy as np

from .. import act_worker
from . import act_genetics, reinforce, species
from .act_one import _require, _same_json

LOG = logging.getLogger(__name__)
VERSION = "paired-readout-v1"
MAX_RETRIES = 3


def plan(run_id, generation, seeds, retry):
    """Reserve a common training map outside this generation's scored panel."""
    _require(type(run_id) is int and 0 < run_id < 2**52 and type(generation) is int
             and 1 <= generation <= act_genetics.ARCHIVE_SCHEDULE[-1][0]
             and type(retry) is int and 0 <= retry <= MAX_RETRIES
             and len(seeds) == len(set(seeds)) in act_genetics.CAMPAIGN_WIDTHS
             and set(seeds) < set(act_worker.TRAINING_POOL), "Invalid practice schedule")
    prefix = f"{VERSION}:{run_id}:{generation}:".encode()
    candidates = (s for s in act_worker.TRAINING_POOL if s not in seeds)
    seed = min(candidates, key=lambda s: sha256(prefix + s.encode()).digest())
    first = 100_000 + 2 * ((generation - 1) * (1 + MAX_RETRIES) + retry)
    return seed, [first, first + 1]


def validate(summary, run_id, generation, seeds, size):
    """Check the immutable practice receipt independently of all ranking data."""
    _require(isinstance(summary, dict) and type(summary.get("updated")) is int
             and 0 <= summary["updated"] <= size, "Invalid practice summary")
    retry = summary.get("retry")
    seed, draws = plan(run_id, generation, seeds, retry)
    expected = dict(seed=seed, draws=draws, retry=retry, trials=2 * size, updated=summary["updated"])
    _require(_same_json(summary, expected), "Inconsistent practice summary")


def _verified(rows, seed, draw, size):
    """Match by network slot even when the two worker pools finish in different orders."""
    _require(isinstance(rows, list) and len(rows) == size, "Incomplete practice rollout")
    by_slot = {}
    for case, gradient in rows:
        _require(isinstance(case, dict) and "acts" in case, "Expected a full practice campaign")
        act_worker.validate_case(case)
        slot = case["network"]
        _require(case["seed"] == seed and case["draw"] == draw and slot < size and slot not in by_slot
                 and type(gradient) is reinforce.Gradient and type(gradient.decisions) is int
                 and gradient.decisions <= case["steps"], "Mismatched practice rollout")
        gradient.validate()
        by_slot[slot] = case["fitness"], gradient
    return by_slot


def learn(runtime, parents, run_id, generation, seeds, cancelled, progress):
    """Discard a failed pair in full. Never update the resumable generation in place."""
    size = len(parents)
    _require(size in species.SIZES, "Invalid practice population")
    for retry in range(MAX_RETRIES + 1):
        seed, draws = plan(run_id, generation, seeds, retry)
        pair = []

        def report(done=0, total=size, case=None):
            if cancelled.is_set():
                raise InterruptedError
            _require(total == size and 0 <= done <= size, "Invalid practice progress")
            progress(dict(generation=generation, done=len(pair) * size + done, total=2 * size, retry=retry))

        report()
        try:
            for draw in draws:
                rows = act_worker.run_practice(runtime, parents, seed, draw, report, cancelled)
                pair.append(_verified(rows, seed, draw, size))
            break
        except act_worker.TrialFailure as exc:
            if retry == MAX_RETRIES or not isinstance(runtime, act_worker._Lanes) or not runtime.campaign:
                raise
            LOG.warning("Discarding incomplete practice for generation %s: %s", generation, exc)

    updated, learned = 0, []
    for slot, parent in enumerate(parents):
        if cancelled.is_set():
            raise InterruptedError
        a, first = pair[0][slot]
        b, second = pair[1][slot]
        child = reinforce.adapt(parent, first, second, a, b)
        updated += int(not (np.array_equal(parent._w2, child._w2) and np.array_equal(parent._b2, child._b2)))
        learned.append(child)
    return learned, dict(seed=seed, draws=draws, retry=retry, trials=2 * size, updated=updated)
