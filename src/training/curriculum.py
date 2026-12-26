"""Reward-opportunity scheduling and the separate fixed-width paired experiment."""

from hashlib import sha256
from itertools import chain, product

from .. import act_worker
from . import species
from .act_one import _require

CALIBRATION = len(act_worker.TRAINING_POOL) // 2
LAST_GENERATION = 100


def calibrate(run_id, batches, *, size):
    """Freeze totals by training-pool position from ten validated campaign batches.

    Every seed has the same number of trials. These counts estimate exposure
    for this evolving population, not the value of any action or reward.
    """
    from ..act_training import seed_pair

    _require(type(size) is int and size in species.SIZES and isinstance(batches, (list, tuple))
             and len(batches) == CALIBRATION, "Expected a complete curriculum calibration")
    totals = dict.fromkeys(act_worker.TRAINING_POOL, 0)
    for generation, cases in enumerate(batches, 1):
        missing = set(product(seed_pair(run_id, generation), range(size)))
        _require(isinstance(cases, list) and len(cases) == len(missing), "Incomplete curriculum batch")
        for case in cases:
            _require(isinstance(case, dict) and isinstance(case.get("metrics"), dict)
                     and isinstance(case.get("seed"), str) and type(case.get("network")) is int
                     and (case["seed"], case["network"]) in missing, "Unexpected curriculum trial")
            missing.remove((case["seed"], case["network"]))
            count = case["metrics"].get("reward_fights")
            _require(type(count) is int and type(case.get("fights")) is int and 0 <= count <= case["fights"],
                     "Invalid reward opportunity count")
            totals[case["seed"]] += count
    return tuple(totals.values())


def reward_pair(run_id, generation, counts):
    """Six cycles of five focus pairs and ten ordinary pairs, then retire.

    Shuffle before breaking ties. Shuffle the chosen half as well, so two
    highly ranked seeds need not share every draw. With no measured
    difference preserve the original schedule exactly.
    """
    from ..act_training import seed_pair

    pool = act_worker.TRAINING_POOL
    _require(type(generation) is int and CALIBRATION < generation <= LAST_GENERATION,
             "Outside the reward curriculum")
    _require(isinstance(counts, (tuple, list)) and len(counts) == len(pool)
             and all(type(n) is int and n >= 0 for n in counts), "Invalid opportunity totals")
    if len(set(counts)) == 1:
        return seed_pair(run_id, generation)
    focus = CALIBRATION // 2
    cycle, offset = divmod(generation - CALIBRATION - 1, CALIBRATION + focus)
    if offset >= focus:
        return seed_pair(run_id, (cycle + 1) * CALIBRATION + 1 + offset - focus)

    prefix = f"reward-fights-v1:{run_id}:{cycle}:".encode()
    shuffled = sorted(pool, key=lambda seed: sha256(prefix + seed.encode()).digest())
    totals = dict(zip(pool, counts, strict=True))
    chosen = set(sorted(shuffled, key=totals.__getitem__, reverse=True)[:2 * focus])
    order = tuple(seed for seed in shuffled if seed in chosen)
    return order[2 * offset:2 * offset + 2]


def paired_block(run_id, start, calibration, *, size=act_worker.NETWORKS):
    """Return shuffled and easy-first pairs for one complete exposure block.

    Both arms share the first block of training matrices and the resulting
    population. Freeze that estimate for every later block. Each seed has
    exactly one fitness observation per network, so sums order means exactly.
    The estimate includes population drift during calibration and is specific
    to this run. It is not an independent measure of map difficulty.
    """
    from .. import act_training

    pool = act_worker.TRAINING_POOL
    length = len(pool) // 2
    if (type(start) is not int or start <= length or (start - 1) % length
            or start + length - 1 > act_training.LIMIT or len(calibration) != length):
        raise ValueError("Expected one shared calibration block and a later aligned block")

    totals = dict.fromkeys(pool, 0)
    for generation, cases in enumerate(calibration, 1):
        if not cases or not all(isinstance(c, dict) and "acts" in c and "draw" in c for c in cases):
            raise ValueError("Expected complete campaign trials")
        seeds = act_training.seed_pair(run_id, generation)
        act_training.evaluate(run_id, generation, cases, seeds=seeds, size=size)
        for case in cases:
            totals[case["seed"]] += case["fitness"]

    baseline = tuple(act_training.seed_pair(run_id, n) for n in range(start, start + length))
    # Stable sort leaves equal scores in the baseline's shuffled order.
    ordered = sorted(chain.from_iterable(baseline), key=totals.__getitem__, reverse=True)
    return baseline, tuple(zip(ordered[::2], ordered[1::2], strict=True))
