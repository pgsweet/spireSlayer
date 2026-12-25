"""Offline, fixed-width paired experiment. No changes to dashboard scheduling."""

from itertools import chain

from .. import act_training, act_worker


def paired_block(run_id, start, calibration, *, size=act_training.SIZE):
    """Return shuffled and easy-first pairs for one complete exposure block.

    Both arms share the first block of training matrices and the resulting
    population. Freeze that estimate for every later block. Each seed has
    exactly one fitness observation per network, so sums order means exactly.
    The estimate includes population drift during calibration and is specific
    to this run. It is not an independent measure of map difficulty.
    """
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
