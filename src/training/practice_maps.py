"""Later-act practice for expanded V6 PPO, using completed training cases only."""

from collections import Counter
from functools import lru_cache
from hashlib import sha256

from .. import act_worker
from .act_one import _require

VERSION = "late-acts-v2"
WINDOW = 25
GAMES = 40
REVISITS = 16
_POOL = frozenset(act_worker.PPO_POOL)
_TRAINING = _POOL.union(act_worker.TRAINING_POOL)


def summary(cases):
    """Record only terminal boss/elite losses. The existing _late field covers reach."""
    losses = {2: [], 3: []}
    for case in cases:
        depth = len(case["acts"])
        if depth in losses and case["outcome"] == "death" and case["seed"] in _POOL:
            room = case["acts"][-1]["route"][-1]["point_type"]
            if room in ("Boss", "Elite"):
                losses[depth].append(case["seed"])
    return {"_practice": losses}


@lru_cache(maxsize=4)
def _shuffle(run, n, purpose):
    # All reserve rounds share the same permutations. Never cache the learner history.
    prefix = f"{VERSION}/{purpose}/{run}/{n}/".encode()
    return sorted(act_worker.PPO_POOL, key=lambda seed: sha256(prefix + seed.encode()).digest())


def maps(pool, run, n, retry, history):
    """Return 40 seeds for this round and the targeted prefix length of round zero."""
    _require(tuple(pool) == act_worker.PPO_POOL and type(run) is int and 0 < run < 2**52
             and type(n) is int and len(history) == n - 1
             and type(retry) is int and 0 <= retry <= act_worker.PPO_RESERVES, "Invalid practice schedule")
    recent = history[-WINDOW:]
    order = _shuffle(run, n, "practice")

    def candidates(act):
        reached = {seed for row in recent for seed in row["_late"][act]}
        losses = Counter(seed for row in recent for seed in row.get("_practice", {}).get(act, ()))
        _require(losses.keys() <= reached <= _TRAINING, "Invalid practice evidence")
        # Shuffle ties afresh each update. Further failures confer no extra priority.
        return sorted((s for s in order if s in reached), key=lambda s: losses[s] < 2)

    # Reserve half for each act, then transfer any unused slots to the other.
    deep = candidates(3)
    deep_set = set(deep)
    second = [s for s in candidates(2) if s not in deep_set]
    half = REVISITS // 2
    revisit = (deep[:half] + second + deep[half:])[:REVISITS]
    chosen = set(revisit)
    ordinary = [s for s in _shuffle(run, n, "uniform") if s not in chosen]
    start = retry * GAMES
    return (revisit + ordinary)[start:start + GAMES], len(revisit)
