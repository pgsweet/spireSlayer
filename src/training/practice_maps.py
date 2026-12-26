"""Later-act practice for expanded V6 and V7 PPO, using completed training cases only."""

from collections import Counter
from functools import lru_cache
from hashlib import sha256

from .. import act_worker
from .act_one import _require

VERSION = "late-acts-v2"
COMBAT_VERSION = "late-acts-v3"
COMBAT_REVISITS = 8
WINDOW = 25
GAMES = 40
REVISITS = 16
_POOL = frozenset(act_worker.COMBAT_POOL)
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
def _shuffle(run, n, purpose, combat):
    # All reserve rounds share the same permutations. Never cache the learner history.
    version = COMBAT_VERSION if combat else VERSION
    prefix = f"{version}/{purpose}/{run}/{n}/".encode()
    pool = act_worker.COMBAT_POOL if combat else act_worker.PPO_POOL
    return sorted(pool, key=lambda seed: sha256(prefix + seed.encode()).digest())


def maps(pool, run, n, retry, history):
    """Return 40 seeds for this round and the targeted prefix length of round zero."""
    combat = tuple(pool) == act_worker.COMBAT_POOL
    _require((combat or tuple(pool) == act_worker.PPO_POOL) and type(run) is int and 0 < run < 2**52
             and type(n) is int and len(history) == n - 1
             and type(retry) is int and 0 <= retry <= act_worker.PPO_RESERVES, "Invalid practice schedule")
    recent = history[-WINDOW:]
    order = _shuffle(run, n, "practice", combat)

    def candidates(act):
        reached = {seed for row in recent for seed in row["_late"][act]}
        losses = Counter(seed for row in recent for seed in row.get("_practice", {}).get(act, ()))
        allowed = _TRAINING if combat else frozenset(act_worker.PPO_POOL + act_worker.TRAINING_POOL)
        _require(losses.keys() <= reached <= allowed, "Invalid practice evidence")
        # Shuffle ties afresh each update. Further failures confer no extra priority.
        return sorted((s for s in order if s in reached), key=lambda s: losses[s] < 2)

    deep = candidates(3)
    if combat:
        revisit = deep[:COMBAT_REVISITS]
    else:
        # V6 reserves half for each act and transfers unused slots to the other.
        deep_set = set(deep)
        second = [s for s in candidates(2) if s not in deep_set]
        half = REVISITS // 2
        revisit = (deep[:half] + second + deep[half:])[:REVISITS]
    chosen = set(revisit)
    ordinary = [s for s in _shuffle(run, n, "uniform", combat) if s not in chosen]
    start = retry * GAMES
    return (revisit + ordinary)[start:start + GAMES], len(revisit)
