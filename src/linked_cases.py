"""Shared validation for frozen and trainable two-room simulator matrices."""

import re

from .training.linked_policy import CARDS
from tests.check_linked_population import BENCHMARK_NETWORKS as NETWORKS
from tests.linked_diagnostic import SEEDS


def _check(ok):
    if not ok:
        raise ValueError("Invalid linked trial matrix")


def validate_cases(cases, hashes, draws, complete, *, training=False):
    """Validate a two-room matrix without confusing a missing trial with a loss."""
    seen = set()
    _check(isinstance(cases, list))
    for case in cases:
        _check(isinstance(case, dict))
        extra = set()
        if training and case.get("card_taken") is not None:
            extra.add("card_upgrades")
            _check(type(case.get("card_upgrades")) is int and 0 <= case["card_upgrades"] <= 99)
        _check(set(case) == extra | {
            "network", "seed", "draw_seed", "steps", "targeted_plays", "card_taken",
            "enemy_points", "first_won", "second_won", "hp"})
        _check(all(type(case[k]) is int for k in (
            "network", "draw_seed", "steps", "targeted_plays", "enemy_points")))
        cell = (case["network"], case["seed"], case["draw_seed"])
        _check(cell[0] in NETWORKS and cell[1] in SEEDS and cell[2] in draws and cell not in seen)
        seen.add(cell)
        _check(0 <= case["targeted_plays"] <= case["steps"] <= 170
               and case["card_taken"] in (None, *CARDS) and type(case["first_won"]) is bool)
        first, second, hp = case["first_won"], case["second_won"], case["hp"]
        _check(isinstance(hp, list) and len(hp) == 1 + first
               and all(type(n) is int and 0 <= n <= 80 for n in hp)
               and (hp[0] > 0) == first and 0 <= case["enemy_points"] <= (4 if first else 3))
        if first:
            _check(type(second) is bool and (hp[1] > 0) == second)
        else:
            _check(second is None and case["card_taken"] is None)

    if complete:
        _check(len(seen) == len(NETWORKS) * len(SEEDS) * len(draws) and isinstance(hashes, dict)
               and set(hashes) == set(SEEDS) and all(isinstance(v, str) and re.fullmatch(
                   "[a-f0-9]{64}", v) for v in hashes.values()))
    else:
        _check(hashes is None)


def compact(case):
    keys = ("network", "seed", "draw_seed", "steps", "targeted_plays", "card_taken",
            "enemy_points", "first_won", "second_won")
    return {k: case[k] for k in keys} | {"hp": [f["hp"] for f in case["fights"]]}
