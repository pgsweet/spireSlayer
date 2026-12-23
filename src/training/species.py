"""Campaign species. Persist the current classification and each group's offspring count.

Groups are in breeding order, with the overall champion first. Each surviving
group starts its contiguous block of children with an unmutated representative.
This lets a resumed job reclassify the children without storing extra models.
"""

from collections import Counter
from math import isqrt

import numpy as np

from . import act_genetics as genetics, evolution


SIZES = (25, 50, 100)
DEFAULT_SIZE = 50
PROTECTION = 10
_WINDOW = 10
_DISTANCE = 0.06
_SPLIT_SIZE = 8


def _require(condition):
    if not condition:
        raise ValueError("Invalid campaign species state")


def _samples(population):
    # Stratify across layers so a large input matrix cannot hide the output
    # weights or item embeddings. Sample the same positions on every network.
    layers = []
    for arrays in zip(*(p._parameters() for p in population), strict=True):
        size = arrays[0].size
        indices = np.linspace(0, size - 1, min(size, 256), dtype=int)
        layers.append(np.stack([a.flat[indices] for a in arrays]))
    return np.concatenate(layers, axis=1)


def _distances(samples, anchor):
    return np.mean((samples - samples[anchor]) ** 2, axis=1)


def _classify(population, previous):
    samples = _samples(population)
    if previous is None:
        # Farthest-first founders. Keep enough candidates for each family
        # in the initial, usually unrelated random population.
        distances = [_distances(samples, 0)]
        while len(distances) < isqrt(len(population)):
            nearest = np.min(distances, axis=0)
            remote = int(nearest.argmax())
            if nearest[remote] <= _DISTANCE ** 2:
                break
            distances.append(_distances(samples, remote))
        members = (np.argmin(distances, axis=0) + 1).tolist()
        return members, dict.fromkeys(range(1, len(distances) + 1))

    members, branches = [], {}
    active = sum(g["offspring"] > 0 for g in previous["groups"])
    for group in previous["groups"]:
        count = group["offspring"]
        family = [group["id"]] * count
        # Reserve enough capacity for protected branches even if many
        # established lineages shrink to a single remaining individual.
        age = previous["generation"] - group["born"] + 1
        if count >= _SPLIT_SIZE and age >= PROTECTION and active + len(branches) < len(population) // 2:
            # Split around the surviving representative and a distant child.
            # One unusually noisy mutant alone cannot found a branch.
            block = samples[len(members):len(members) + count]
            near = _distances(block, 0)
            remote = int(near.argmax())
            if near[remote] > _DISTANCE ** 2:
                branch = np.flatnonzero(_distances(block, remote) < near)
                if 2 <= len(branch) <= count - 2:
                    new_id = previous["next_id"] + len(branches)
                    branches[new_id] = group["id"]
                    for slot in branch:
                        family[slot] = new_id
        members.extend(family)
    return members, branches


def _percentiles(scores):
    # Record percentile ranks in basis points and average ties. The common
    # map count cancels even when adaptive runs change trial counts.
    counts = Counter(scores)
    points = {}
    below = 0
    for score in sorted(counts):
        points[score] = round(5000 * (2 * below + counts[score] - 1) / (len(scores) - 1))
        below += counts[score]
    return points


def _advance(previous, points, generation):
    if previous is None:
        return [points], 1.0
    ranks = (previous["ranks"] + [points])[-_WINDOW:]
    temperature = previous["temperature"]
    age = generation - previous["born"] + 1
    half = _WINDOW // 2
    if age >= _WINDOW and age % half == 0:
        improving = sum(ranks[half:]) > sum(ranks[:half])
        temperature = round(min(2.0, max(0.5, temperature * (0.8 if improving else 1.25))), 6)
    return ranks, temperature


def _allocate(groups, size, generation):
    # Fitness sharing uses a mean, not a sum. Cube the rolling percentile
    # to give consistently stronger families more seats. Highest averages
    # apportion the remaining slots, allowing weak mature families to vanish.
    seats = [2 if generation - g["born"] < PROTECTION else int(i == 0)
             for i, g in enumerate(groups)]
    weights = [(sum(g["ranks"]) / len(g["ranks"])) ** 3 for g in groups]
    for _ in range(size - sum(seats)):
        i = max(range(len(groups)), key=lambda j: weights[j] / (seats[j] + 1))
        seats[i] += 1
    return seats


def _child(population, parents, temperature, rng, *, bonus=1.0):
    choice = rng.random()
    if choice < 0.2 and len(parents) > 1:
        a, b = rng.choice(parents, size=2, replace=False)
        return genetics._crossover(population[a], population[b], rng), "crossover"
    kind = "large" if choice >= 0.7 else "small"
    rate, strength = genetics._MUTATIONS[kind]
    if kind == "small" and bonus > 1 and len(parents) > 1:
        weights = np.ones(len(parents))
        weights[0] = bonus
        parent = population[rng.choice(parents, p=weights / weights.sum())]
    else:
        parent = population[parents[rng.integers(len(parents))]]
    return parent.clone(rng=rng, mutation_rate=rate, mutation_strength=strength * temperature), kind


def evolve(population, scores, *, rng, generation, width, previous=None, bonus=1.0, archive=False):
    """Breed only from the top half (rounded up) of each species."""
    size = len(population)
    _require(bonus in (1.0, 1.5, 2.0, 4.0))
    _require(size in SIZES and size == len(scores) and isinstance(rng, np.random.Generator))
    widths = genetics.CAMPAIGN_WIDTHS if archive else genetics.WIDTHS
    _require(type(width) is int and width in widths and type(generation) is int and generation > 0)
    _require(all(type(s) is tuple and len(s) == 2 and genetics._valid_score(*s) for s in scores))
    if generation == 1:
        _require(previous is None)
    else:
        validate(previous, size, generation - 1, archive=archive)
    genetics._topology(population)
    ranked = evolution._rank(scores, rng)
    members, branches = _classify(population, previous)
    old = {g["id"]: g for g in previous["groups"]} if previous else {}
    points = _percentiles(scores)
    families = {}
    for slot in ranked:
        families.setdefault(members[slot], []).append(slot)
    groups = []
    for identity, slots in families.items():
        prior = old.get(identity)
        value = round(sum(points[scores[i]] for i in slots) / len(slots))
        ranks, temperature = _advance(prior, value, generation)
        groups.append(dict(id=identity, size=len(slots), ranks=ranks, temperature=temperature,
                           born=prior["born"] if prior else generation,
                           parent=prior["parent"] if prior else branches[identity]))
    children, origins = [], []
    for group, count in zip(groups, _allocate(groups, size, generation), strict=True):
        group["offspring"] = count
        if count:
            slots = families[group["id"]]
            parents = slots[:(len(slots) + 1) // 2]
            children.append(population[parents[0]].clone(rng=rng))
            origins.append("elite")
            for _ in range(count - 1):
                # Only the overall winner's family gets the breakthrough bonus.
                child, kind = _child(population, parents, group["temperature"], rng,
                                     bonus=bonus if parents[0] == ranked[0] else 1.0)
                children.append(child)
                origins.append(kind)
    record = dict(generation=generation, members=members, groups=groups, next_origins=origins,
                  origins=previous["next_origins"].copy() if previous else ["random"] * size,
                  next_id=(previous["next_id"] if previous else 1) + len(branches))
    validate(record, size, generation, previous, archive=archive)
    return children, record


def validate(record, size, generation, previous=None, *, archive=False):
    """Check a stored generation, including lineage continuity on ordered reload."""
    _require(type(size) is int and size in SIZES and type(generation) is int and generation > 0)
    _require(type(record) is dict and set(record) == {
        "generation", "members", "origins", "groups", "next_id", "next_origins"})
    _require(type(record["generation"]) is int and record["generation"] == generation)
    _require(type(record["next_id"]) is int and 1 < record["next_id"] <= size * generation + 1)
    for key in ("members", "origins", "next_origins"):
        _require(type(record[key]) is list and len(record[key]) == size)
    _require(all(type(i) is int and 0 < i < record["next_id"] for i in record["members"]))
    kinds = ("elite", "small", "large", "crossover")
    migrants = ("archive tiny", "archive small", "explore") if archive else ()
    _require(all(k in (("random",) if generation == 1 else kinds + migrants) for k in record["origins"]))
    counts = Counter(record["members"])
    groups = record["groups"]
    _require(type(groups) is list and len(counts) == len(groups) <= size // 2)
    old = {}
    if previous is not None:
        _require(generation == previous["generation"] + 1 and record["origins"] == previous["next_origins"])
        old = {g["id"]: g for g in previous["groups"]}
    seen = set()
    offset = 0
    for g in groups:
        _require(type(g) is dict and set(g) == {
            "id", "parent", "born", "size", "temperature", "ranks", "offspring"})
        _require(all(type(g[k]) is int for k in ("id", "size", "born", "offspring")))
        identity, born, parent = g["id"], g["born"], g["parent"]
        _require(identity not in seen and counts[identity] == g["size"] > 0 and 1 <= born <= generation)
        seen.add(identity)
        _require(parent is None if born == 1 else type(parent) is int and 0 < parent < identity)
        _require(type(g["ranks"]) is list and len(g["ranks"]) == min(_WINDOW, generation - born + 1))
        _require(all(type(p) is int and 0 <= p <= 10000 for p in g["ranks"]))
        _require(type(g["temperature"]) is float and 0.5 <= g["temperature"] <= 2.0)
        if born == generation or previous is not None:
            prior = old.get(identity)
            _require((born == generation) == (prior is None))
            if prior:
                _require((parent, born) == (prior["parent"], prior["born"]))
            _require((g["ranks"], g["temperature"]) == _advance(prior, g["ranks"][-1], generation))
        count = g["offspring"]
        _require(0 <= count <= size - offset)
        if count:
            _require(record["next_origins"][offset] == "elite")
            allowed = kinds[1:] if g["size"] > 2 else ("small", "large")
            _require(all(k in allowed + migrants for k in record["next_origins"][offset + 1:offset + count]))
        offset += count
    _require(offset == size and [g["offspring"] for g in groups] == _allocate(groups, size, generation))
    if generation == 1:
        _require(record["next_id"] == len(groups) + 1 and len(groups) <= isqrt(size))
    elif previous is not None:
        splits = {g["parent"]: g["id"] for g in groups if g["born"] == generation}
        expected = set(range(previous["next_id"], record["next_id"]))
        _require(record["next_id"] >= previous["next_id"] and
                 set(splits.values()) == seen - old.keys() == expected)
        offset = 0
        for identity, prior in old.items():
            count = prior["offspring"]
            block = record["members"][offset:offset + count]
            branch = splits.get(identity)
            if branch is not None:
                _require(count >= _SPLIT_SIZE and generation - prior["born"] >= PROTECTION and
                         2 <= block.count(branch) <= count - 2)
            if block:
                _require(block[0] == identity and set(block) <= {identity, branch})
            offset += count
