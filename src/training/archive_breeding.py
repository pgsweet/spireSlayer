"""Reserve mutations of qualified champions without displacing family representatives."""

from itertools import cycle, islice

from . import act_genetics, champion_archive, species


def _guarantee(prior, candidate):
    """Total descendants including the exact champion, in a population of 50."""
    bonus = champion_archive.breakthrough(prior, candidate)
    if bonus != 4.0:
        return {1.0: 0, 1.5: 3, 2.0: 5}[bonus]
    record = champion_archive.top(prior)[0]["qualification"]["fitness"]
    score = candidate["qualification"]["fitness"]
    return 12 if record > 0 and score * 10 >= record * 11 else 7


def _parents(history, size):
    """Plan archive mutations from immutable training evidence, including on resume."""
    leaders = champion_archive.top(history)
    if len(leaders) < champion_archive.CAPACITY:
        return []
    retained = {row["generation"] for row in leaders}
    current = history[-1]
    reserved = []
    excluded = set()
    # Newer breakthroughs take priority when several guarantees overlap.
    # Never reload an evicted model or refresh a bonus for a repeated winner.
    limit = 12 * size // 50
    for age, row in enumerate(reversed(history[-3:])):
        if row["generation"] not in retained:
            continue
        count = _guarantee(history[:row["generation"] - 1], row)
        if not count:
            continue
        excluded.add(row["generation"])
        scale = 50 * (2 ** age)
        descendants = (count * size + scale - 1) // scale
        if row["_model_hash"] == current["_model_hash"]:
            descendants -= 1  # Slot zero is already the exact champion.
            limit -= 1
        reserved.extend([row] * descendants)

    # Rotate the remaining leaders so even five seats cover all ten over time.
    # Never give an active record holder extra slots through the rotation.
    others = [row for row in leaders if row["generation"] not in excluded]
    start = current["generation"] % len(others)
    extra = max(0, size // 5 - len(reserved))
    reserved.extend(islice(cycle(others), start, start + extra))
    return reserved[:limit]


def apply(children, lineage, history, *, rng, load):
    """Return a new population and lineage. The caller verifies loaded archive identities.

    Slots remain grouped by receiving species. Prefer the source family, but
    allow migration into other families, including after the source dies out.
    A failed load leaves the original offspring and lineage untouched.
    """
    size = len(children)
    if not history or lineage["generation"] != len(history) or history[-1]["generation"] != len(history):
        raise ValueError("Expected archive history through the current generation")
    result = children.copy()
    origins = lineage["next_origins"].copy()
    family = [group["id"] for group in lineage["groups"] for _ in range(group["offspring"])]
    elite = {family[i]: i for i, kind in enumerate(origins) if kind == "elite"}
    available = [i for i, kind in enumerate(origins) if kind != "elite"]
    rng.shuffle(available)
    parents = _parents(history, size)
    models = {history[-1]["generation"]: children[0]}
    for index, row in enumerate(parents):
        generation = row["generation"]
        if generation not in models:
            models[generation] = load(generation)
            act_genetics._topology([children[0], models[generation]])
        source = family[0] if generation == len(history) else row["species_id"]
        slot = next((i for i in available if family[i] == source), available[0])
        available.remove(slot)
        rate, strength = act_genetics._MUTATIONS["small"]
        tiny = index % 2 == 0
        result[slot] = models[generation].clone(rng=rng, mutation_rate=rate,
                                                 mutation_strength=strength / 4 if tiny else strength)
        origins[slot] = "archive tiny" if tiny else "archive small"

    # Use broad mutations of local elites for exploration, even during warmup.
    rate, strength = act_genetics._MUTATIONS["large"]
    for slot in available[:(size + 5) // 10]:
        result[slot] = children[elite[family[slot]]].clone(
            rng=rng, mutation_rate=rate, mutation_strength=1.5 * strength)
        origins[slot] = "explore"
    record = dict(lineage, next_origins=origins)
    species.validate(record, size, len(history), archive=True)
    return result, record
