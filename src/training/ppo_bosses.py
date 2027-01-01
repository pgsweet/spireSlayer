"""Pool PPO boss visits without retaining campaign routes or entry decks."""

from collections import Counter, defaultdict

from . import boss_stats


def summarize(cases):
    """Collect exact totals from verified, valid campaigns in one batch."""
    groups = defaultdict(Counter)
    for case in cases:
        metrics = case.get("metrics")
        for index, stage in enumerate(case["acts"]):
            # The map names its boss even when the player died earlier.
            if stage["route"][-1]["point_type"] != "Boss":
                continue
            counts = groups[index + 1, stage["boss"]]
            counts["attempts"] += 1
            counts["wins"] += stage["cleared"]
            if metrics is None:
                continue
            # Map-entry relic counts predate the per-boss observations.
            counts["relics"] += metrics["floors"][index][-1]
            counts["relic_samples"] += 1
            if "bosses" in metrics:
                entry = metrics["bosses"][index]
                boss_stats.add_phases(counts, entry, stage["cleared"])
                counts["hp"] += entry["hp"]
                counts["deck"] += len(entry["cards"])
                counts["samples"] += 1
                if entry["damage_bp"] is not None:
                    counts["damage_bp"] += entry["damage_bp"]
                    counts["damage_samples"] += 1
    return dict(groups)


def _mean(total, count):
    return round(total / count, 2) if count else None


def combine(batches):
    """Return per-boss means, with damage expressed as percent of initial HP."""
    totals = defaultdict(Counter)
    for batch in batches:
        for key, counts in batch.items():
            totals[key].update(counts)
    rows = []
    for (act, boss), counts in totals.items():
        rows.append(dict(
            act=act, boss=boss, attempts=counts["attempts"], wins=counts["wins"],
            **boss_stats.phase_report(counts),
            samples=counts["samples"], relic_samples=counts["relic_samples"],
            damage_samples=counts["damage_samples"],
            hp=_mean(counts["hp"], counts["samples"]),
            deck=_mean(counts["deck"], counts["samples"]),
            relics=_mean(counts["relics"], counts["relic_samples"]),
            damage=_mean(counts["damage_bp"], 100 * counts["damage_samples"])))
    return sorted(rows, key=lambda row: (row["act"], -row["attempts"], row["boss"]))
