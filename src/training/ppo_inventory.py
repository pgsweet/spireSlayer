"""Descriptive PPO counts from saved campaigns. No raw trajectories or map IDs."""

from collections import Counter, defaultdict
from dataclasses import asdict, dataclass

from . import ppo_bosses
from tests.check_linked import STARTER_CARDS, STARTER_RELICS


@dataclass(slots=True)
class _Item:
    games: int = 0
    gained: int = 0
    act3: int = 0
    wins: int = 0
    held: int = 0
    copies: int = 0
    upgraded: int = 0

    def add(self, row):
        self.games += row.games
        self.gained += row.gained
        self.act3 += row.act3
        self.wins += row.wins
        self.held += row.held
        self.copies += row.copies
        self.upgraded += row.upgraded


def _record(items, gained, final, case):
    for name, amount in gained.items():
        row = items[name]
        row.gained += amount
        row.games += 1
        row.act3 += len(case["acts"]) == 3
        row.wins += case["outcome"] == "victory"
    for name, amount in final.items():
        row = items[name]
        row.held += 1
        row.copies += amount


def summarize(cases):
    """One verified batch. These are lower bounds, not reward menu picks."""
    cards, relics = defaultdict(_Item), defaultdict(_Item)
    for case in cases:
        metrics = case.get("metrics", {})
        # Count increases in copies by identity. An upgrade alone is not an addition.
        previous = STARTER_CARDS
        gains = Counter()
        final = Counter(card["model_id"] for card in case["deck"])
        snapshots = [Counter(entry["cards"]) for entry in metrics.get("bosses", ())]
        for deck in (*snapshots, final):
            for name, copies in deck.items():
                increase = copies - previous.get(name, 0)
                if increase > 0:
                    gains[name] += increase
            previous = deck
        _record(cards, gains, final, case)
        for card in case["deck"]:
            if card["upgrades"]:
                cards[card["model_id"]].upgraded += 1

        # Held lists are unions over room entries. Repeated sightings do not
        # establish a second pickup. The final inventory can prove extra copies.
        final = Counter(case["relics"])
        seen = final.copy()
        for names in metrics.get("held", ()):
            for name in names:
                seen.setdefault(name, 1)
        _record(relics, seen - Counter(STARTER_RELICS), final, case)
    return dict(games=len(cases), cards=dict(cards), relics=dict(relics), bosses=ppo_bosses.summarize(cases))


def combine(batches):
    """Pool unrounded totals only when the browser requests a report."""
    def items(field):
        totals = defaultdict(_Item)
        for batch in batches:
            for name, row in batch[field].items():
                totals[name].add(row)
        return [dict(name=name, **asdict(row)) for name, row in sorted(totals.items())]

    return dict(games=sum(b["games"] for b in batches), cards=items("cards"), relics=items("relics"),
                bosses=ppo_bosses.combine(b["bosses"] for b in batches))
