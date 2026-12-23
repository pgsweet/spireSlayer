"""Descriptive counts from verified campaign transitions. Never used for selection."""

from collections import Counter, defaultdict
import re

from . import boss_stats
from .act_map import _ROWS
from .act_one import _require


_COUNTS = ("elite_offered", "elite_taken", "elite_forced",
           "relic_offered", "relic_taken", "relic_skipped", "shop_offered", "shop_bought")


class Metrics:
    """One accumulator per trial. Only publish its summary on a verified result."""

    def __init__(self):
        self.counts = dict.fromkeys(_COUNTS, 0)
        self.floors = []
        self.held = []
        self.bosses = []
        self._stock = set()
        self._pending = None

    def observe(self, previous, action, current):
        """Call after the pilot links the acknowledged action to the previous legal menu."""
        kind = action["kind"]
        if kind == "choose_map":
            index = previous["run"]["act_index"]
            if index == len(self.floors):
                self.floors.append([])
                self.held.append(set())
            # Snapshot before entering the room. A boss reward cannot explain that boss win.
            relics = previous["visible"]["relics"]
            self.floors[index].append(len(relics))
            self.held[index].update(relics)
            self._stock.clear()
            choices = {a["parameters"]["point_type"] for a in previous["decision"]["legal_actions"]}
            if choices == {"Elite"}:
                self.counts["elite_forced"] += 1
            elif "Elite" in choices:
                self.counts["elite_offered"] += 1
                self.counts["elite_taken"] += action["parameters"]["point_type"] == "Elite"
        elif kind in ("buy_shop", "leave_shop"):
            self._shop(previous, action)
        elif kind in ("choose_treasure", "skip_treasure", "choose_room_reward",
                      "leave_room_rewards", "choose_custom_reward", "skip_custom_rewards"):
            self._reward(previous["decision"]["legal_actions"], action)
        if self._pending is not None:
            self._confirm_purchase(current)

    def _shop(self, previous, action):
        # Repeated menus after other purchases should not multiply the same offer.
        for option in previous["decision"]["legal_actions"]:
            item = option["parameters"]
            if option["kind"] == "buy_shop" and item["entry_kind"] == "relic":
                key = item["entry_index"], item["model_id"]
                if key not in self._stock:
                    self._stock.add(key)
                    self.counts["shop_offered"] += 1
        item = action["parameters"]
        if item.get("entry_kind") == "relic":
            name = item["model_id"]
            self._pending = item["entry_index"], name, previous["visible"]["relics"].count(name)

    def _confirm_purchase(self, current):
        # A native purchase can pause for a prompt. An attempted purchase alone is not proof.
        slot, name, before = self._pending
        entries = (current.get("shop") or {}).get("entries", [])
        inventory = (current.get("visible") or {}).get("relics", [])
        sold = any(e["entry_index"] == slot and e.get("model_id") == name and e["stocked"] is False
                   for e in entries)
        if sold or inventory.count(name) > before:
            self.counts["shop_bought"] += 1
            self._stock.discard((slot, name))
            self._pending = None
        elif not (current.get("outstanding_choice") or current.get("outstanding_rewards")):
            self._pending = None

    def _reward(self, options, action):
        # Count each independent reward group only when resolved or left behind.
        # Several alternatives within one treasure or linked reward are one opportunity.
        kind, item = action["kind"], action["parameters"]
        if kind in ("choose_treasure", "skip_treasure"):
            offered = int(any(a["kind"] == "choose_treasure" for a in options))
            taken = kind == "choose_treasure"
        else:
            groups = {a["parameters"]["reward_index"] for a in options
                      if a["parameters"].get("reward_kind") == "relic"}
            offered = (len(groups) if kind in ("leave_room_rewards", "skip_custom_rewards")
                       else int(item["reward_index"] in groups))
            taken = item.get("reward_kind") == "relic"
        self.counts["relic_offered"] += offered
        self.counts["relic_taken"] += taken
        self.counts["relic_skipped"] += offered - taken

    def record_boss(self, frames):
        self.bosses.append(boss_stats.snapshot(frames))

    def summary(self):
        result = dict(self.counts, floors=[row.copy() for row in self.floors],
                      held=[sorted(items) for items in self.held])
        if self.bosses:
            result["bosses"] = self.bosses.copy()
        return result


def validate(metrics, acts=None):
    """Reject inconsistent counts, malformed inventory IDs and invalid floor coverage."""
    fields = {*_COUNTS, "floors", "held"}
    _require(isinstance(metrics, dict) and metrics.keys() in (fields, fields | {"bosses"})
             and all(type(metrics[k]) is int and metrics[k] >= 0 for k in _COUNTS)
             and metrics["elite_taken"] <= metrics["elite_offered"]
             and metrics["shop_bought"] <= metrics["shop_offered"]
             and metrics["relic_taken"] + metrics["relic_skipped"] == metrics["relic_offered"],
             "Invalid campaign counters")
    floors, held = metrics["floors"], metrics["held"]
    _require(isinstance(floors, list) and isinstance(held, list) and 1 <= len(floors) == len(held) <= 3
             and (acts is None or len(acts) == len(floors)), "Invalid campaign metric coverage")
    for counts, names in zip(floors, held):
        _require(isinstance(counts, list) and 1 <= len(counts) <= _ROWS
                 and all(type(n) is int and n >= 0 for n in counts)
                 and isinstance(names, list) and len(names) <= sum(counts)
                 and bool(names) == bool(max(counts))
                 and all(isinstance(r, str) and re.fullmatch(r"[A-Za-z0-9_.-]{1,128}", r) for r in names)
                 and names == sorted(set(names)), "Invalid observed relic inventory")
    _require(metrics["elite_offered"] + metrics["elite_forced"] <= sum(map(len, floors)),
             "Too many elite opportunities")
    if acts is not None:
        visits = sum(node["point_type"] == "Elite" for a in acts for node in a["route"])
        _require(all(len(a["route"]) == len(row) for a, row in zip(acts, floors))
                 and visits == metrics["elite_taken"] + metrics["elite_forced"],
                 "Campaign counters disagree with route")
    if "bosses" in metrics:
        boss_stats.validate(metrics["bosses"], acts)


def species_profiles(cases, members):
    """Group verified trials by lineage. Keep counts so a comparison can pool
    opportunities across many species without averaging percentages.
    """
    counters = ("elite_offered", "elite_taken", "relic_offered", "relic_taken", "shop_offered", "shop_bought")
    profiles = {}
    for identity in set(members):
        profiles[identity] = dict.fromkeys((*counters, "trials", "deck_cards", "bosses", "wins", "floors", "steps"), 0)
    for case in cases:
        _require("metrics" in case, "Missing species observations")
        row = profiles[members[case["network"]]]
        for name in counters:
            row[name] += case["metrics"][name]
        first = case["acts"][0]
        row["trials"] += 1
        row["deck_cards"] += len(case["deck"])
        row["bosses"] += first["route"][-1]["point_type"] == "Boss"
        row["wins"] += first["cleared"]
        row["floors"] += len(first["route"])
        row["steps"] += case["steps"]
    return profiles


def summarize(cases):
    """Aggregate completed, instrumented cases only. Legacy observations remain unknown."""
    totals = dict.fromkeys(_COUNTS, 0)
    visits, amounts = Counter(), Counter()
    relics = defaultdict(lambda: dict(acts=0, clears=0))
    trials = wins = 0
    for case in cases:
        if "metrics" not in case:
            continue
        data, acts = case["metrics"], case["acts"]
        validate(data, acts)
        trials += 1
        for key in _COUNTS:
            totals[key] += data[key]
        for i, stage in enumerate(acts):
            wins += stage["elites"]
            for row, amount in enumerate(data["floors"][i], 1):
                visits[i + 1, row] += 1
                amounts[i + 1, row] += amount
            for name in data["held"][i]:
                relics[name]["acts"] += 1
                relics[name]["clears"] += stage["cleared"]
    if not trials:
        return None
    floors = [dict(act=act, row=row, trials=n, mean_relics=round(amounts[act, row] / n, 2))
              for (act, row), n in sorted(visits.items())]
    return dict(totals, trials=trials, elite_wins=wins, floors=floors, bosses=boss_stats.summarize(cases),
                relics=[dict(model_id=name, **values) for name, values in sorted(relics.items())])
