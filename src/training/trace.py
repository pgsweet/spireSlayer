"""Offline evidence for one observed FirstBattle path, never a policy or simulator."""

import argparse
import json
import sys
from copy import deepcopy
from pathlib import Path

from src.knowledge.cards import CATALOG_BUILD, TITLES
from src.knowledge.offers import OFFER_TITLES
from .first_battle import OFFER_COUNT
from .observations import MAX_CARDS, encode_observation
from .storage import atomic_output


VERSION = 1


def _unique_fields(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("Duplicate JSON field")
    return obj


def _record_key(record):
    """Validate evidence and compare JSON types strictly (true is not 1)."""
    if (not isinstance(record, dict) or set(record) != {"catalog_build", "combat", "offers"}
            or record["catalog_build"] != CATALOG_BUILD):
        raise ValueError("Expected a decoded CLI record for the current catalog")
    offers = record["offers"]
    if offers is not None:
        if (record["combat"] is not None or not isinstance(offers, list)
                or len(offers) != OFFER_COUNT or any(t not in OFFER_TITLES for t in offers)
                or len(set(offers)) != OFFER_COUNT):
            raise ValueError("Expected distinct known opening offers")
    elif record["combat"] is not None:
        encode_observation(record)
    return json.dumps(record, sort_keys=True, allow_nan=False)


def _option_count(step, previous):
    phase = step["phase"]
    before = step["before"]
    if previous is None:
        if phase != "opening" or before["offers"] is None:
            raise ValueError("Start with the opening offers")
        return OFFER_COUNT
    combat = before["combat"]
    if phase == "follow_up":
        titles = step["titles"]
        if (previous["phase"] == "combat" or combat is not None or before["offers"] is not None
                or not isinstance(titles, list) or not 1 <= len(titles) <= MAX_CARDS
                or any(t not in TITLES for t in titles)):
            raise ValueError("Expected known follow-up card titles before combat")
        return len(titles)
    if phase != "combat" or combat is None:
        raise ValueError("Expected a combat decision")
    cards = combat["visible_cards"]
    if len(combat["visible_enemies"]) != 1 or any(c["definition"] is None for c in cards):
        raise ValueError("Expected a single enemy and identified cards")
    return len(cards) + 1  # End Turn is last, even for an empty hand.


class Trace:
    """Record manually verified masks, choices and observations in decision order."""

    def __init__(self, act: int = 1):
        if type(act) is not int or not 1 <= act <= 99:
            raise ValueError("Expected a positive one- or two-digit act number")
        self._act = act
        self._steps = []
        self._last_after = None
        self._result = None

    @property
    def result(self) -> bool | None:
        return self._result

    def record(self, phase: str, before: dict, legal: list[bool], choice: int,
               after: dict, *, titles: list[str] | None = None) -> None:
        """Use zero-based prompt indices. Only follow_up takes ordered titles."""
        step = dict(phase=phase, before=before, legal=legal, choice=choice, after=after)
        if titles is not None:
            step["titles"] = titles
        self._append(deepcopy(step))

    def _append(self, step):
        if self.result is not None:
            raise ValueError("Trace already finished")
        fields = {"phase", "before", "legal", "choice", "after"}
        if isinstance(step, dict) and step.get("phase") == "follow_up":
            fields.add("titles")
        if not isinstance(step, dict) or set(step) != fields:
            raise ValueError("Missing or unexpected decision fields")
        before = _record_key(step["before"])
        if self._last_after is not None and before != self._last_after:
            raise ValueError("Before record differs from the previous after record")
        count = _option_count(step, self._steps[-1] if self._steps else None)
        legal, choice = step["legal"], step["choice"]
        if (not isinstance(legal, list) or len(legal) != count
                or any(type(flag) is not bool for flag in legal)):
            raise ValueError(f"Expected {count} boolean legal flags")
        if type(choice) is not int or not 0 <= choice < count or not legal[choice]:
            raise ValueError("Expected a legal zero-based choice")
        self._last_after = _record_key(step["after"])
        self._steps.append(step)

    def finish(self, *, won: bool) -> None:
        if (self.result is not None or type(won) is not bool or not self._steps
                or self._steps[-1]["phase"] != "combat"):
            raise ValueError("Expected one confirmed boolean result after combat")
        self._result = won

    def replay(self, choices: list[int]) -> tuple[list[dict], bool]:
        """Return independent after records and the result only for an exact path."""
        if self.result is None:
            raise ValueError("Cannot replay an unfinished trace")
        if not isinstance(choices, list) or len(choices) != len(self._steps):
            raise ValueError("Expected one choice per recorded decision")
        for index, (choice, step) in enumerate(zip(choices, self._steps, strict=True)):
            if type(choice) is not int or choice != step["choice"]:
                raise ValueError(f"Diverged at decision {index}")
        return [deepcopy(step["after"]) for step in self._steps], self.result

    def save(self, path: str | Path) -> None:
        if not self._steps:
            raise ValueError("Cannot save an empty trace")
        data = dict(version=VERSION, act=self._act, steps=self._steps, result=self.result)
        with atomic_output(Path(path)) as temp:
            temp.write(json.dumps(data, allow_nan=False).encode("utf-8"))

    @classmethod
    def load(cls, path: str | Path) -> "Trace":
        data = json.loads(Path(path).read_text(encoding="utf-8-sig"),
                          object_pairs_hook=_unique_fields)
        if (not isinstance(data, dict) or set(data) != {"version", "act", "steps", "result"}
                or type(data["version"]) is not int or data["version"] != VERSION
                or not isinstance(data["steps"], list) or not data["steps"]):
            raise ValueError("Expected a nonempty version 1 trace")
        trace = cls(data["act"])
        for index, step in enumerate(data["steps"]):
            try:
                trace._append(step)
            except ValueError as error:
                raise ValueError(f"Decision {index}: {error}") from error
        if data["result"] is not None:
            trace.finish(won=data["result"])
        return trace


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Check one offline decision trace.")
    parser.add_argument("path", type=Path)
    parser.add_argument("--choices", type=int, nargs="+", help="replay this exact zero-based path")
    args = parser.parse_args(argv)
    try:
        trace = Trace.load(args.path)
        if args.choices is not None:
            trace.replay(args.choices)
    except (OSError, ValueError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    status = {None: "unfinished", True: "win", False: "loss"}[trace.result]
    print(f"Trace v{VERSION}, act {trace._act}, {len(trace._steps)} decisions: {status}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
