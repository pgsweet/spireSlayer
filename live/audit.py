"""Read a local Spire Observer decision audit without opening the game."""

import argparse
from collections import Counter
import json
from pathlib import Path

from live.advisor import decode
from src.training import act_map
from src.training.room_choices import _coord
from src.training.storage import unique_fields


def _labels(frame):
    # Reconstruct the legal mask, including disabled full-belt potion pickups.
    decision, labels, commands = decode(frame)
    return {commands[key] if commands else key: labels[key] for key in decision.slots if key is not None}


def _preview_route(obs, key, route):
    """Validate the forecast against this offer without sampling a new plan."""
    index = obs["run"]["act_index"]
    if (obs["decision"]["kind"] != "map_choice" or not isinstance(route, list)
            or not 1 <= len(route) <= act_map.max_rows(index)
            or not all(isinstance(p, dict) and p.keys() == {"col", "row"} for p in route)):
        raise ValueError("Invalid map preview")
    rooms, edges, _, _ = act_map._graph(act_map._layout(obs["map"]["points"]), index)
    coords = list(map(_coord, route))
    col, row = coords[0]
    if (key != f"choose_map:{col}:{row}" or rooms.get(coords[-1]) != "Boss"
            or any(b not in edges[a] for a, b in zip(coords, coords[1:]))):
        raise ValueError("Disconnected map preview")
    return route


def _change(before, after):
    def deck(state):
        return Counter(c["model_id"] for c in state["deck"])

    return dict(gold=after["gold"] - before["gold"],
                cards_added=list((deck(after) - deck(before)).elements()),
                cards_removed=list((deck(before) - deck(after)).elements()),
                relics_added=list((Counter(after["relics"]) - Counter(before["relics"])).elements()),
                potions_before=before["potions"], potions_after=after["potions"])


def decisions(entries):
    """Pair requests with dispatches. Inventory differences are observations, not proof of cause."""
    current = session = None
    for index, entry in enumerate(entries):
        event = entry["event"]
        if event == "session":
            if index:
                raise ValueError("Unexpected session header")
            identity = ("update",) if "update" in entry else ("generation", "network")
            session = {k: entry[k] for k in ("run_id", *identity, "version")}
            continue
        if event == "navigation":
            if current is not None and current["dispatched"] is not None:
                current["navigation"].append(entry["label"])
            continue
        if event == "waiting_prompt":
            if current is not None:
                current.setdefault("waiting_prompts", []).append(entry["screen"])
            continue
        if event in ("offer", "pause"):
            if current is not None:
                if event == "offer" and current["dispatched"] is not None:
                    current["next_change"] = _change(visible, entry["frame"]["observation"]["visible"])
                elif event == "pause":
                    current["pause"] = entry.get("reason")
                yield current
                current = None
            if event == "pause":
                continue
            frame = entry["frame"]
            obs = frame["observation"]
            visible = obs["visible"]
            error = None
            try:
                labels = _labels(frame)
            except ValueError as exc:
                # An unsupported request can be followed by a pause, never a move.
                error, labels = str(exc), {}
            current = dict(session=session, request=entry["request"], act=obs["run"]["act_index"] + 1,
                           floor=visible["floor"], prompt=obs["decision"]["kind"],
                           energy=(obs.get("combat") or {}).get("energy"), offers=list(labels.values()),
                           preview=None, preview_id=None, dispatched=None, dispatched_id=None,
                           navigation=[], next_change=None, pause=None, error=error)
            continue
        if current is None or entry["request"] != current["request"] or entry["action_id"] not in labels:
            raise ValueError("Unknown request or action")
        key = entry["action_id"]
        if event == "preview" and current["preview_id"] is None:
            current["preview_id"] = key
            current["preview"] = labels[key]
            if entry.get("route") is not None:
                current["route"] = _preview_route(obs, key, entry["route"])
            if current["prompt"] == "map_choice" and "label" in entry:
                # Keep the exact HUD text separate from the validated single move.
                current["map_preview"] = entry["label"]
        elif event == "dispatch" and key == current["preview_id"] and current["dispatched_id"] is None:
            current["dispatched_id"] = key
            current["dispatched"] = labels[key]
        else:
            raise ValueError("Out-of-order preview or dispatch")
    if current is not None:
        yield current


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    args = parser.parse_args()
    with args.path.open(encoding="utf-8") as stream:
        for row in decisions(json.loads(line, object_pairs_hook=unique_fields) for line in stream):
            print(json.dumps(row, allow_nan=False))


if __name__ == "__main__":
    main()
