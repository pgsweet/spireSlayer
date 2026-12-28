"""Compare one randomized prompt per selected campaign. No live input or learning."""

import argparse
from collections import Counter
from copy import deepcopy
import json
from pathlib import Path
from statistics import mean

from live.advisor import PPOActor, advise
from src import act_worker
from src.training import counterfactual as cf
from src.training.act_one import _require
from tests import analyze_learning as learning, analyze_survival as survival


def _outcomes(rows, left, right):
    # Fitness is in integer tenths. Use all pairs, including equal outcomes.
    return {"pairs": len(rows),
            f"{left}_higher": sum(d > 0 for d, _, _ in rows),
            f"{right}_higher": sum(d < 0 for d, _, _ in rows),
            "ties": sum(d == 0 for d, _, _ in rows),
            f"mean_{right}_minus_{left}": -mean(d for d, _, _ in rows) / 10 if rows else None,
            f"{left}_cleared_current_act": sum(a for _, a, _ in rows),
            f"{right}_cleared_current_act": sum(b for _, _, b in rows)}


def breakdown(pairs):
    rests = {"full": [], "injured": []}
    fights = {2: [], 3: []}
    rooms = {2: {}, 3: {}}
    other = 0
    for pair in pairs:
        row = pair["details"]
        act, hp, maximum = row["act"], row["hp"], row["maximum"]
        a, b = row["chosen"], row["alternative"]
        x, y, delta = row["clears"], row["other_clears"], pair["delta"]
        _require(all(type(n) is int for n in (act, hp, maximum, x, y, delta))
                 and 1 <= act <= 3 and 0 < hp <= maximum and a != b
                 and act - 1 <= x <= 3 and act - 1 <= y <= 3, "Invalid paired outcomes")
        if pair["kind"] == "combat_action":
            _require(act in fights and row["fight"] in (0, 1) and row["other_fight"] in (0, 1),
                     "Unexpected combat outcome")
            fights[act].append((delta, x >= act, y >= act))
            visits = rooms[act].setdefault(row["room"], Counter())
            visits["pairs"] += 1
            visits["original_only_survived"] += int(row["fight"] > row["other_fight"])
            visits["alternative_only_survived"] += int(row["fight"] < row["other_fight"])
            visits["both_survived"] += int(row["fight"] and row["other_fight"])
            visits["both_lost"] += int(not row["fight"] and not row["other_fight"])
            continue
        _require(pair["kind"] == "rest_choice", "Unexpected prompt")
        if {a, b} != {"choose_rest:HEAL", "choose_rest:SMITH"}:
            other += 1
            continue
        if a == "choose_rest:SMITH":
            delta, x, y = -delta, y, x
        rests["full" if hp == maximum else "injured"].append((delta, x >= act, y >= act))
    return dict(rest={k: _outcomes(v, "heal", "smith") for k, v in rests.items()}, other_rest_pairs=other,
                combat={k: _outcomes(v, "original", "alternative") for k, v in fights.items()}, rooms=rooms)


def rest_frames(logs):
    """Use only completed historical bindings offering exactly Heal and Smith."""
    frames = []
    _require(len(set(p.resolve() for p in logs)) == len(logs), "Duplicate observer input")
    for log in logs:
        pending = {}
        with log.open(encoding="utf-8") as events:
            for line in events:
                event = json.loads(line)
                if event["event"] == "offer":
                    frame = event["frame"]
                    obs = frame["observation"]
                    if obs["decision"]["kind"] != "rest_choice":
                        continue
                    choices = sorted(x["option_id"] for x in obs["rest_site"]["options"] if x["enabled"])
                    if choices == ["HEAL", "SMITH"]:
                        _require(frame["command_ids"] == choices, "Unconfirmed rest bindings")
                        pending[event["request"]] = frame
                elif event["event"] == "dispatch" and event["request"] in pending:
                    frame = pending.pop(event["request"])
                    _require(event["action_id"] in frame["command_ids"], "Unconfirmed rest dispatch")
                    frames.append(frame)
    return frames


def sensitivity(model, frames):
    """Perturb visible HP offline, holding every other field fixed across actors."""
    actor = PPOActor(0, 0, model)
    probs = dict(quarter=[], one_short=[], full=[])
    for original in frames:
        f = deepcopy(original)
        state = f["observation"]["visible"]
        maximum = state["max_hp"]
        _require(maximum > 1, "Unexpected maximum HP")
        for name, hp in zip(probs, (max(1, maximum // 4), maximum - 1, maximum), strict=True):
            state["current_hp"] = hp
            actions = {r["action_id"]: r["probability"] for r in advise(actor, f)}
            _require(actions.keys() == {"HEAL", "SMITH"}, "Unexpected rest predictions")
            probs[name].append(actions["HEAL"])
    return {k: mean(v) for k, v in probs.items()}


def analyze(folder, logs):
    info, actors, histories = learning.learners(folder, rate_only=True, include_prompts=True)
    run = info["run"]
    panels, training = {}, {}
    for name, actor in actors.items():
        panels[run, name] = {(area, seed): case for area in act_worker.MIXED_AREAS
                             for seed, case in learning.panel_cases(folder, area, name, actor).items()}
        if name != "source":
            records = histories[name]
            survival.training_pairs(run, records)
            training[name] = learning._training(records)
    pairs = []
    slots = cf.PROMPTS_PER_AREA * len(act_worker.MIXED_AREAS)
    for row in histories["prompts"]:
        _require(len(row["pairs"]) <= row["reached"] <= slots, "Invalid pair count")
        seen = set()
        for p in row["pairs"]:
            slot = p["slot"]
            _require(type(slot) is int and 0 <= slot < slots and slot not in seen, "Invalid pair slot")
            seen.add(slot)
            case = row["cases"][slot]
            plan = cf.target(case[1])
            details = p["details"]
            _require(p["kind"] == plan.kind and details["clears"] == case[4] and details["other_trace"] != case[2]
                     and case[3] - details["other_fitness"] == p["delta"]
                     and (plan.act is None or details["act"] == plan.act + 1), "Mismatched intervention")
            pairs.append(p)
    frames = rest_frames(logs)
    _require(not logs or frames, "No complete rest dispatches")
    return dict(training=training, pairs=breakdown(pairs), frozen=survival.compare(panels),
                rest_probes=len(frames),
                heal_probability={k: sensitivity(m, frames) for k, m in actors.items()} if frames else {})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--observer", type=Path, nargs="+", default=[], help="Completed local JSONL sessions")
    args = parser.parse_args()
    print(json.dumps(analyze(args.folder, args.observer), indent=2, allow_nan=False))
