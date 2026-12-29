"""Exhaust all legal alternatives to observed last-energy Defends. Offline evidence only."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path

from src import act_worker, benchmark_worker as bridge, campaign, ppo_checkpoint as store
from src.training import act_policy, decision_stats, ppo, rollout
from src.training.act_one import _require
from tests.check_divine_catalog import RUNS


class Fork:
    """Capture prefixes on the base run and change one verified choice on a replay."""

    def __init__(self, index=None, expected=None, alternative=None):
        self.index = index
        self.expected = expected
        self.alternative = alternative
        self.changed = False
        self.prefixes = {}

    def matches(self, index, act, kind, obs, route):
        self.cursor = index
        return kind == "combat_action" and (self.index is None or index == self.index)

    def choose(self, trace, slots, action):
        prefix = trace.hexdigest(), tuple(slots), action
        if self.index is None:
            self.prefixes[self.cursor] = prefix
            return action
        _require(not self.changed and self.cursor == self.index and self.expected == prefix
                 and self.alternative is not None and self.alternative in slots and self.alternative != action,
                 "Divergent or illegal turn replay")
        self.changed = True
        return self.alternative


def targets(path, labels):
    """Read the same completed-turn counters as the dashboard. No policy or learner receives these."""
    result = {}
    for i, (row, outcome) in enumerate(zip(path, labels, strict=True)):
        frame, selected, _ = row
        if (frame["observation"]["decision"]["kind"] == "combat_action"
                and frame["observation"]["combat"]["energy"] == 1
                and decision_stats.count([row], [outcome])["strict_defend"]):
            result[i] = [a["action_id"] for a in frame["legal_actions"] if a["action_id"] != selected]
    return result


def _measure(case, row, label, recorder, index, probabilities):
    frame, selected, _ = row
    obs = frame["observation"]
    option = next(a for a in frame["legal_actions"] if a["action_id"] == selected)
    name = option["kind"]
    if name == "play_card":
        p = option["parameters"]
        name = next(c["model_id"] for pile in obs["combat"]["piles"] for c in pile["cards"]
                    if c["net_id"] == p["card_id"] and c["instance_id"] == p["instance_id"])
    # The end of a turn may already include victory healing. Compare the
    # same fight boundary on both branches, even when one takes longer.
    _, _, _, hp, maximum = next(end for end in recorder._ends if end[0] > index)
    _require(hp / maximum == label[3], "Conflicting fight HP")
    _, turn_hp, remaining = recorder.rows[index][4]
    return dict(action=selected, kind=name, probability=probabilities[selected], immediate=label[12],
                turn=label[0] == 1 and label[9] == 0, fight=bool(label[0]), turn_hp=turn_hp,
                remaining=remaining, fight_hp=hp, outcome=case["outcome"], trace=case["trace_sha256"])


def audit(call, request):
    """One bounded request per restricted child. Every fork must complete before reporting."""
    act_worker.validate_mixed_request(request)
    _require(request[3] == act_policy.V10_VERSION and request[5] == rollout.VERSION,
             "Expected V10 training draws")
    trial = [*request[:5], request[-1]]
    actor = act_policy.unpack(request[-1])

    def collect(fork):
        recorder = rollout.Recorder(outcomes=True, long_term=True, combat=True, action=True)
        result, digest = campaign._play_campaign(call, trial, ppo=True, recorder=recorder, intervention=fork)
        case = campaign.training_case(result)
        act_worker.validate_case(case, ppo=True, action=True)
        _require(digest == request[4], "Changed frozen policy")
        labels = []
        path = rollout.unpack(case, digest, recorder.pack(case, digest), actor, outcomes=labels)
        return case, path, labels, recorder

    base = Fork()
    case, path, labels, original = collect(base)
    choices = targets(path, labels)
    _require(0 < sum(map(len, choices.values())) < act_worker.LANE_LIMIT, "Unexpected branch count")
    comparisons = []
    for i, alternatives in choices.items():
        frame = path[i][0]
        decision = act_policy.encode_act(frame, act_index=frame["observation"]["run"]["act_index"],
                                         campaign=True, model=actor)
        mask = decision.mask
        probs = actor.probabilities(decision.vector, mask, prefix=decision.prefix(mask))
        probabilities = {a: float(p) for a, p in zip(decision.slots, probs, strict=True) if a is not None}
        _require(set(probabilities) == {path[i][1], *alternatives}, "Incomplete branch set")
        control = _measure(case, path[i], labels[i], original, i, probabilities)
        results = []
        for alternative in alternatives:
            replay = Fork(i, base.prefixes[i], alternative)
            other, rows, ends, recorder = collect(replay)
            _require(replay.changed and rows[i][0] == path[i][0] and rows[i][1] == alternative,
                     "Unmatched decision on replay")
            results.append(_measure(other, rows[i], ends[i], recorder, i, probabilities))
        comparisons.append(dict(index=i, prefix=base.prefixes[i][0], control=control, alternatives=results))
    return dict(seed=request[0], draw=request[1], actor=request[4], trace=case["trace_sha256"], rows=comparisons)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--isolated-simulator", type=Path, required=True)
    parser.add_argument("--history", type=Path, nargs="+", required=True)
    parser.add_argument("--audit", type=Path, required=True, help="Evidence from tests.check_turns")
    parser.add_argument("--folder", type=Path, required=True)
    args = parser.parse_args()
    folder = args.folder.resolve()
    _require(folder.parent == RUNS.resolve() and not folder.exists(), "Use a new directory under runs/")
    folder.mkdir()
    with act_worker.prepared_mixed(args.isolated_simulator) as lanes:
        for history in args.history:
            run, state, rows, _ = store.Checkpoints(history).load()
            with (args.audit / (history.name + ".jsonl")).open() as source:
                meta = json.loads(next(source))
                _require(type(state.actor) is act_policy.V10Policy and run == meta["source"]
                         and len(rows) == meta["update"] and sha256(ppo.pack(state)).hexdigest() == meta["learner"],
                         "Changed source learner")
                evidence = [json.loads(line) for line in source]
            raw = act_policy.pack(state.actor)
            digest = sha256(raw).hexdigest()
            relevant = [row for row in evidence if row["counts"]["strict_defend"]]
            _require(relevant and len({tuple(row["key"]) for row in evidence}) == len(evidence),
                     "Missing or duplicate audit draws")

            def check(row):
                area, seed, draw = row["key"]
                _require(area in (0, 1), "Invalid area")
                (root, directory, expected), name = lanes.hosts[area]
                _require(bridge._host_digest(directory) == expected, "Changed campaign host")
                request = [seed, draw, 0, act_policy.V10_VERSION, digest, rollout.VERSION, raw]
                act_worker.validate_mixed_request(request)
                with bridge._lane(root, directory, act=True, pooled=True, campaign=True,
                                  returning_area=name, mixed=True, turn_audit=True) as send:
                    result = send(request)
                _require((result["actor"], result["seed"], result["draw"], result["trace"])
                         == (digest, seed, draw, row["trace"])
                         and len(result["rows"]) == row["counts"]["strict_defend"]
                         and sum(r["control"]["turn"] for r in result["rows"]) == row["counts"]["strict_defend_win"],
                         "Control differs from frozen audit")
                return dict(result, area=name)

            with ThreadPoolExecutor(max_workers=4) as pool:
                records = list(pool.map(check, relevant))
            with (folder / (history.name + ".json")).open("x") as report:
                json.dump(records, report, allow_nan=False, indent=2)
            print(history.name, len(records), "campaigns verified", flush=True)


if __name__ == "__main__":
    main()
