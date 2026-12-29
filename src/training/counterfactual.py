"""One randomized intervention in an isolated campaign, with a matched control."""

from dataclasses import dataclass
from hashlib import sha256
import re

import numpy as np

from .act_one import _require


VERSION = "ppo-pair-v1"
PROMPTS = "ppo-prompt-v1"
V10 = "ppo-strata-v1"
VERSIONS = (VERSION, PROMPTS, V10)
PROMPTS_PER_AREA = 8
V10_PER_AREA = 4
MEAN_ROW = 160


def position(draw):
    # The policy RNG is never advanced by experiment design. Do not sample
    # from the finished path length, which depends on future decisions.
    return int(np.random.default_rng([draw, 1]).geometric(1 / MEAN_ROW)) - 1


def alternative(draw, slots, action):
    others = [i for i, key in enumerate(slots) if key is not None and key != action]
    _require(action in slots and others, "No alternative legal choice")
    return others[np.random.default_rng([draw, 2]).integers(len(others))]


@dataclass(frozen=True)
class Target:
    kind: str
    act: int | None
    skip: int
    bucket: str = ""


def target(draw):
    """Choose a prompt type and occurrence before seeing any states or actions."""
    rng = np.random.default_rng([draw, 3])
    bucket = rng.integers(4)
    if bucket < 2:
        return Target("rest_choice", None, int(rng.geometric(.5)) - 1)
    return Target("combat_action", int(bucket) - 1, int(rng.geometric(1 / 45)) - 1)


def v10_target(draw):
    """Preassign one stratum. No chosen action or trajectory outcome enters the draw."""
    rng = np.random.default_rng([draw, 4])
    bucket = int(rng.integers(8))
    # Injured rests greatly outnumber full-health rests. Oversample the rarer
    # opportunity, then equalize verified strata within each training batch.
    if bucket < 4:
        return Target("rest_choice", None, 0, "full" if bucket < 3 else "injured")
    act = 1 if rng.integers(3) == 0 else 2
    if bucket == 4:
        return Target("room_reward_choice", act, int(rng.geometric(.4)) - 1, "deck")
    room = "Elite" if bucket == 5 else "Boss"
    return Target("combat_action", act, int(rng.geometric(1 / 8)) - 1, room)


def _eligible(bucket, obs, route):
    if not bucket:
        return True
    visible = obs["visible"]
    if bucket in ("full", "injured"):
        return (visible["current_hp"] == visible["max_hp"]) == (bucket == "full")
    if bucket == "deck":
        return any(a["parameters"].get("reward_kind") in ("card", "specialcard")
                   for a in obs["decision"]["legal_actions"])
    depth = visible["floor"] - 1
    _require(0 < depth <= len(route), "Missing current room during paired replay")
    return route[depth - 1]["point_type"] == bucket


class Intervention:
    def __init__(self, draw, version=VERSION):
        _require(version in VERSIONS, "Unknown intervention protocol")
        self.draw = draw
        self.index = position(draw) if version == VERSION else None
        self.target = v10_target(draw) if version == V10 else target(draw) if version == PROMPTS else None
        self.seen = 0
        self.original = None
        self.changed = False

    def matches(self, index, act, kind, obs=None, route=()):
        # Only nonforced choices enter the recorder. Once selected, pin the
        # absolute row for the second run, whose prefix is checked by choose().
        if self.index is None:
            t = self.target
            if kind == t.kind and (t.act is None or act == t.act) and _eligible(t.bucket, obs, route):
                if self.seen == t.skip:
                    self.index = index
                self.seen += 1
        return index == self.index

    def choose(self, trace, slots, action):
        evidence = (trace.hexdigest(), slots, action)
        if self.original is None:
            self.original = evidence
            return action
        _require(not self.changed and self.original == evidence, "Counterfactual replay diverged before decision")
        self.changed = True
        return slots[alternative(self.draw, slots, action)]


@dataclass(frozen=True)
class Contrast:
    index: int
    other: int
    delta: int
    kind: str
    trace: str
    details: dict | None = None


def verify(case, digest, actor, path, paired, *, version=VERSION, outcomes=None):
    """Validate the complete second campaign. Never mix its rows into on-policy PPO."""
    from ..act_worker import validate_case
    from . import act_policy, rollout

    fork = Intervention(case["draw"], version)
    if version != VERSION:
        for i, (frame, _, _) in enumerate(path):
            obs = frame["observation"]
            act = obs["run"]["act_index"]
            route = case["acts"][act]["route"] if version == V10 else ()
            if fork.matches(i, act, obs["decision"]["kind"], obs, route):
                break
    index = fork.index
    if index is None or index >= len(path):
        _require(paired == [], "Unexpected counterfactual result")
        return None
    if paired is None:
        return None  # Unverified alternative. Its worker was retired.
    _require(isinstance(paired, list) and len(paired) == 4, "Invalid counterfactual packet")
    other, packet, trace, checksum = paired
    validate_case(other, ppo=True, action=True)
    _require(other["seed"] == case["seed"] and other["draw"] == case["draw"]
             and other["trace_sha256"] != case["trace_sha256"]
             and isinstance(trace, str) and re.fullmatch("[0-9a-f]{64}", trace)
             and checksum == binding(case, other, digest, trace, version=version), "Mismatched counterfactual evidence")
    other_outcomes = [] if version != VERSION else None
    replay = rollout.unpack(other, digest, packet, actor, outcomes=other_outcomes)
    _require(index < len(replay) and all(a[:2] == b[:2] for a, b in zip(path[:index], replay[:index])),
             "Mismatched counterfactual history")
    frame, action, _ = path[index]
    obs = frame["observation"]
    slots = act_policy.encode_act(frame, act_index=obs["run"]["act_index"], campaign=True, model=actor).slots
    slot = alternative(case["draw"], slots, action)
    _require(replay[index][:2] == (frame, slots[slot]), "Mismatched counterfactual action")
    details = None
    if version != VERSION:
        # HP identifies the V10 sampling band. Only the outcome difference
        # determines the sign of credit, independent of action identity.
        details = dict(act=obs["run"]["act_index"] + 1, hp=obs["visible"]["current_hp"],
                       maximum=obs["visible"]["max_hp"], chosen=action, alternative=slots[slot],
                       clears=case["clears"], other_clears=other["clears"],
                       other_trace=other["trace_sha256"], other_fitness=other["fitness"])
        if obs["decision"]["kind"] == "combat_action":
            act, depth = obs["run"]["act_index"], obs["visible"]["floor"] - 1
            route, second = case["acts"][act]["route"], other["acts"][act]["route"]
            _require(0 < depth <= min(len(route), len(second)) and route[:depth] == second[:depth],
                     "Different route at combat intervention")
            wins = (outcomes[index][0], other_outcomes[index][0])
            _require(all(result in (0, 1) for result in wins), "Missing paired fight outcome")
            details.update(room=route[depth - 1]["point_type"], fight=wins[0], other_fight=wins[1])
    return Contrast(index, slot, case["fitness"] - other["fitness"], obs["decision"]["kind"], trace, details)


def binding(case, other, digest, trace, *, version=VERSION):
    return sha256("|".join((version, digest, case["trace_sha256"], other["trace_sha256"], trace)).encode()).hexdigest()


def _full(pair):
    return pair.details["hp"] == pair.details["maximum"]


def counts(paths, *, weighted=False):
    pairs = [path.contrast for path in paths if path.contrast is not None]
    rests = [p for p in pairs if p.kind == "rest_choice"]
    fights = [p.details["room"] for p in pairs if p.kind == "combat_action"]
    result = dict(attempted=V10_PER_AREA * 2, reached=len(pairs) + sum(p.failed_alternative for p in paths),
                  verified=len(pairs), rests=len(rests), full_hp=sum(map(_full, rests)),
                  elites=fights.count("Elite"), bosses=fights.count("Boss"),
                  late_deck=sum(p.kind == "room_reward_choice" for p in pairs))
    if weighted:
        # Delta is the original campaign minus the alternative.
        result.update(better=sum(p.delta < 0 for p in pairs), worse=sum(p.delta > 0 for p in pairs),
                      tied=sum(p.delta == 0 for p in pairs))
    validate_counts(result, weighted=weighted)
    return result


def validate_counts(data, *, weighted=False):
    fields = {"attempted", "reached", "verified", "rests", "full_hp", "elites", "bosses", "late_deck"}
    outcomes = {"better", "worse", "tied"}
    if weighted:
        fields.update(outcomes)
    _require(isinstance(data, dict) and data.keys() == fields
        and all(type(n) is int and n >= 0 for n in data.values())
        and data["verified"] <= data["reached"] <= data["attempted"] == 2 * V10_PER_AREA
        and data["full_hp"] <= data["rests"]
        and (not weighted or sum(data[k] for k in outcomes) == data["verified"])
        and data["verified"] == sum(data[k] for k in ("rests", "elites", "bosses", "late_deck")),
        "Invalid V10 replay counts")


def coefficients(paths, scale, *, balance=False, weighted=False):
    """One bounded, signed return difference per pair, never a second PPO trajectory.

    Add -gain * (log p(original) - log p(other)) to the loss. The shared
    log normalizer cancels, so the gradient works even for tiny probabilities.
    Equal terminal returns contribute exactly zero. Four is the experiment's
    maximum magnitude per sampled fork before the normal minibatch average.
    """
    result = np.zeros((sum(map(len, paths)), len(paths[0].samples[0].mask)))
    if balance:
        # Bound each represented rest stratum to one pair's effective weight.
        # A missing stratum cannot create feedback. Ordinary PPO is unchanged.
        sizes = [0, 0]
        for path in paths:
            if path.contrast is not None and path.contrast.kind == "rest_choice":
                sizes[_full(path.contrast)] += 1
    start = 0
    for path in paths:
        pair = path.contrast
        if pair is not None:
            _require(isinstance(pair, Contrast) and type(pair.index) is int and 0 <= pair.index < len(path)
                     and type(pair.delta) is int and type(pair.other) is int, "Invalid counterfactual credit")
            sample = path.samples[pair.index]
            _require(0 <= pair.other < len(sample.mask) and sample.mask[pair.other]
                     and sample.action != pair.other and sample.mask[sample.action], "Invalid counterfactual slots")
            gain = 4 * np.tanh(pair.delta / scale)
            if weighted:
                # Freeze the pairwise logistic gradient at collection. A
                # surprising win has more effect than an expected one. Old
                # probabilities are packed in legal-slot order.
                legal = np.flatnonzero(sample.mask)
                _require(sample.old.shape == legal.shape, "Invalid paired distribution")
                chosen, other = sample.old[legal.searchsorted([sample.action, pair.other])]
                _require(0 < chosen <= 1 and 0 <= other <= 1, "Invalid paired probabilities")
                gain *= (other if pair.delta > 0 else chosen) / (chosen + other)
            if balance and pair.kind == "rest_choice":
                gain /= sizes[_full(pair)]
            result[start + pair.index, [sample.action, pair.other]] = gain, -gain
        start += len(path)
    return result
