"""One randomized intervention in an isolated campaign, with a matched control."""

from dataclasses import dataclass
from hashlib import sha256
import re

import numpy as np

from .act_one import _require


VERSION = "ppo-pair-v1"
PROMPTS = "ppo-prompt-v1"
VERSIONS = (VERSION, PROMPTS)
PROMPTS_PER_AREA = 8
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


def target(draw):
    """Choose a prompt type and occurrence before seeing any states or actions."""
    rng = np.random.default_rng([draw, 3])
    bucket = rng.integers(4)
    if bucket < 2:
        return Target("rest_choice", None, int(rng.geometric(.5)) - 1)
    return Target("combat_action", int(bucket) - 1, int(rng.geometric(1 / 45)) - 1)


class Intervention:
    def __init__(self, draw, version=VERSION):
        _require(version in VERSIONS, "Unknown intervention protocol")
        self.draw = draw
        self.index = position(draw) if version == VERSION else None
        self.target = target(draw) if version == PROMPTS else None
        self.seen = 0
        self.original = None
        self.changed = False

    def matches(self, index, act, kind):
        # Only nonforced choices enter the recorder. Once selected, pin the
        # absolute row for the second run, whose prefix is checked by choose().
        if self.index is None:
            t = self.target
            if kind == t.kind and (t.act is None or act == t.act):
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
    if version == PROMPTS:
        for i, (frame, _, _) in enumerate(path):
            obs = frame["observation"]
            if fork.matches(i, obs["run"]["act_index"], obs["decision"]["kind"]):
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
    other_outcomes = [] if version == PROMPTS else None
    replay = rollout.unpack(other, digest, packet, actor, outcomes=other_outcomes)
    _require(index < len(replay) and all(a[:2] == b[:2] for a, b in zip(path[:index], replay[:index])),
             "Mismatched counterfactual history")
    frame, action, _ = path[index]
    obs = frame["observation"]
    slots = act_policy.encode_act(frame, act_index=obs["run"]["act_index"], campaign=True, model=actor).slots
    slot = alternative(case["draw"], slots, action)
    _require(replay[index][:2] == (frame, slots[slot]), "Mismatched counterfactual action")
    details = None
    if version == PROMPTS:
        # Descriptive fields only. Neither action names nor HP enter the credit calculation.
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


def coefficients(paths, scale):
    """One bounded, signed return difference per pair, never a second PPO trajectory.

    Add -gain * (log p(original) - log p(other)) to the loss. The shared
    log normalizer cancels, so the gradient works even for tiny probabilities.
    Equal terminal returns contribute exactly zero. Four is the experiment's
    maximum magnitude per sampled fork before the normal minibatch average.
    """
    result = np.zeros((sum(map(len, paths)), len(paths[0].samples[0].mask)))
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
            result[start + pair.index, [sample.action, pair.other]] = gain, -gain
        start += len(path)
    return result
