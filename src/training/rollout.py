"""Transient PPO evidence from a validated, frozen campaign. No simulator state restores."""

import base64
from hashlib import sha256
import json
import zlib

from . import act_menus, act_policy
from .act_one import _require
from .act_reward import progress_fitness
from .storage import unique_fields

VERSION = "ppo-rollout-v1"
MAX_BYTES = 32 * 1024 * 1024
MAX_COMPRESSED = 4 * 1024 * 1024
MAX_CHARS = 4 * ((MAX_COMPRESSED + 2) // 3)


def _observation(obs, act):
    """Keep only current policy data. In particular omit scoring, seed, RNG and draw piles."""
    run = {k: obs["run"][k] for k in ("ascension", "gold", "act_floor") if k in obs["run"]}
    run["act_index"] = act  # Some native combat observations omit the verified index.
    decision = obs["decision"]
    fields = ("current_hp", "max_hp", "gold", "floor", "deck", "relics", "potions", "boss")
    current = dict(schema_version=obs["schema_version"], terminal=obs["terminal"], victory=obs["victory"],
                   run=run, visible={k: obs["visible"][k] for k in fields},
                   decision=dict(kind=decision["kind"], legal_actions=decision["legal_actions"]))
    for key in (*act_menus._ROOM_FIELDS, "outstanding_choice", "outstanding_rewards"):
        if obs.get(key) is not None:
            current[key] = obs[key]
    if "combat" in current:
        # Nested selectors need only the fact that a combat is active.
        combat = current["combat"]
        current["combat"] = {}
        if decision["kind"] == "combat_action":
            fields = ("creatures", "phase", "turn", "energy", "max_energy", "playable_targets")
            current["combat"] = {k: combat[k] for k in fields}
            if "reviving" in combat:
                current["combat"]["reviving"] = combat["reviving"]
            current["combat"]["piles"] = [p for p in combat["piles"] if p["name"] == "Hand"]
    return current


def _digest(case, weights, raw):
    metadata = json.dumps([VERSION, case, weights], sort_keys=True, allow_nan=False).encode()
    return sha256(metadata + raw).hexdigest()


def _snapshot(value):
    # Native observations are decoded JSON trees. Only lists and dictionaries
    # need independent storage, and there are no object graphs to memoize.
    if type(value) is dict:
        return {k: _snapshot(v) for k, v in value.items()}
    if type(value) is list:
        return [_snapshot(v) for v in value]
    return value


class Recorder:
    """Attach each increase in cumulative fitness to the last decision with alternatives."""

    def __init__(self):
        self.rows = []
        self._prior_acts = 0
        self._credited = 0

    def record(self, frame, action, act):
        # Freeze nested inventory, legal options and combat state before the host advances.
        self.rows.append([_snapshot(_observation(frame["observation"], act)), action, 0])

    def _credit(self, total):
        _require(total >= self._credited, "PPO campaign progress decreased")
        if self.rows:
            self.rows[-1][2] += total - self._credited
            self._credited = total

    def progress(self, route, kills, elites, *, cleared=False):
        """Called after returning to the map, winning combat or entering the boss."""
        boss = bool(route) and route[-1]["point_type"] == "Boss"
        completed = len(route) - int(boss and not cleared)
        score = self._prior_acts + progress_fitness(completed, kills, elites, boss, cleared)
        self._credit(score)
        if cleared:
            self._prior_acts = score

    def pack(self, case, weights):
        # On a loss the final fight's verified kills and damage have not yet been credited.
        _require(0 < len(self.rows) <= case["steps"], "Missing PPO decisions")
        self._credit(case["fitness"])
        raw = json.dumps(self.rows, separators=(",", ":"), allow_nan=False).encode()
        _require(len(raw) <= MAX_BYTES, "PPO rollout too large")
        compressed = zlib.compress(raw, level=1)
        _require(len(compressed) <= MAX_COMPRESSED, "Compressed PPO rollout too large")
        return [len(raw), base64.b64encode(compressed).decode("ascii"), _digest(case, weights, raw)]


def unpack(case, weights, packet, model, *, samples=None):
    """Check bounded decompression, trial identity, all legal masks and the exact reward sum."""
    _require(isinstance(packet, list) and len(packet) == 3, "Invalid PPO packet")
    size, body, checksum = packet
    _require(type(size) is int and 0 < size <= MAX_BYTES and isinstance(body, str)
             and 0 < len(body) <= MAX_CHARS, "Invalid PPO packet size")
    compressed = base64.b64decode(body, validate=True)
    _require(len(compressed) <= MAX_COMPRESSED, "Invalid compressed PPO size")
    stream = zlib.decompressobj()
    try:
        raw = stream.decompress(compressed, size + 1)
    except zlib.error as exc:
        raise ValueError("Corrupt PPO packet") from exc
    _require(stream.eof and not stream.unused_data and len(raw) == size
             and checksum == _digest(case, weights, raw), "Invalid PPO packet digest")
    rows = json.loads(raw, object_pairs_hook=unique_fields)
    _require(isinstance(rows, list) and 0 < len(rows) <= case["steps"], "Invalid PPO decision count")
    result = []
    previous = 0
    for row in rows:
        _require(isinstance(row, list) and len(row) == 3, "Invalid PPO step")
        obs, action, reward = row
        _require(isinstance(obs, dict) and isinstance(obs.get("run"), dict)
                 and isinstance(obs.get("decision"), dict) and isinstance(action, str)
                 and type(reward) is int and reward >= 0, "Invalid PPO evidence")
        index = obs["run"].get("act_index")
        _require(type(index) is int and previous <= index < len(case["acts"]), "Invalid PPO act")
        previous = index
        frame = dict(observation=obs, terminated=False, victory=False,
                     legal_actions=obs["decision"].get("legal_actions"))
        if samples is None:
            decision = act_policy.encode_act(frame, act_index=index, campaign=True, model=model)
            _require(action in decision.slots and decision.mask.sum() > 1, "Invalid PPO action")
        else:
            # This encoder validates the same observation and nonforced legal
            # action while tracing the embedding references needed by PPO.
            from . import ppo_net
            samples.append(ppo_net.encode(model, frame, action))
        _require(obs == _observation(obs, index), "Unexpected data in PPO observation")
        result.append((frame, action, reward))
    _require(sum(r for _, _, r in result) == case["fitness"], "Mismatch in PPO rewards")
    return result
