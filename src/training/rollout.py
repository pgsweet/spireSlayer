"""Transient PPO evidence from a validated, frozen campaign. No simulator state restores."""

import base64
from hashlib import sha256
import json
import zlib

from . import act_menus, act_policy
from .act_one import _require
from .act_reward import progress_fitness
from .combat_targets import CombatTargets, action_labels, turn_evidence
from .future_targets import FutureTargets
from .storage import unique_fields

VERSION = "ppo-rollout-v1"
MAX_BYTES = 32 * 1024 * 1024
MAX_COMPRESSED = 4 * 1024 * 1024
MAX_CHARS = 4 * ((MAX_COMPRESSED + 2) // 3)
# Native observations are decoded JSON trees, so they cannot contain cycles.
_JSON = json.JSONEncoder(separators=(",", ":"), allow_nan=False, check_circular=False)


def _observation(obs, act, *, context=False):
    """Keep only current policy data. In particular omit scoring, seed, RNG and draw piles."""
    run = {k: obs["run"][k] for k in ("ascension", "gold", "act_floor") if k in obs["run"]}
    run["act_index"] = act  # Some native combat observations omit the verified index.
    decision = obs["decision"]
    fields = ("current_hp", "max_hp", "gold", "floor", "deck", "relics", "potions", "boss")
    current = dict(schema_version=obs["schema_version"], terminal=obs["terminal"], victory=obs["victory"],
                   run=run, visible={k: obs["visible"][k] for k in fields},
                   decision=dict(kind=decision["kind"], legal_actions=decision["legal_actions"]))
    if context and "upcoming" in obs["visible"]:
        current["visible"]["upcoming"] = obs["visible"]["upcoming"]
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
    digest = sha256(metadata)
    digest.update(raw)
    return digest.hexdigest()


class Recorder:
    """Attach each increase in cumulative fitness to the last decision with alternatives."""

    def __init__(self, *, outcomes=False, long_term=False, combat=False, action=False):
        _require(type(outcomes) is bool and type(long_term) is bool and (not long_term or outcomes),
                 "Long-term targets require fight results")
        _require(type(combat) is bool and (not combat or long_term), "Turn targets require long-term evidence")
        _require(type(action) is bool and (not action or combat), "Action targets require turn evidence")
        self.rows = []
        self.outcomes = outcomes
        self.long_term = long_term
        self.combat = combat
        self.action = action
        self._steps = []
        self._ends = []
        self._fight = []
        self._prior_acts = 0
        self._credited = 0

    def record(self, frame, action, act, *, step=None):
        # Encoding now freezes nested state before the host advances, without
        # retaining a second tree of inventory, legal options and combat data.
        obs = _observation(frame["observation"], act, context=self.long_term)
        row = [_JSON.encode(obs).encode("ascii"), action, 0]
        if self.outcomes:
            row.append(None)
            if "combat" in obs:
                if self.combat:
                    _require(type(step) is int and step >= 0 and (not self._steps or step > self._steps[-1]),
                             "Invalid combat step")
                    self._steps.append(step)
                self._fight.append(row)
        if self.combat:
            row.append(None)
        if self.action:
            row.append(None)
        self.rows.append(row)

    def fight_result(self, won, *, act=None, depth=None, hp=None, maximum=None, frames=None):
        """Only called after the fight ledger and native terminal evidence agree."""
        _require(type(won) is bool, "Missing fight result")
        if self.long_term:
            _require(all(type(v) is int for v in (act, depth, hp, maximum)) and 0 <= act < 3
                     and depth > 0 and 0 <= hp <= maximum > 0 and (hp > 0) is won, "Invalid fight result")
            if self.combat:
                actions = [row[1] for row in self._fight] if self.action else None
                evidence = turn_evidence(frames, self._steps, actions=actions)
                for row, turn in zip(self._fight, evidence, strict=True):
                    if self.action:
                        row[4], row[5] = turn
                    else:
                        row[4] = turn
                self._steps.clear()
            # Include forced fights even when no combat decision is recorded.
            self._ends.append((len(self.rows), act, depth, hp, maximum))
        for row in self._fight:
            row[3] = won
        self._fight.clear()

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
        _require(0 < len(self.rows) <= case["steps"] and not self._fight, "Missing PPO decisions or fight result")
        self._credit(case["fitness"])
        # Only the reward was pending. Join the original v1 JSON arrays in one
        # allocation, leaving all escaping and number formatting to the encoder.
        parts = ([b'{"fights":', _JSON.encode(self._ends).encode("ascii"), b',"rows":[']
                 if self.long_term else [b"["])
        for i, row in enumerate(self.rows):
            obs, action, reward = row[:3]
            outcome = "," + _JSON.encode(row[3]) if self.outcomes else ""
            if self.combat:
                outcome += "," + _JSON.encode(row[4])
            if self.action:
                outcome += "," + _JSON.encode(row[5])
            tail = f",{_JSON.encode(action)},{_JSON.encode(reward)}{outcome}]"
            parts.extend((b",[" if i else b"[", obs, tail.encode("ascii")))
        parts.append(b"]}" if self.long_term else b"]")
        raw = b"".join(parts)
        _require(len(raw) <= MAX_BYTES, "PPO rollout too large")
        compressed = zlib.compress(raw, level=1)
        _require(len(compressed) <= MAX_COMPRESSED, "Compressed PPO rollout too large")
        return [len(raw), base64.b64encode(compressed).decode("ascii"), _digest(case, weights, raw)]


def unpack(case, weights, packet, model, *, samples=None, outcomes=None):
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
    actor = model if samples is None else model.actor
    context = isinstance(actor, act_policy.ContextPolicy)
    combat = isinstance(actor, act_policy.CombatPolicy)
    immediate = isinstance(actor, act_policy.ActionPolicy)
    if context:
        _require(isinstance(rows, dict) and rows.keys() == {"fights", "rows"}, "Missing long-term evidence")
        fights, rows = rows["fights"], rows["rows"]
    _require(isinstance(rows, list) and 0 < len(rows) <= case["steps"], "Invalid PPO decision count")
    if context:
        future = FutureTargets(case, fights, len(rows))
        if combat:
            turns = CombatTargets(case, fights)
    if samples is not None:
        from . import ppo_net
    batch_v10 = samples is not None and type(actor) is act_policy.V10Policy
    larger = isinstance(actor, act_policy.AttentionPolicy)
    fields = 3 + larger + combat + immediate
    result = []
    previous = 0
    lost = False
    for row in rows:
        _require(isinstance(row, list) and len(row) == fields, "Invalid PPO step")
        obs, action, reward = row[:3]
        _require(isinstance(obs, dict) and isinstance(obs.get("run"), dict)
                 and isinstance(obs.get("decision"), dict) and isinstance(action, str)
                 and type(reward) is int and reward >= 0, "Invalid PPO evidence")
        index = obs["run"].get("act_index")
        _require(type(index) is int and previous <= index < len(case["acts"]), "Invalid PPO act")
        previous = index
        if larger:
            fight = row[3]
            cleared = case["acts"][index]["cleared"]
            _require(type(cleared) is bool and case["outcome"] in ("victory", "death", "abandoned")
                     and (type(fight) is bool if "combat" in obs else fight is None)
                     and (not lost or fight is False), "Invalid fight evidence")
            if fight is False:
                _require(not cleared and index == len(case["acts"]) - 1 and case["outcome"] == "death",
                         "Fight loss contradicts campaign")
                lost = True
            extra = future.labels(len(result), index, obs, fight) if context else ()
            if combat:
                extra += turns.labels(future.cursor, obs, row[4])
                if immediate:
                    extra += action_labels(obs, action, row[4], row[5])
            if outcomes is not None:
                # -1 excludes a choice from the corresponding prediction head.
                outcomes.append((-1 if fight is None else int(fight), int(cleared),
                                 int(case["outcome"] == "victory"), *extra))
        frame = dict(observation=obs, terminated=False, victory=False,
                     legal_actions=obs["decision"].get("legal_actions"))
        if samples is None:
            decision = act_policy.encode_act(frame, act_index=index, campaign=True, model=model)
            _require(action in decision.slots and decision.mask.sum() > 1, "Invalid PPO action")
        elif not batch_v10:
            # This encoder validates the same observation and nonforced legal
            # action while tracing the embedding references needed by PPO.
            samples.append(ppo_net.encode(model, frame, action))
        _require(obs == _observation(obs, index, context=context), "Unexpected data in PPO observation")
        result.append((frame, action, reward))
    if case.get("outcome") == "abandoned":
        from . import trial_event
        trial_event.validate_abandonment(case)
        _require(len(result) >= 2 and result[-2][1] == f"choose_event:1:{trial_event.DOUBLE_DOWN}"
                 and result[-1][1] == case["abandonment"]["action_id"]
                 and result[-1][0]["observation"]["visible"]["current_hp"] == case["abandonment"]["before_hp"],
                 "Missing Trial confirmation in PPO replay")
    _require(sum(r for _, _, r in result) == case["fitness"], "Mismatch in PPO rewards")
    if batch_v10:
        samples.extend(ppo_net.encode_v10(model, result))
    return result
