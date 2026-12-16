"""Act 1 pilot v2 and campaign policy with one masked categorical network."""

from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256

import numpy as np

from . import act_map, linked_policy as linked
from .act_menus import KINDS as ROOM_KINDS, menu_options
from .act_prompts import KINDS as PROMPTS, card_picks, follow_up
from .act_one import _decision, _pilot_view, _require
from .observations import MAX_CARDS, MAX_ENEMIES
from .policy import NeuralPolicy
from .two_fights import _name, _number

VERSION = 2
KINDS = ROOM_KINDS + PROMPTS
BITS = 32
MAX_MENU = 128
MAX_POTIONS = 5
POTION_STRIDE = MAX_ENEMIES + 3  # discard, untargeted, self, enemies
POTION = linked.ACTIONS
MAP = POTION + MAX_POTIONS * POTION_STRIDE
MENU = MAP + act_map.ACTIONS
ACTIONS = MENU + MAX_MENU

# Keep the linked combat prefix intact when warm-starting from two-room weights.
_CONTEXT = 4 + BITS * (4 + MAX_POTIONS)
_COMBAT = MAX_CARDS * (BITS + 1) + (1 + MAX_ENEMIES) * BITS * 3
_OPTION = len(KINDS) + BITS + 3
INPUTS = linked.INPUTS + _CONTEXT + _COMBAT + act_map.INPUTS + MAX_MENU * _OPTION


def policy(seed, parent=None):
    model = NeuralPolicy(INPUTS, ACTIONS, seed=seed, hidden_size=48)
    if parent is not None:
        _require(parent._topology() == (linked.INPUTS, 32, linked.ACTIONS), "Incompatible source policy")
        model._w1[:32] = 0
        model._w1[:32, :linked.INPUTS] = parent._w1
        model._b1[:32] = parent._b1
        model._w2[:linked.ACTIONS] = 0
        model._w2[:linked.ACTIONS, :32] = parent._w2
        model._b2[:linked.ACTIONS] = parent._b2
    return model


@lru_cache(maxsize=1024)
def _identity(name):
    # Fixed-width encoding of a visible name. No effect text, rankings or RPC IDs.
    data = sha256(_name(name).encode()).digest()[:BITS // 8]
    code = np.unpackbits(np.frombuffer(data, np.uint8)).astype(np.float32) * 2 - 1
    code.flags.writeable = False
    return code


@lru_cache(maxsize=64)
def _inventory(cards, items):
    deck, upgrades, relics = np.zeros((3, BITS), dtype=np.float32)
    for name, level in cards:
        code = _identity(name)
        deck += code
        upgrades += code * level
    for relic in items:
        relics += _identity(relic)
    return deck / 10, upgrades / 10, relics / 5


def _context(state):
    hp, maximum = _number(state["current_hp"]), _number(state["max_hp"])
    _require(0 < hp <= maximum and state["deck"] and len(state["potions"]) <= MAX_POTIONS,
             "Invalid visible inventory")
    # Validate before caching: True and 1 otherwise produce equal tuple keys.
    cards = tuple((c["model_id"], _number(c["upgrades"])) for c in state["deck"])
    inventory = _inventory(cards, tuple(state["relics"]))
    bottles = np.zeros((MAX_POTIONS, BITS), dtype=np.float32)
    for i, item in enumerate(state["potions"]):
        if item is not None:
            bottles[i] = _identity(item)
    return np.concatenate(([hp / 100, maximum / 100, _number(state["gold"]) / 100,
                            _number(state["floor"]) / 20], _identity(state["boss"]),
                           *inventory, bottles.ravel()))


def _potions(obs, slots, creatures):
    targets = {c["combat_id"]: i + 2 for i, c in enumerate(creatures)}
    bottles = obs["visible"]["potions"]
    for action in obs["decision"]["legal_actions"]:
        kind, params = action["kind"], action["parameters"]
        if kind not in ("discard_potion", "use_potion"):
            continue
        i = _number(params["slot"])
        _require(i < len(bottles) and bottles[i] == _name(params["model_id"]), "Wrong potion")
        offset = 0
        if kind == "use_potion":
            target = params["target_id"]
            _require(target is None or _number(target) in targets, "Unsupported potion target")
            offset = 1 if target is None else targets[target]
        index = (POTION + i * POTION_STRIDE + offset if offset < POTION_STRIDE
                 else MENU + MAX_CARDS + i)
        _require(slots[index] is None, "Ambiguous potion action")
        slots[index] = action["action_id"]


def _combat_features(frame, prefix, extra, slots, legal, overflow, campaign):
    obs, player = _pilot_view(frame["observation"])
    _require(obs.get("outstanding_choice") is None and obs.get("outstanding_rewards") is None,
             "Unexpected combat prompt")
    hand, enemies, plays = linked._combat_slots(obs, legal, potions=True, sixth_enemy=campaign)
    extended = len(enemies) > MAX_ENEMIES
    if extended:
        # Menu inputs and outputs are idle during combat. Use the first menu
        # inputs for enemy six and one output per hand slot, then per bottle.
        slots[MENU:MENU + MAX_CARDS] = plays[linked.ACTIONS:]
        plays = plays[:linked.ACTIONS]
    slots[:linked.ACTIONS] = plays
    combat = obs["combat"]
    _potions(obs, slots, [player, *enemies])
    prefix[2:6] = [_number(obs["run"]["gold"]) / 100,
                   *(_number(combat[k]) / 10 for k in ("energy", "max_energy", "turn"))]
    for i, c in enumerate([player, *enemies]):
        start = i * 3 * BITS
        codes = (extra[start:start + 3 * BITS] if i <= MAX_ENEMIES
                 else overflow[:3 * BITS]).reshape(3, BITS)
        codes[0] = _identity(c["model_id"])
        stats = [_number(c["hp"]) / 100, _number(c["max_hp"]) / 100, _number(c["block"]) / 20]
        amounts = {}
        for power in c["powers"]:
            name, amount = _name(power["model_id"]), power["amount"]
            _require(type(amount) is int, "Invalid power")
            amounts[name] = amounts.get(name, 0) + amount
            codes[1] += _identity(name) * (amount / 10)
        stats.extend(amounts.get(k, 0) / 10 for k in linked.POWERS)
        if not i:
            prefix[0] = 1
            prefix[6:6 + linked.STATS] = stats
            continue
        intents = c["next_move"]["intents"]
        _require(intents, "Missing intents")
        types = set()
        damage = repeats = 0
        for intent in intents:
            name = _name(intent["intent_type"])
            types.add(name)
            codes[2] += _identity(name)
            if intent.get("damage") is not None:
                damage += _number(intent["damage"])
                repeats += _number(intent["repeats"])
        base = linked.HEADER + (i - 1) * linked.ENEMY_WIDTH
        features = (prefix[base:base + linked.ENEMY_WIDTH] if i <= MAX_ENEMIES
                    else overflow[3 * BITS:3 * BITS + linked.ENEMY_WIDTH])
        features[:] = [
            *(c["model_id"] == k for k in linked.ENEMIES), *stats,
            *(k in types for k in linked.INTENTS), damage / 20, repeats / 5]
    for i, card in enumerate(hand):
        name = _name(card["model_id"])
        start = linked.HEADER + MAX_ENEMIES * linked.ENEMY_WIDTH + i * linked.CARD_WIDTH
        cost = card["energy_cost"]
        _require(type(cost) is int and type(card["costs_x"]) is bool, "Invalid cost")
        prefix[start:start + linked.CARD_WIDTH] = [
            *(name == k for k in linked.CARDS), _number(card["upgrades"]), cost / 5]
        start = (MAX_ENEMIES + 1) * 3 * BITS + i * (BITS + 1)
        extra[start:start + BITS] = _identity(name)
        extra[start + BITS] = card["costs_x"]
    return extended


@dataclass(frozen=True)
class Decision:
    vector: np.ndarray
    slots: tuple
    extended_combat: bool = False

    @property
    def mask(self):
        return np.array([s is not None for s in self.slots])

    def sample(self, model, rng):
        if self.slots.count(None) == ACTIONS - 1:
            # Categorical sampling still consumes a draw for a forced action.
            rng.random()
            return next(slot for slot in self.slots if slot is not None)
        mask = self.mask
        prefix = None
        if not self.extended_combat and not mask[MENU:].any():
            prefix = linked.INPUTS + _CONTEXT + _COMBAT
            if mask[MAP:MENU].any():
                prefix += act_map.INPUTS
        probs = model.probabilities(self.vector, mask, prefix=prefix)
        return self.slots[rng.choice(ACTIONS, p=probs)]


def encode_act(frame, *, act_index=0, campaign=False):
    return _encode_decision(frame, None, act_index, campaign=campaign)


def _encode_decision(frame, legal, act_index, *, campaign=False):
    """The simulator's transition check already validates both legal-action copies."""
    try:
        obs = frame["observation"]
        if legal is None:
            legal = _decision(frame, allow_prompt=True, act_index=act_index)
        _require(legal and not obs["terminal"], "Expected a live decision")
        vector = np.zeros(INPUTS, dtype=np.float32)
        slots = [None] * ACTIONS
        offset = linked.INPUTS
        vector[offset:offset + _CONTEXT] = _context(obs["visible"])
        offset += _CONTEXT
        kind = obs["decision"]["kind"]
        extended = False
        if kind == "combat_action":
            extended = _combat_features(frame, vector[:linked.INPUTS], vector[offset:offset + _COMBAT],
                                        slots, legal, vector[-MAX_MENU * _OPTION:], campaign)
        elif kind == "map_choice":
            _require(obs["map"]["boss"] == obs["visible"]["boss"], "Conflicting boss")
            values, choices = act_map.encode_map(frame, act_index=act_index)
            offset += _COMBAT
            vector[offset:offset + act_map.INPUTS] = values
            slots[MAP:MENU] = choices
        elif kind == "card_choice" and _number(obs["outstanding_choice"]["max_select"]) > 1:
            choice = obs["outstanding_choice"]
            picks = card_picks(obs, legal, MAX_MENU)
            slots[MENU:MENU + len(picks)] = picks
            rows = vector[-MAX_MENU * _OPTION:].reshape(MAX_MENU, _OPTION)
            rows[:len(picks), KINDS.index("choose_cards")] = 1
            # Reuse menu metadata for counts and selection state; no IDs enter the vector.
            rows[0, -3:] = (choice["min_select"] / MAX_MENU, choice["max_select"] / MAX_MENU,
                            len(choice["selected_ids"]) / MAX_MENU)
            for i, item in enumerate(choice["options"], 1):
                rows[i, len(KINDS):-3] = _identity(_name(item["model_id"]))
                rows[i, -1] = picks[i] is None
        else:
            nested = obs.get("outstanding_choice") is not None or obs.get("outstanding_rewards") is not None
            options = follow_up(obs, legal, MAX_MENU) if nested else menu_options(frame, act_index=act_index)
            _require(len(options) <= MAX_MENU, "Too many menu choices")
            rows = vector[-MAX_MENU * _OPTION:].reshape(MAX_MENU, _OPTION)
            for i, (key, action, identity, cost) in enumerate(options):
                params = legal[key]["parameters"]
                slots[MENU + i] = key
                rows[i, KINDS.index(action)] = 1
                if identity:
                    rows[i, len(KINDS):len(KINDS) + BITS] = _identity(identity)
                rows[i, -3:] = cost / 100, params.get("option_index") == -1, params.get("is_proceed", False)
        _require({s for s in slots if s is not None} == legal.keys() and np.isfinite(vector).all(),
                 "Incomplete policy menu")
        return Decision(vector, tuple(slots), extended)
    except (KeyError, AttributeError, TypeError, IndexError, OverflowError) as exc:
        raise ValueError("Unsupported Act 1 input") from exc
