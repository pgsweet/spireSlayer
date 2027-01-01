"""Shared masked decision network with legacy identities or evolved item embeddings."""

from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256

import numpy as np

from . import act_embeddings, act_map, decision_context as context, linked_policy as linked
from .act_embeddings import CARD, RELIC, EmbeddingPolicy
from .act_menus import KINDS as ROOM_KINDS, SPHERE_TOOLS, menu_options
from .act_prompts import KINDS as PROMPTS, card_picks, follow_up
from .act_one import _decision, _pilot_view, _require
from .card_purpose import PURPOSES, card_purpose
from .observations import MAX_CARDS, MAX_ENEMIES
from .policy import NeuralPolicy
from .two_fights import _name, _number

VERSION = 2
EMBEDDING_VERSION = act_embeddings.VERSION
MENU_VERSION = 4
ATTENTION_VERSION = 5
CONTEXT_VERSION = 6
COMBAT_VERSION = 7
ACTION_VERSION = 8
V10_VERSION = 10
KINDS = ROOM_KINDS + PROMPTS
BITS = act_embeddings.WIDTH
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
# Covers typical menus. _forward checks the remaining values, even for disabled options.
_SHORT_MENU = INPUTS - (MAX_MENU - 16) * _OPTION
_HIDDEN = 48
# A little-endian NaN cannot be the first legacy weight. This also rejects
# a truncated embedding payload that happens to match the old byte count.
_HEADER = b"ACT3EM\xf8\x7f"
POLICY_BYTES = 8 * ((INPUTS + 1) * _HIDDEN + (_HIDDEN + 1) * ACTIONS)
EMBEDDING_BYTES = len(_HEADER) + POLICY_BYTES + 8 * act_embeddings.PARAMETERS
_MENU_HEADER = b"ACT4MN\xf8\x7f"
# Shared menu flag, native prompt purpose, minimum, maximum and number picked.
MENU_INPUTS = INPUTS + 1 + len(PURPOSES) + 3
MENU_BYTES = EMBEDDING_BYTES + 8 * _HIDDEN * (MENU_INPUTS - INPUTS)
# V5 reserves additional belt capacity without moving a single legacy column or slot.
EXTRA_POTIONS = 5
ATTENTION_INPUTS = MENU_INPUTS + EXTRA_POTIONS * BITS
_ATTENTION_HEADER = b"ACT5QK\xf8\x7f"
CONTEXT_INPUTS = ATTENTION_INPUTS + context.SHARED + MAX_MENU * context.DETAIL
_CONTEXT_HEADER = b"ACT6CX\xf8\x7f"
_COMBAT_HEADER = b"ACT7BT\xf8\x7f"
_ACTION_HEADER = b"ACT8AC\xf8\x7f"
_V10_HEADER = b"ACT10Q\xf8\x7f"


class MenuPolicy(EmbeddingPolicy):
    """Score every non-spatial menu option with the same inherited weights."""

    def probabilities(self, observation, legal_mask, *, prefix=None):
        return self._readout(observation, legal_mask, prefix=prefix)[1]

    def _readout(self, observation, legal_mask, *, prefix=None):
        """Return the hidden vector (one per legal option for menus) and probabilities."""
        if not (isinstance(observation, np.ndarray) and observation.shape == (MENU_INPUTS,)
                and observation[INPUTS] == 1):
            return self._forward(observation, legal_mask, prefix=prefix)
        self._validate_input(observation, legal_mask)
        start = INPUTS - MAX_MENU * _OPTION
        rows = observation[start:INPUTS].reshape(MAX_MENU, _OPTION)
        active = rows.any(axis=1)
        allowed = legal_mask[MENU:]
        _require(not legal_mask[:MENU].any() and active[allowed].all(), "Invalid shared menu mask")
        # Two input blocks represent a candidate and the mean visible offer.
        # Picked cards still contribute to the offer but cannot be picked again.
        # One output row scores all candidates. No native slot number is a feature.
        candidate, pool = np.split(self._w1[:, start:start + 2 * _OPTION], 2, axis=1)
        inventory = slice(linked.INPUTS, linked.INPUTS + _CONTEXT)
        with np.errstate(over="ignore", invalid="ignore", under="ignore"):
            common = (self._b1 + self._w1[:, inventory] @ observation[inventory]
                      + self._w1[:, INPUTS:] @ observation[INPUTS:]
                      + pool @ rows[active].mean(axis=0, dtype=np.float64))
            hidden = np.tanh(rows[allowed] @ candidate.T + common)
            logits = hidden @ self._w2[MENU]
            _require(np.isfinite(logits).all(), "Nonfinite menu logits")
            weights = np.exp(logits - logits.max())
            probs = np.zeros_like(self._b2)
            probs[legal_mask] = weights / np.sort(weights).sum()
        return hidden, probs


class AttentionPolicy(MenuPolicy):
    """PPO-only shared legal-action scorer. V4 remains the legacy learner."""

    inputs = ATTENTION_INPUTS
    header = _ATTENTION_HEADER

    @staticmethod
    def shapes():
        from .attention import SHAPES
        return SHAPES

    def __init__(self, seed):
        rng = np.random.default_rng(seed)
        for name, shape in self.shapes().items():
            scale = 1 if name == "_embeddings" else shape[0] ** -0.5
            setattr(self, name, rng.normal(0, scale, shape) if name != "bias" else np.zeros(shape))

    def _parameters(self):
        return tuple(getattr(self, name) for name in self.shapes())

    def _topology(self):
        from .attention import HIDDEN
        for name, shape in self.shapes().items():
            p = getattr(self, name)
            _require(type(p) is np.ndarray and p.shape == shape and p.dtype == np.float64
                     and np.isfinite(p).all(), "Invalid attention parameters")
        return self.inputs, HIDDEN, ACTIONS

    def _readout(self, observation, legal_mask, *, prefix=None):
        from .attention import Forward
        _require(isinstance(observation, np.ndarray) and observation.shape == (self.inputs,)
                 and observation.dtype.kind in "iuf" and np.isfinite(observation).all()
                 and isinstance(legal_mask, np.ndarray) and legal_mask.shape == (ACTIONS,)
                 and legal_mask.dtype == np.bool_ and legal_mask.any(), "Invalid attention input")
        result = Forward(self, observation[None, :], legal_mask[None, :])
        return result.hidden[0], result.probs[0]


class ContextPolicy(AttentionPolicy):
    """V6 adds observation and interaction projections to the V5 parameter layout."""
    inputs = CONTEXT_INPUTS
    header = _CONTEXT_HEADER

    @staticmethod
    def shapes():
        from .attention import CONTEXT_SHAPES
        return CONTEXT_SHAPES


class CombatPolicy(ContextPolicy):
    """V7 adds nonlinear combat representations to the V6 observations."""
    header = _COMBAT_HEADER

    @staticmethod
    def shapes():
        from .attention import COMBAT_SHAPES
        return COMBAT_SHAPES


class ActionPolicy(CombatPolicy):
    """V8 adds numeric projections of the same visible combat observations."""
    header = _ACTION_HEADER

    @staticmethod
    def shapes():
        from .attention import ACTION_SHAPES
        return ACTION_SHAPES


class V10Policy(ActionPolicy):
    """V10 conditions attention over every legal action on visible numeric context."""
    header = _V10_HEADER

    @staticmethod
    def shapes():
        from .attention import V10_SHAPES
        return V10_SHAPES


def version(model):
    if isinstance(model, V10Policy):
        return V10_VERSION
    if isinstance(model, ActionPolicy):
        return ACTION_VERSION
    if isinstance(model, CombatPolicy):
        return COMBAT_VERSION
    if isinstance(model, ContextPolicy):
        return CONTEXT_VERSION
    if isinstance(model, AttentionPolicy):
        return ATTENTION_VERSION
    if isinstance(model, MenuPolicy):
        return MENU_VERSION
    return EMBEDDING_VERSION if isinstance(model, EmbeddingPolicy) else VERSION


def pack(model):
    """Preserve the legacy C-order float64 stream. Tag the extended layout."""
    if type(model) in (AttentionPolicy, ContextPolicy, CombatPolicy, ActionPolicy, V10Policy):
        model._topology()
        return b"".join([model.header, *(memoryview(p.astype("<f8", order="C", copy=False))
                                        for p in model._parameters())])
    inputs = MENU_INPUTS if isinstance(model, MenuPolicy) else INPUTS
    _require(type(model) in (NeuralPolicy, EmbeddingPolicy, MenuPolicy)
             and model._topology() == (inputs, _HIDDEN, ACTIONS)
             and all(type(p) is np.ndarray and p.dtype == np.float64 for p in model._parameters()),
             "Expected a finite float64 Act policy with 48 hidden units")
    header = {NeuralPolicy: b"", EmbeddingPolicy: _HEADER, MenuPolicy: _MENU_HEADER}[type(model)]
    parts = [memoryview(p.astype("<f8", order="C", copy=False)) for p in model._parameters()]
    return b"".join([header, *parts])


def unpack(data):
    _require(type(data) is bytes, "Invalid Act weight payload")
    if data.startswith((_ATTENTION_HEADER, _CONTEXT_HEADER, _COMBAT_HEADER, _ACTION_HEADER, _V10_HEADER)):
        from . import attention
        cls, size = {
            _V10_HEADER: (V10Policy, attention.V10_BYTES),
            _ACTION_HEADER: (ActionPolicy, attention.ACTION_BYTES),
            _COMBAT_HEADER: (CombatPolicy, attention.COMBAT_BYTES),
            _CONTEXT_HEADER: (ContextPolicy, attention.CONTEXT_BYTES),
            _ATTENTION_HEADER: (AttentionPolicy, attention.POLICY_BYTES),
        }[data[:len(_ATTENTION_HEADER)]]
        _require(len(data) == size, "Invalid attention payload")
        model = cls.__new__(cls)
        offset = len(cls.header)
        for name, shape in cls.shapes().items():
            values = np.frombuffer(data, "<f8", int(np.prod(shape)), offset)
            setattr(model, name, values.astype(np.float64, copy=True).reshape(shape))
            offset += values.nbytes
        model._topology()
        return model
    if len(data) == POLICY_BYTES:
        return NeuralPolicy.from_flat(np.frombuffer(data, "<f8"), INPUTS, _HIDDEN, ACTIONS)
    if len(data) == MENU_BYTES and data.startswith(_MENU_HEADER):
        values = np.frombuffer(data, "<f8", offset=len(_MENU_HEADER))
        return MenuPolicy.from_flat(values, MENU_INPUTS, _HIDDEN, ACTIONS)
    _require(len(data) == EMBEDDING_BYTES and data.startswith(_HEADER), "Invalid Act weight size or header")
    values = np.frombuffer(data, "<f8", offset=len(_HEADER))
    return EmbeddingPolicy.from_flat(values, INPUTS, _HIDDEN, ACTIONS)


def policy(seed, parent=None, *, embeddings=False, shared_menu=False):
    _require(type(embeddings) is bool and type(shared_menu) is bool and (not shared_menu or embeddings),
             "Shared menu scoring requires embeddings")
    network = MenuPolicy if shared_menu else EmbeddingPolicy if embeddings else NeuralPolicy
    model = network(MENU_INPUTS if shared_menu else INPUTS, ACTIONS, seed=seed, hidden_size=_HIDDEN)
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


def _context(state, embeddings=None, *, out=None, extra=None, details=None, act_index=0):
    hp, maximum = _number(state["current_hp"]), _number(state["max_hp"])
    limit = MAX_POTIONS + (EXTRA_POTIONS if extra is not None else 0)
    _require(0 < hp <= maximum and state["deck"] and len(state["potions"]) <= limit,
             "Invalid visible inventory")
    # Validate before caching: True and 1 otherwise produce equal tuple keys.
    cards = tuple((c["model_id"], _number(c["upgrades"])) for c in state["deck"])
    if details is not None:
        context.state(details, state, act_index, cards)
    encode_inventory = _inventory if embeddings is None else embeddings.inventory
    inventory = encode_inventory(cards, tuple(state["relics"]))
    if out is None:
        out = np.zeros(_CONTEXT, dtype=np.float64)
    out[:4] = hp / 100, maximum / 100, _number(state["gold"]) / 100, _number(state["floor"]) / 20
    rows = out[4:].reshape(4 + MAX_POTIONS, BITS)
    rows[0] = _identity(state["boss"])
    rows[1], rows[2], rows[3] = inventory
    # Caller passes a slice of the fresh, zero-filled observation.
    for i, item in enumerate(state["potions"]):
        if item is not None:
            if i < MAX_POTIONS:
                rows[4 + i] = _identity(item)
            else:
                extra.reshape(-1, BITS)[i - MAX_POTIONS] = _identity(item)
    return out


def potion_slot(i, offset):
    if i >= MAX_POTIONS:
        # Menu actions are mutually exclusive with combat, including sixth-enemy overflow.
        return MENU + MAX_CARDS + MAX_POTIONS + (i - MAX_POTIONS) * (POTION_STRIDE + 1) + offset
    if offset == POTION_STRIDE:
        return MENU + MAX_CARDS + i
    return POTION + i * POTION_STRIDE + offset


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
        index = potion_slot(i, offset)
        _require(slots[index] is None, "Ambiguous potion action")
        slots[index] = action["action_id"]


_CARD_INDEX = {name: i for i, name in enumerate(linked.CARDS)}


@lru_cache(maxsize=512)
def _creature_template(model_id, powers, intents):
    """Cache only identity, ordered power stacks and intent names. None denotes the player."""
    codes = np.zeros((3, BITS), dtype=np.float32)
    codes[0] = _identity(model_id)
    amounts = {}
    for name, amount in powers:
        amounts[name] = amounts.get(name, 0) + amount
        codes[1] += _identity(name) * (amount / 10)
    stats = [0, 0, 0, *(amounts.get(k, 0) / 10 for k in linked.POWERS)]
    if intents is not None:
        for name in intents:
            codes[2] += _identity(name)
        stats = [*(model_id == k for k in linked.ENEMIES), *stats,
                 *(k in intents for k in linked.INTENTS), 0, 0]
    features = np.asarray(stats, dtype=np.float32)
    codes.flags.writeable = features.flags.writeable = False
    return codes.reshape(-1), features


def _combat_features(frame, prefix, extra, slots, legal, overflow, campaign, embeddings, trace, act_index):
    obs, player = _pilot_view(frame["observation"])
    _require(obs.get("outstanding_choice") is None and obs.get("outstanding_rewards") is None,
             "Unexpected combat prompt")
    hand, enemies, plays = linked._combat_slots(obs, legal, potions=True, sixth_enemy=campaign,
                                                act_index=act_index if campaign else 0)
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
        codes = extra[start:start + 3 * BITS] if i <= MAX_ENEMIES else overflow[:3 * BITS]
        stats = _number(c["hp"]) / 100, _number(c["max_hp"]) / 100, _number(c["block"]) / 20
        powers = []
        for power in c["powers"]:
            name, amount = _name(power["model_id"]), power["amount"]
            _require(type(amount) is int, "Invalid power")
            powers.append((name, amount))
        if not i:
            prefix[0] = 1
            codes[:], prefix[6:6 + linked.STATS] = _creature_template(c["model_id"], tuple(powers), None)
            prefix[6:9] = stats
            continue
        intents = c["next_move"]["intents"]
        # Battleworn Dummy's timed encounter has a real, empty native move.
        if not intents:
            _require(campaign and act_index == 2 and intents == []
                     and c["model_id"] in ("BATTLE_FRIEND_V1", "BATTLE_FRIEND_V2", "BATTLE_FRIEND_V3")
                     and c["next_move"].get("id") == "NOTHING_MOVE"
                     and sum(v for k, v in powers if k == "BATTLEWORN_DUMMY_TIME_LIMIT_POWER") > 0,
                     "Missing intents")
        types = []
        damage = repeats = 0
        for intent in intents:
            types.append(_name(intent["intent_type"]))
            if intent.get("damage") is not None:
                damage += _number(intent["damage"])
                repeats += _number(intent["repeats"])
        base = linked.HEADER + (i - 1) * linked.ENEMY_WIDTH
        features = (prefix[base:base + linked.ENEMY_WIDTH] if i <= MAX_ENEMIES
                    else overflow[3 * BITS:3 * BITS + linked.ENEMY_WIDTH])
        codes[:], features[:] = _creature_template(c["model_id"], tuple(powers), tuple(types))
        features[len(linked.ENEMIES):len(linked.ENEMIES) + 3] = stats
        features[-2:] = damage / 20, repeats / 5
    for i, card in enumerate(hand):
        name = _name(card["model_id"])
        start = linked.HEADER + MAX_ENEMIES * linked.ENEMY_WIDTH + i * linked.CARD_WIDTH
        cost = card["energy_cost"]
        _require(type(cost) is int and type(card["costs_x"]) is bool, "Invalid cost")
        index = _CARD_INDEX.get(name)
        if index is not None:
            prefix[start + index] = 1
        prefix[start + linked.CARD_WIDTH - 2] = _number(card["upgrades"])
        prefix[start + linked.CARD_WIDTH - 1] = cost / 5
        start = (MAX_ENEMIES + 1) * 3 * BITS + i * (BITS + 1)
        source = embeddings if trace is None else trace.at(linked.INPUTS + _CONTEXT + start)
        extra[start:start + BITS] = _identity(name) if source is None else source.embedding(CARD, name)
        extra[start + BITS] = card["costs_x"]
    return extended


@dataclass(frozen=True)
class Decision:
    vector: np.ndarray
    slots: tuple
    extended_combat: bool = False
    embeddings: EmbeddingPolicy | None = None

    @property
    def mask(self):
        mask = np.zeros(len(self.slots), dtype=bool)
        for i, key in enumerate(self.slots):
            if key is not None:
                mask[i] = True
        return mask

    @property
    def forced(self):
        # Use the final slots, including any unavailable potion pickups.
        return self.slots.count(None) == ACTIONS - 1

    def prefix(self, mask):
        if self.extended_combat:
            return None
        if mask[MENU:].any():
            return _SHORT_MENU
        return linked.INPUTS + _CONTEXT + _COMBAT + (act_map.INPUTS if mask[MAP:MENU].any() else 0)

    def sample(self, model, rng, *, gradient=None):
        _require(self.embeddings is (model if isinstance(model, EmbeddingPolicy) else None),
                 "Decision was encoded with different embeddings")
        if gradient is not None:
            _require(type(model) is MenuPolicy, "Practice requires a v4 policy")
        if self.forced:
            # Categorical sampling still consumes a draw for a forced action.
            rng.random()
            return next(slot for slot in self.slots if slot is not None)
        mask = self.mask
        prefix = self.prefix(mask)
        if gradient is None:
            probs = model.probabilities(self.vector, mask, prefix=prefix)
        else:
            hidden, probs = model._readout(self.vector, mask, prefix=prefix)
        index = rng.choice(ACTIONS, p=probs)
        if gradient is not None:
            gradient.record(hidden, probs, mask, index)
        return self.slots[index]


def _menu_column(i):
    return INPUTS - MAX_MENU * _OPTION + i * _OPTION + len(KINDS)


def _menu_identity(embeddings, obs, action, params, identity):
    if embeddings is None:
        return _identity(identity)
    if action in ("choose_cards", "choose_option"):
        # The native option picker presents a relic or a bundle of cards.
        # Combine individual visible IDs, never a concatenated label or RPC ID.
        options = obs["outstanding_choice"]["options"]
        codes = np.zeros(BITS)
        for item in options:
            if item["option_id"] not in params["option_ids"]:
                continue
            if "cards" in item:
                for card in item["cards"]:
                    codes += embeddings.embedding(CARD, card["model_id"])
            else:
                kind = CARD if action == "choose_cards" else RELIC
                codes += embeddings.embedding(kind, item["model_id"])
        return codes
    kind = params.get("reward_kind") or params.get("entry_kind")
    if kind == "card":
        return embeddings.embedding(CARD, identity)
    if kind == "relic" or action == "choose_treasure":
        return embeddings.embedding(RELIC, identity)
    return _identity(identity)


def encode_act(frame, *, act_index=0, campaign=False, model=None):
    return _encode_decision(frame, None, act_index, campaign=campaign, model=model)


def _encode_decision(frame, legal, act_index, *, campaign=False, model=None, trace=None):
    """Optionally trace the positions of differentiable embedding lookups for PPO."""
    try:
        obs = frame["observation"]
        if legal is None:
            legal = _decision(frame, allow_prompt=True, act_index=act_index)
        _require(legal and not obs["terminal"], "Expected a live decision")
        shared = isinstance(model, MenuPolicy)
        attention = isinstance(model, AttentionPolicy)
        encoded = np.zeros(model.inputs if attention else MENU_INPUTS if shared else INPUTS, dtype=np.float32)
        detailed = isinstance(model, ContextPolicy)
        if detailed:
            options_start = ATTENTION_INPUTS + context.SHARED
            details = encoded[options_start:].reshape(MAX_MENU, context.DETAIL)
        vector = encoded[:INPUTS]
        slots = [None] * ACTIONS
        offset = linked.INPUTS
        embeddings = model if isinstance(model, EmbeddingPolicy) else None
        _context(obs["visible"], embeddings if trace is None else trace, out=vector[offset:offset + _CONTEXT],
                 extra=encoded[MENU_INPUTS:ATTENTION_INPUTS] if attention else None,
                 details=encoded[ATTENTION_INPUTS:] if detailed else None, act_index=act_index)
        offset += _CONTEXT
        kind = obs["decision"]["kind"]
        extended = False
        if kind == "combat_action":
            extended = _combat_features(frame, vector[:linked.INPUTS], vector[offset:offset + _COMBAT],
                                        slots, legal, vector[-MAX_MENU * _OPTION:], campaign, embeddings, trace, act_index)
        elif kind == "map_choice":
            _require(obs["map"]["boss"] == obs["visible"]["boss"], "Conflicting boss")
            values, choices = act_map.encode_map(frame, act_index=act_index)
            offset += _COMBAT
            vector[offset:offset + act_map.INPUTS] = values
            slots[MAP:MENU] = choices
        elif kind == "event_choice" and "sphere" in obs["event"]:
            # Use the same network for both tool and cell selection. Keep the
            # board spatially stable, including cells whose fog has cleared.
            options = menu_options(frame, act_index=act_index)
            board = obs["event"]["sphere"]
            rows = vector[-MAX_MENU * _OPTION:].reshape(MAX_MENU, _OPTION)
            rows[:len(board["hidden"]), -1] = board["hidden"]
            rows[0, -3:-1] = board["remaining"] / 6, SPHERE_TOOLS.index(board["tool"]) / 2
            for key, action, identity, _ in options:
                i = legal[key]["parameters"]["option_index"]
                slots[MENU + i] = key
                rows[i, KINDS.index(action)] = 1
                rows[i, len(KINDS):-3] = _identity(identity)
        elif kind == "card_choice" and _number(obs["outstanding_choice"]["max_select"]) > 1:
            choice = obs["outstanding_choice"]
            picks = card_picks(obs, legal, MAX_MENU)
            slots[MENU:MENU + len(picks)] = picks
            rows = vector[-MAX_MENU * _OPTION:].reshape(MAX_MENU, _OPTION)
            rows[:len(picks), KINDS.index("choose_cards")] = 1
            # Reuse menu metadata for counts and selection state; no IDs enter the vector.
            if shared:
                rows[0, -2] = 1  # Done
            else:
                rows[0, -3:] = (choice["min_select"] / MAX_MENU, choice["max_select"] / MAX_MENU,
                                len(choice["selected_ids"]) / MAX_MENU)
            for i, item in enumerate(choice["options"], 1):
                if detailed:
                    context.level(details[i], item.get("upgrades"))
                name = _name(item["model_id"])
                source = embeddings if trace is None else trace.at(_menu_column(i))
                rows[i, len(KINDS):-3] = _identity(name) if source is None else source.embedding(CARD, name)
                rows[i, -1] = picks[i] is None
        else:
            nested = obs.get("outstanding_choice") is not None or obs.get("outstanding_rewards") is not None
            options = follow_up(obs, legal, MAX_MENU) if nested else menu_options(frame, act_index=act_index)
            _require(len(options) <= MAX_MENU, "Too many menu choices")
            rows = vector[-MAX_MENU * _OPTION:].reshape(MAX_MENU, _OPTION)
            for i, (key, action, identity, cost) in enumerate(options):
                params = legal[key]["parameters"]
                if detailed:
                    context.offer(details[i], obs, action, params)
                slots[MENU + i] = key
                rows[i, KINDS.index(action)] = 1
                if identity:
                    source = embeddings if trace is None else trace.at(_menu_column(i))
                    rows[i, len(KINDS):-3] = _menu_identity(source, obs, action, params, identity)
                elif shared and "reward_kind" in params:
                    # Gold has no model ID. Skips identify the type of group they resolve.
                    rows[i, len(KINDS):-3] = _identity(params["reward_kind"])
                rows[i, -3:] = cost / 100, params.get("option_index") == -1, params.get("is_proceed", False)
                if shared and params.get("option_ids") == []:
                    rows[i, -2] = 1
        if shared and kind not in ("map_choice", "combat_action") and not (
                kind == "event_choice" and "sphere" in obs["event"]):
            encoded[INPUTS] = 1
            if kind == "card_choice":
                choice = obs["outstanding_choice"]
                purpose = card_purpose(choice, in_combat=obs.get("combat") is not None)
                encoded[INPUTS + 1 + PURPOSES.index(purpose)] = 1
                encoded[MENU_INPUTS - 3:MENU_INPUTS] = (choice["min_select"] / MAX_MENU,
                                                       choice["max_select"] / MAX_MENU,
                                                       len(choice.get("selected_ids", [])) / MAX_MENU)
        _require({s for s in slots if s is not None} == legal.keys() and np.isfinite(vector).all(),
                 "Incomplete policy menu")
        if kind in ("custom_reward_choice", "room_reward_choice") and None not in obs["visible"]["potions"]:
            # The host enumerates every unclaimed potion even when pickup is a
            # no-op. Validate the complete offer first and preserve slot order.
            for i, (key, action, _, _) in enumerate(options):
                if (action in ("choose_custom_reward", "choose_room_reward")
                        and legal[key]["parameters"]["reward_kind"] == "potion"):
                    slots[MENU + i] = None
            _require(any(s is not None for s in slots), "No available custom reward")
        return Decision(encoded, tuple(slots), extended, embeddings)
    except (KeyError, AttributeError, TypeError, IndexError, OverflowError) as exc:
        raise ValueError("Unsupported Act 1 input") from exc
