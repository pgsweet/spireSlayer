"""Versioned, simulator-only two-fight observations and legal neural choices."""

from dataclasses import dataclass

import numpy as np

from .act_one import _combat, _decision, _require
from .observations import MAX_CARDS, MAX_ENEMIES
from .policy import NeuralPolicy
from .room_choices import room_action_ids
from .two_fights import _enemy_roster, _name, _number

VERSION = 1
CARDS = ("STRIKE_IRONCLAD", "DEFEND_IRONCLAD", "BASH", "SLIMED",
         "SETUP_STRIKE", "TREMBLE", "BLOOD_WALL")
ENEMIES = ("LEAF_SLIME_S", "LEAF_SLIME_M", "TWIG_SLIME_S", "TWIG_SLIME_M",
           "NIBBIT", "FUZZY_WURM_CRAWLER")
POWERS = ("STRENGTH_POWER", "VULNERABLE_POWER", "WEAK_POWER", "FRAIL_POWER", "SETUP_STRIKE_POWER")
INTENTS = ("Attack", "Buff", "Defend", "StatusCard", "Debuff")

# Prompt, gold, energy, max energy, turn, player stats, reward deck counts.
STATS = 3 + len(POWERS)
HEADER = 6 + STATS + len(CARDS)
ENEMY_WIDTH = len(ENEMIES) + STATS + len(INTENTS) + 2
CARD_WIDTH = len(CARDS) + 2
INPUTS = HEADER + MAX_ENEMIES * ENEMY_WIDTH + MAX_CARDS * CARD_WIDTH

# Hand-major: untargeted first, then one slot per visible living enemy.
STRIDE = MAX_ENEMIES + 1
END_TURN = MAX_CARDS * STRIDE
OFFER = END_TURN + 1
SKIP = OFFER + MAX_CARDS
ACTIONS = SKIP + 1


@dataclass(frozen=True)
class LinkedDecision:
    vector: np.ndarray
    action_ids: tuple[str | None, ...]

    @property
    def mask(self):
        return np.array([key is not None for key in self.action_ids])

    def sample(self, policy: NeuralPolicy, rng: np.random.Generator) -> str:
        probabilities = policy.probabilities(self.vector, self.mask)
        index = rng.choice(ACTIONS, p=probabilities)
        return _name(self.action_ids[index])


def combat_slots(frame, *, potions=False, act_index=0):
    """Match the complete native action set against an independent hand query."""
    return _combat_slots(frame["observation"], _decision(frame, act_index=act_index), potions)


def _combat_slots(obs, legal, potions, *, sixth_enemy=False, act_index=0):
    combat = obs["combat"]
    _require(_combat(obs, legal, act_index=act_index) is None and combat["phase"] == "Play", "Not a player decision")
    roster = _enemy_roster(obs)
    enemies = [c for c in combat["creatures"] if c["combat_id"] in roster and c["alive"]]
    rows = {c["combat_id"]: i + 1 for i, c in enumerate(enemies)}
    hand, = [p["cards"] for p in combat["piles"] if p["name"] == "Hand"]
    targets = combat["playable_targets"]
    _require(len(rows) <= MAX_ENEMIES + (1 if sixth_enemy else 0), "Too many living enemies")
    _require(isinstance(hand, list) and isinstance(targets, list)
             and len(hand) == len(targets) <= MAX_CARDS, "Invalid hand or target count")
    _require(len({_number(c["net_id"]) for c in hand}) == len(hand), "Duplicate card network ID")
    _require(len({_name(c["instance_id"]) for c in hand}) == len(hand), "Duplicate card instance ID")

    expected = {}
    for i, (card, ids) in enumerate(zip(hand, targets, strict=True)):
        kind = card["target_type"]
        _require(kind in ("AnyEnemy", "Self", "AllEnemies", "None", "RandomEnemy"), "Unsupported targeting")
        if ids is None:
            continue
        _require(isinstance(ids, list) and bool(ids) == (kind == "AnyEnemy")
                 and all(_number(t) in rows for t in ids) and len(set(ids)) == len(ids),
                 "Invalid native targets")
        for target in ids or [None]:
            key = (card["net_id"], card["instance_id"], target)
            row = 0 if target is None else rows[target]
            # Campaign-only overflow follows the unchanged linked output block.
            expected[key] = i * STRIDE + row if row <= MAX_ENEMIES else ACTIONS + i

    slots = [None] * (ACTIONS + (MAX_CARDS if len(rows) > MAX_ENEMIES else 0))
    for action_id, action in legal.items():
        params = action["parameters"]
        if potions and action["kind"] in ("use_potion", "discard_potion"):
            continue  # Act policy validates and assigns potion slots separately.
        if action["kind"] == "end_turn":
            _require(params == {} and slots[END_TURN] is None, "Invalid End Turn")
            slots[END_TURN] = action_id
            continue
        _require(action["kind"] == "play_card", "Unsupported combat action")
        target = params["target_id"]
        key = (_number(params["card_id"]), _name(params["instance_id"]),
               None if target is None else _number(target))
        _require(key in expected, "Unexpected card or target")
        slots[expected.pop(key)] = action_id
    _require(not expected and slots[END_TURN] is not None, "Incomplete combat menu")
    return hand, enemies, slots


def _stats(creature):
    hp, maximum = _number(creature["hp"]), _number(creature["max_hp"])
    _require(0 < hp <= maximum, "Invalid living HP")
    amounts = {}
    for power in creature["powers"]:
        key = power["model_id"]
        _require(key in POWERS and key not in amounts and type(power["amount"]) is int,
                 "Unsupported power")
        amounts[key] = power["amount"]
    return [hp / 100, maximum / 100, _number(creature["block"]) / 20,
            *(amounts.get(k, 0) / 10 for k in POWERS)]


def _enemy(creature):
    name = creature["model_id"]
    _require(name in ENEMIES, "Unsupported enemy")
    intents = {}
    for intent in creature["next_move"]["intents"]:
        key = intent["intent_type"]
        _require(key in INTENTS and key not in intents, "Unsupported intent")
        intents[key] = intent
    _require(intents, "No intent")
    attack = intents.get("Attack")
    return [*(name == k for k in ENEMIES), *_stats(creature), *(k in intents for k in INTENTS),
            _number(attack["damage"]) / 20 if attack else 0,
            _number(attack["repeats"]) / 5 if attack else 0]


def _reward(frame, vector):
    room_action_ids(frame)
    obs = frame["observation"]
    room = obs["room_rewards"]
    offer, = [r for r in room["rewards"] if not r["resolved"]]
    _require(offer["kind"] == "card", "Expected only a card choice")
    cards = offer["options"]
    _require(len(cards) <= MAX_CARDS, "Too many offered cards")
    vector[1] = 1
    _require(_number(room["current_hp"]) > 0 and isinstance(obs["run"]["deck"], list)
             and obs["run"]["deck"], "Expected a living player with a deck")
    vector[6] = room["current_hp"] / 100
    for name in obs["run"]["deck"]:
        vector[HEADER - len(CARDS) + CARDS.index(name)] += 0.1
    slots = [None] * ACTIONS
    for action in frame["legal_actions"]:
        params = action["parameters"]
        if params.get("reward_index") == offer["reward_index"]:
            index = params["option_index"]
            slots[SKIP if index == -1 else OFFER + index] = action["action_id"]
    return cards, slots


def encode_linked(frame: dict) -> LinkedDecision:
    """No seed, hidden pile order, RPC identity, scoring fields or event feed as features."""
    try:
        obs = frame["observation"]
        kind = obs["decision"]["kind"]
        vector = np.zeros(INPUTS, dtype=np.float32)
        vector[2] = _number(obs["run"]["gold"]) / 100
        if kind == "combat_action":
            cards, enemies, slots = combat_slots(frame)
            combat = obs["combat"]
            vector[0] = 1
            vector[3:6] = [_number(combat[k]) / 10 for k in ("energy", "max_energy", "turn")]
            player, = [c for c in combat["creatures"] if c["side"] == "Player"]
            vector[6:6 + STATS] = _stats(player)
            for i, enemy in enumerate(enemies):
                start = HEADER + i * ENEMY_WIDTH
                vector[start:start + ENEMY_WIDTH] = _enemy(enemy)
        else:
            _require(kind == "room_reward_choice", "Unsupported decision")
            cards, slots = _reward(frame, vector)
        for i, card in enumerate(cards):
            start = HEADER + MAX_ENEMIES * ENEMY_WIDTH + i * CARD_WIDTH
            vector[start + CARDS.index(card["model_id"])] = 1
            vector[start + len(CARDS)] = _number(card["upgrades"])
            if kind == "combat_action":
                _require(card["costs_x"] is False, "Unsupported variable cost")
                vector[start + len(CARDS) + 1] = _number(card["energy_cost"]) / 5
        return LinkedDecision(vector, tuple(slots))
    except (KeyError, IndexError, TypeError, AttributeError, OverflowError) as exc:
        raise ValueError("Malformed linked decision") from exc
