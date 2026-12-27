"""Paired synthetic combat probabilities for frozen assessment reports only."""

from itertools import product
from statistics import fmean

from .training.act_one import _require


_INTENTS = {"defend_attack": "attack12", "defend_buff": "buff", "defend_defend": "defend"}
_FINISHES = {"strike_exact": "strike_exact", "strike_short": "strike_short",
             "two_exact": "two_strikes_exact", "two_short": "two_strikes_short"}
_PLAYER_HP = (18, 38, 58, 78)


def validate(data):
    _require(isinstance(data, dict) and data.keys() == _INTENTS.keys() | _FINISHES.keys()
             and all(type(v) is float and 0 <= v <= 1 for v in data.values()), "Invalid combat probe")


def measure(actor):
    """Use the live probability path without a game, action draw or optimizer step."""
    # The standalone probe imports the checkpoint reader for its CLI.
    from live import ppo_probe, reward_probe
    from live.advisor import PPOActor

    frozen = PPOActor(0, 0, actor)
    frames = dict(ppo_probe.scenarios())

    def probability(key, frame, hp, actions):
        obs = frame["observation"]
        obs["visible"]["current_hp"] = obs["combat"]["creatures"][0]["hp"] = hp
        rows = reward_probe._checked(frozen, key, frame)
        probs = {row["action_id"]: row["probability"] for row in rows}
        _require(actions <= probs.keys(), "Missing combat probe action")
        return sum(probs[a] for a in actions)

    result = {}
    for key, name in _INTENTS.items():
        frame = frames[name]
        foe = frame["observation"]["combat"]["creatures"][1]
        values = []
        for hp, enemy_hp in product(_PLAYER_HP, (12, 25, 38)):
            foe["hp"] = enemy_hp
            values.append(probability(key, frame, hp, {"play:1:none"}))
        result[key] = fmean(values)
    for key, name in _FINISHES.items():
        frame = frames[name]
        foe = frame["observation"]["combat"]["creatures"][1]
        total = foe["hp"]
        actions = {"play:0:1", "play:2:1"} if key.startswith("two_") else {"play:0:1"}
        values = []
        # Keep HP + block constant as block varies. Reuse each configuration
        # with one extra enemy HP to distinguish aggression from sensitivity.
        for hp, incoming, block in product(_PLAYER_HP, (5, 8, 12), (0, 1, 2)):
            foe.update(hp=total - block, block=block)
            foe["next_move"]["intents"][0]["damage"] = incoming
            values.append(probability(key, frame, hp, actions))
        result[key] = fmean(values)
    validate(result)
    return result
