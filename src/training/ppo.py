"""Clipped PPO with a training-only critic and optional outcome prediction."""

from copy import deepcopy
from dataclasses import dataclass, field, replace
from functools import lru_cache
from hashlib import sha256
from math import sqrt
from struct import Struct
from types import SimpleNamespace

import numpy as np

from . import act_policy as act, attention, counterfactual, ppo_net
from .act_one import _require
from ..ppo_profile import collect, record, timed

VERSION = "ppo-v1"
ATTENTION_VERSION = "ppo-v2"
CONTEXT_VERSION = "ppo-v3"
COMBAT_VERSION = "ppo-v4"
ACTION_VERSION = "ppo-v5"
TURN_VERSION = "ppo-v6"
V10_VERSION = "ppo-v7"
OUTCOME_WEIGHT = 0.1
EPOCHS = 3
MINIBATCH = 256
LEARNING_RATE = 0.0001
PILOT_RATE = 0.00003
V10_RATE = PILOT_RATE
FOCUS_STEP = 0.03
FORECAST_WEIGHT = 0.20
PAIR_PREDICTION_STEP = 0.01
# V9 uses the V8 actor unchanged. The checkpoint spec pins these training settings.
V9_RATE = 0.00006
EXPLORATION = 0.01
DRIFT = 0.5
MENU_LAMBDA = 0.99
CLIP = 0.2
MAX_NORM = 0.5
MAX_KL = 0.02
LAMBDA = 0.97
ENTROPY_BONUS = 0.01
VALUE_WEIGHT = 0.5
# Rewards are integer tenths. One unit here represents 100 displayed fitness points.
REWARD_SCALE = 1000.0
RELIC_BONUS = 20  # Two displayed points, applied only to experimental training targets.

_HEADER = Struct("<8sQ")
_TAG = VERSION.encode().ljust(8, b"\0")
_CRITIC = act._HIDDEN + 1
_PARAMETERS = (act.MENU_BYTES - len(act._MENU_HEADER)) // 8 + _CRITIC
STATE_BYTES = _HEADER.size + act.MENU_BYTES + 8 * (_CRITIC + 2 * _PARAMETERS) + 32
_ATTENTION_TAG = ATTENTION_VERSION.encode().ljust(8, b"\0")
_AUXILIARY = (attention.VALUE + 1, 4)  # value, fight survival, act clear, victory
_AUX_SIZE = int(np.prod(_AUXILIARY))
_V5_PARAMETERS = (attention.POLICY_BYTES - len(act._ATTENTION_HEADER)) // 8 + _AUX_SIZE
ATTENTION_BYTES = _HEADER.size + attention.POLICY_BYTES + 8 * (_AUX_SIZE + 2 * _V5_PARAMETERS) + 32
_CONTEXT_TAG = CONTEXT_VERSION.encode().ljust(8, b"\0")
_LONG = (attention.VALUE + 1, 8)  # V5 plus fight HP, next boss, five floors, remaining progress
_LONG_SIZE = int(np.prod(_LONG))
_V6_PARAMETERS = (attention.CONTEXT_BYTES - len(act._CONTEXT_HEADER)) // 8 + _LONG_SIZE
CONTEXT_BYTES = _HEADER.size + attention.CONTEXT_BYTES + 8 * (_LONG_SIZE + 2 * _V6_PARAMETERS) + 32
_COMBAT_TAG = COMBAT_VERSION.encode().ljust(8, b"\0")
_COMBAT = (attention.VALUE + 1, 11)  # V6 plus defeat this turn, HP loss and fight duration
_COMBAT_SIZE = int(np.prod(_COMBAT))
_V7_PARAMETERS = (attention.COMBAT_BYTES - len(act._COMBAT_HEADER)) // 8 + _COMBAT_SIZE
COMBAT_BYTES = _HEADER.size + attention.COMBAT_BYTES + 8 * (_COMBAT_SIZE + 2 * _V7_PARAMETERS) + 32
_ACTION_TAG = ACTION_VERSION.encode().ljust(8, b"\0")
_ACTION = (attention.VALUE + 1, 14)  # V7 plus immediate enemy HP loss, player HP loss and defeat
_ACTION_SIZE = int(np.prod(_ACTION))
_V8_PARAMETERS = (attention.ACTION_BYTES - len(act._ACTION_HEADER)) // 8 + _ACTION_SIZE
ACTION_BYTES = _HEADER.size + attention.ACTION_BYTES + 8 * (_ACTION_SIZE + 2 * _V8_PARAMETERS) + 32
_TURN_TAG = TURN_VERSION.encode().ljust(8, b"\0")
_TURN = (attention.KEY, 3)
_TURN_SIZE = int(np.prod(_TURN))
TURN_BYTES = ACTION_BYTES + 3 * 8 * _TURN_SIZE  # residual projection and both Adam moments
_V10_TAG = V10_VERSION.encode().ljust(8, b"\0")
_V10_PARAMETERS = (attention.V10_BYTES - len(act._V10_HEADER)) // 8 + _ACTION_SIZE + _TURN_SIZE
V10_BYTES = _HEADER.size + attention.V10_BYTES + 8 * (_ACTION_SIZE + _TURN_SIZE + 2 * _V10_PARAMETERS) + 32
_FORMATS = {
    act.V10Policy: (_V10_TAG, V10_BYTES, attention.V10_BYTES, _ACTION, _V10_PARAMETERS),
    act.ActionPolicy: (_ACTION_TAG, ACTION_BYTES, attention.ACTION_BYTES, _ACTION, _V8_PARAMETERS),
    act.CombatPolicy: (_COMBAT_TAG, COMBAT_BYTES, attention.COMBAT_BYTES, _COMBAT, _V7_PARAMETERS),
    act.MenuPolicy: (_TAG, STATE_BYTES, act.MENU_BYTES, (_CRITIC,), _PARAMETERS),
    act.AttentionPolicy: (_ATTENTION_TAG, ATTENTION_BYTES, attention.POLICY_BYTES, _AUXILIARY, _V5_PARAMETERS),
    act.ContextPolicy: (_CONTEXT_TAG, CONTEXT_BYTES, attention.CONTEXT_BYTES, _LONG, _V6_PARAMETERS),
}


@dataclass
class State:
    actor: act.MenuPolicy
    critic: np.ndarray
    first: tuple
    second: tuple
    step: int = 0
    turn: np.ndarray | None = None

    def parameters(self):
        params = (*self.actor._parameters(), self.critic)
        return params if self.turn is None else (*params, self.turn)

    def validate(self):
        larger = isinstance(self.actor, act.AttentionPolicy)
        topology = (self.actor.inputs, attention.HIDDEN) if larger else (act.MENU_INPUTS, act._HIDDEN)
        _require(type(self.actor) in _FORMATS and
                 self.actor._topology() == (*topology, act.ACTIONS)
                 and type(self.step) is int and 0 <= self.step < 2**63
                 and type(self.critic) is np.ndarray and self.critic.shape == _FORMATS[type(self.actor)][3],
                 "Invalid PPO state")
        params = self.parameters()
        _require((self.turn is None and type(self.actor) is not act.V10Policy) or
                 (isinstance(self.actor, act.ActionPolicy) and type(self.turn) is np.ndarray
                  and self.turn.shape == _TURN), "Invalid turn projection")
        _require(len(params) == len(self.first) == len(self.second), "Invalid PPO optimizer size")
        for weight, m, v in zip(params, self.first, self.second, strict=True):
            _require(all(type(p) is np.ndarray and p.dtype == np.float64 and p.shape == weight.shape
                         and np.isfinite(p).all() for p in (weight, m, v))
                     and (v >= 0).all() and (self.step or not (m.any() or v.any())),
                     "Invalid PPO weights or moments")


def initialize(actor):
    """Start a fresh optimizer. Do not attach training state to the supplied policy."""
    _require(type(actor) in _FORMATS, "Expected a PPO policy")
    critic = np.zeros(_FORMATS[type(actor)][3])
    turn = np.zeros(_TURN) if type(actor) is act.V10Policy else None
    heads = (critic,) if turn is None else (critic, turn)
    params = (*actor._parameters(), *heads)
    state = State(deepcopy(actor), critic, *(tuple(np.zeros_like(w) for w in params) for _ in range(2)), turn=turn)
    state.validate()
    return state


def upgrade(state):
    """Extend a verified V5 learner on private copies, with no initial policy shift."""
    state.validate()
    _require(type(state.actor) is act.AttentionPolicy, "Only V5 can upgrade to V6")
    return _extend(state, act.ContextPolicy, ("composition", "interaction"))


def upgrade_combat(state):
    """Keep V6 predictions exact until the new output projections learn."""
    state.validate()
    _require(type(state.actor) is act.ContextPolicy, "Only V6 can upgrade to V7")
    return _extend(state, act.CombatPolicy, attention.COMBAT_OUTPUTS)


def upgrade_action(state):
    """Copy V7 with neutral numeric projections and action prediction heads."""
    state.validate()
    _require(type(state.actor) is act.CombatPolicy, "Only V7 can upgrade to V8")
    return _extend(state, act.ActionPolicy, attention.ACTION_OUTPUTS)


def upgrade_turn(state):
    """Add a neutral training-only residual without replacing any V8 weights or moments."""
    state.validate()
    _require(type(state.actor) is act.ActionPolicy and state.turn is None, "Expected original V8 learner")
    result = deepcopy(state)
    result.turn = np.zeros(_TURN)
    result.first = (*result.first, np.zeros(_TURN))
    result.second = (*result.second, np.zeros(_TURN))
    result.validate()
    return result


def upgrade_v10(state):
    """Extend a V8 state with a neutral numeric query, retaining independent copies of both heads."""
    state.validate()
    _require(type(state.actor) is act.ActionPolicy, "V10 transfer requires a V8 state")
    if state.turn is None:
        state = upgrade_turn(state)
    actor = act.V10Policy(seed=0)
    for name in state.actor.shapes():
        setattr(actor, name, getattr(state.actor, name).copy())
    for name in attention.V10_OUTPUTS:
        getattr(actor, name).fill(0)
    added = actor._parameters()[len(state.actor.shapes()):]

    def expand(moments):
        return (*(v.copy() for v in moments[:-2]), *(np.zeros_like(v) for v in added),
                moments[-2].copy(), moments[-1].copy())

    result = State(actor, state.critic.copy(), expand(state.first), expand(state.second),
                   state.step, state.turn.copy())
    result.validate()
    return result


def _extend(state, cls, outputs):
    actor = cls(seed=0)
    old = state.actor.shapes()
    for name in old:
        setattr(actor, name, getattr(state.actor, name).copy())
    for name in outputs:
        getattr(actor, name).fill(0)

    def expand(critic):
        result = np.zeros(_FORMATS[cls][3])
        result[:, :critic.shape[1]] = critic
        return result

    def extend(moments):
        added = actor._parameters()[len(old):]
        return (*(v.copy() for v in moments[:-1]), *(np.zeros_like(v) for v in added), expand(moments[-1]))

    result = State(actor, expand(state.critic), extend(state.first), extend(state.second), state.step)
    result.validate()
    return result


def pack(state):
    """Fixed-width, checksummed actor, critic and Adam moments in little-endian order."""
    state.validate()
    tag = (_TURN_TAG if state.turn is not None and type(state.actor) is act.ActionPolicy
           else _FORMATS[type(state.actor)][0])
    heads = (state.critic,) if state.turn is None else (state.critic, state.turn)
    data = b"".join([_HEADER.pack(tag, state.step), act.pack(state.actor),
                     *(memoryview(w.astype("<f8", order="C", copy=False))
                       for w in (*heads, *state.first, *state.second))])
    return data + sha256(data).digest()


def unpack(data):
    _require(type(data) is bytes, "Invalid PPO checkpoint")
    revised = data.startswith(_TURN_TAG)
    cls = act.ActionPolicy if revised else next((kind for kind, fmt in _FORMATS.items()
                                                 if data.startswith(fmt[0])), None)
    _require(cls is not None, "Invalid PPO checkpoint")
    _, length, actor_size, shape, count = _FORMATS[cls]
    if revised:
        length, count = TURN_BYTES, count + _TURN_SIZE
    _require(len(data) == length and sha256(memoryview(data)[:-32]).digest() == data[-32:], "Invalid PPO checkpoint")
    _, step = _HEADER.unpack_from(data)
    start = _HEADER.size + actor_size
    actor = act.unpack(data[_HEADER.size:start])
    _require(type(actor) is cls, "Mismatched PPO checkpoint")
    size = int(np.prod(shape))
    has_turn = revised or cls is act.V10Policy
    heads = size + (_TURN_SIZE if has_turn else 0)
    values = np.frombuffer(data, "<f8", count=heads + 2 * count, offset=start).astype(np.float64, copy=True)
    critic = values[:size].reshape(shape)
    turn = values[size:heads].reshape(_TURN) if has_turn else None
    params = (*actor._parameters(), critic, turn) if has_turn else (*actor._parameters(), critic)
    offsets = np.cumsum([w.size for w in params[:-1]])

    def moments(block):
        return tuple(v.reshape(w.shape) for v, w in
                     zip(np.split(block, offsets), params, strict=True))

    state = State(actor, critic, moments(values[heads:heads + count]), moments(values[heads + count:]), step, turn)
    state.validate()
    return state


def _gae(rewards, values, decay=LAMBDA):
    """One complete episode with zero terminal bootstrap and undiscounted campaign return."""
    advantage = np.empty(len(values))
    next_value = carry = 0.0
    for i in reversed(range(len(values))):
        carry = rewards[i] / REWARD_SCALE + next_value - values[i] + decay * carry
        advantage[i] = carry
        next_value = values[i]
    return advantage


def relic_pickups(path):
    """Indices of skippable relic picks confirmed by the next recorded inventory."""
    picked = []
    for i in range(len(path) - 1):
        frame, key, _ = path[i]
        obs = frame["observation"]
        if obs["decision"]["kind"] not in (
                "treasure_relic_choice", "room_reward_choice", "custom_reward_choice"):
            continue
        # The rollout has already verified each complete menu and the selected ID.
        choice = next(a for a in frame["legal_actions"] if a["action_id"] == key)
        kind, params = choice["kind"], choice["parameters"]
        if kind in ("choose_room_reward", "choose_custom_reward"):
            if params["reward_kind"] != "relic":
                continue
            # A linked alternative costs another reward, even if it costs no gold.
            if kind == "choose_custom_reward" and (
                    params["child_index"] != -1 or not obs["outstanding_rewards"]["can_skip"]):
                continue
        elif kind != "choose_treasure":
            continue
        name = params["model_id"]
        after = path[i + 1][0]["observation"]["visible"]["relics"]
        if name and after.count(name) > obs["visible"]["relics"].count(name):
            picked.append(i)
    return tuple(picked)


@dataclass
class Prepared:
    """Compact replay from a trusted local encoder. Never accepted from a game host."""
    actor_hash: str
    critic: np.ndarray
    samples: list
    rewards: list
    menus: list
    pickups: tuple
    outcomes: list | None = None
    diagnostics: dict | None = None
    timing: dict | None = field(default=None, compare=False, repr=False)
    contrast: counterfactual.Contrast | None = None
    failed_alternative: bool = False

    def __len__(self):
        return len(self.samples)


def init_encoder(buffer):
    """Child process initializer. Cache only this pool's latest verified actor."""
    from threadpoolctl import threadpool_limits
    # Replay is already parallel across processes. Keep BLAS from launching
    # another team per matrix multiply while the game workers are also busy.
    threadpool_limits(limits=1, user_api="blas")
    global _actor_buffer
    _actor_buffer = buffer
    _shared_actor.cache_clear()


@lru_cache(maxsize=1)
def _shared_actor(fingerprint):
    return _frozen(bytes(_actor_buffer), fingerprint)


def _frozen(payload, fingerprint):
    _require(sha256(payload).hexdigest() == fingerprint, "Changed replay policy")
    actor = act.unpack(payload)
    actor.freeze_embeddings()
    return actor


def prepare_shared(case, fingerprint, packet, critic, *, profile=False, timing=None, paired=False,
                   pair_version=counterfactual.VERSION):
    if not profile:
        return prepare(case, fingerprint, packet, _shared_actor(fingerprint), critic,
                       paired=paired, pair_version=pair_version)
    with collect() as data, timed("replay"):
        data.update(timing or {})
        result = prepare(case, fingerprint, packet, _shared_actor(fingerprint), critic,
                         paired=paired, pair_version=pair_version)
    result.timing = dict(data)
    return result


def prepare(case, fingerprint, packet, actor, critic, *, paired=False, pair_version=counterfactual.VERSION):
    """Verify a worker packet and encode it once, in parallel with later simulations."""
    from . import rollout
    frozen = SimpleNamespace(actor=actor, critic=critic)
    samples = []
    outcomes = [] if isinstance(actor, act.AttentionPolicy) else None
    path = rollout.unpack(case, fingerprint, packet, frozen, samples=samples, outcomes=outcomes)
    diagnostics = None
    if isinstance(actor, act.CombatPolicy):
        from . import decision_stats
        diagnostics = decision_stats.count(path, outcomes if isinstance(actor, act.ActionPolicy) else None)
    contrast = (None if paired is False else
                counterfactual.verify(case, fingerprint, actor, path, paired, version=pair_version, outcomes=outcomes))
    return Prepared(fingerprint, critic.copy(), samples, [row[2] for row in path], _menus(path),
                    relic_pickups(path), outcomes, diagnostics, contrast=contrast, failed_alternative=paired is None)


def _menus(path):
    return [i for i, (frame, _, _) in enumerate(path) if frame["observation"].get("combat") is None]


def _advantages(path, values, *, extended, relic_bonus, v9=False):
    """Keep the raw trial rewards intact, including for the outcome-only control."""
    ready = isinstance(path, Prepared)
    rewards = path.rewards.copy() if ready else [row[2] for row in path]
    if relic_bonus:
        for i in (path.pickups if ready else relic_pickups(path)):
            rewards[i] += RELIC_BONUS
    advantages = _gae(rewards, values)
    if extended:
        # For noncombat choices, use one lambda decay per such choice. Accumulate
        # intervening combat rewards undiscounted and bootstrap at the next menu.
        # Combat choices (including nested prompts) retain per-decision GAE.
        menus = path.menus if ready else _menus(path)
        if menus:
            totals = [sum(rewards[i:j]) for i, j in zip(menus, menus[1:] + [len(path)], strict=True)]
            advantages[menus] = _gae(totals, [values[i] for i in menus], MENU_LAMBDA if v9 else LAMBDA)
    return advantages


def _loss(batch, advantage, target, *, v9=False, weighted=False):
    """Derivatives of the clipped policy loss, value regression and entropy bonus."""
    p, old, picked = batch.probs, batch.old, batch.actions
    n = len(advantage)
    ratio = p[picked] / old[picked]
    clipped = ratio.clip(1 - CLIP, 1 + CLIP)
    surrogate = np.minimum(advantage * ratio, advantage * clipped)
    # The clipped side is constant only for helpful excursions past the bound.
    active = advantage * ratio <= advantage * clipped
    factor = -np.where(active, advantage * ratio, 0.0) / n
    dlogits = -factor[:, None] * p
    dlogits[picked] += factor

    logp = np.log(np.maximum(p, np.finfo(float).tiny))
    entropy = -(p * logp).sum(axis=1)
    dlogits += ENTROPY_BONUS / n * p * (logp + entropy[:, None])
    if v9:
        # Gradients of KL(uniform legal || policy) and KL(collector || policy).
        # Include even legal actions whose probability underflowed to zero.
        uniform = batch.mask / batch.mask.sum(axis=1, keepdims=True)
        dlogits += (EXPLORATION * (p - uniform) + DRIFT * (p - old)) / n
    elif weighted:
        dlogits += DRIFT * (p - old) / n
    error = batch.values - target
    dvalue = VALUE_WEIGHT / n * error
    kl = (old * (np.log(np.maximum(old, np.finfo(float).tiny)) - logp)).sum() / n
    metrics = np.array([-surrogate.mean(), 0.5 * np.mean(error ** 2), entropy.mean(), max(0.0, kl)])
    _require(np.isfinite(metrics).all(), "Invalid PPO loss")
    return metrics, dlogits, dvalue


def _outcome_loss(logits, labels):
    """Cross entropy on observed results, with fractional targets for HP and progress."""
    mask = labels != -1
    count = mask.sum()
    error = np.logaddexp(0, logits) - labels * logits
    loss = error[mask].sum() / count
    probability = np.exp(-np.logaddexp(0, -logits))
    return loss, (probability - labels) * mask * (OUTCOME_WEIGHT / count)


def _adam(state, grads, scratch, *, learning_rate=LEARNING_RATE):
    """Consume the private gradients, sharing one temporary across all layers and minibatches."""
    norm = sqrt(sum((g * g).sum() for g in grads))
    _require(np.isfinite(norm), "Nonfinite PPO gradient")
    scale = MAX_NORM / max(norm, MAX_NORM)
    state.step += 1
    correction = sqrt(1 - 0.999**state.step)
    rate = learning_rate * correction / (1 - 0.9**state.step)
    for param, grad, m, v in zip(state.parameters(), grads, state.first, state.second, strict=True):
        tmp = scratch[:grad.size].reshape(grad.shape)
        grad *= scale
        m *= 0.9
        m += np.multiply(grad, 0.1, out=tmp)
        v *= 0.999
        np.square(grad, out=grad)
        grad *= 0.001
        v += grad
        np.sqrt(v, out=tmp)
        tmp += 1e-5 * correction
        np.multiply(m, rate, out=grad)
        grad /= tmp
        param -= grad


def _check_cancel(cancelled):
    if cancelled.is_set():
        raise InterruptedError


def rate(*, v10=False, v9=False, slow=False):
    if v10:
        return V10_RATE
    if v9:
        return V9_RATE
    return PILOT_RATE if slow else LEARNING_RATE


def _focus(result, samples, contrasts, cancelled, *, separate_health=False):
    """Apply one bounded contrast step to V10's numeric query after ordinary PPO."""
    _check_cancel(cancelled)
    indices = np.flatnonzero(contrasts.any(axis=1))
    if not len(indices):
        return
    # Recompute only the verified, non-tied decisions at the updated weights.
    # Both backends use this small CPU batch. Leave Adam and the critic alone.
    with timed("backward"):
        batch = attention.Batch(result, [samples[i] for i in indices])
        grads = batch.backward(-contrasts[indices], np.zeros_like(batch.values), np.zeros_like(batch.outcomes))
        gradient = grads[list(result.actor.shapes()).index("gauge_query")]
        if separate_health:
            # Shared player and energy gradients can dominate rare HP bands.
            # Clip the two disjoint groups separately, without a second pass.
            rows = attention.FOE_HEALTH_GAUGES
            norm = np.linalg.norm(gradient[rows])
            _require(np.isfinite(norm), "Nonfinite enemy replay gradient")
            result.actor.gauge_query[rows] -= gradient[rows] * (FOCUS_STEP / max(1., norm))
            gradient[rows] = 0
        norm = np.linalg.norm(gradient)
        _require(np.isfinite(norm), "Nonfinite focused replay gradient")
        result.actor.gauge_query -= gradient * (FOCUS_STEP / max(1., norm))
    _check_cancel(cancelled)
    result.validate()


def _turn_wins(labels):
    # A defeat in a multi-enemy fight is not necessarily the end of combat.
    # Zero remaining turns includes resolutions during the enemy response.
    battle = labels[:, 9] != -1
    labels[battle, 7] = (labels[battle, 0] == 1) & (labels[battle, 9] == 0)


def _forecast(batch, wins):
    """One state baseline, averaged over all legal actions of the frozen policy."""
    owners = batch.legal[0]
    common = batch.hidden @ batch.critic[:-1, 8] + batch.critic[-1, 8]
    logits = common[owners] + batch.choices @ batch.turn[:, 0]
    expected = batch.reduce(batch.old[batch.legal] * np.exp(-np.logaddexp(0., -logits)))
    return np.where(wins == -1, 0., wins - expected)


def _gap_loss(logits, labels):
    """Half mean squared error of observed versus predicted differences across paired actions."""
    # Both branches must have fight, turn win, HP loss and duration evidence.
    # No direction is preferred. Equal outcomes teach equal predictions.
    cols = [0, 7, 8, 9]
    observed = labels[:, cols]
    _require(len(observed) > 0 and len(observed) % 2 == 0 and ((0 <= observed) & (observed <= 1)).all(),
             "Missing paired combat evidence")
    prob = np.exp(-np.logaddexp(0, -logits[:, cols]))
    residual = prob - observed
    gap = residual[::2] - residual[1::2]
    gradient = np.zeros_like(logits)
    signed = np.empty_like(prob)
    signed[::2], signed[1::2] = gap, -gap
    gradient[:, cols] = signed * prob * (1 - prob) / gap.size
    return .5 * np.mean(gap ** 2), gradient


def _predict_pairs(result, trajectories, cancelled, *, gaps=False):
    """Fit the two observed continuations at identical inputs, outside the PPO ratio."""
    _check_cancel(cancelled)
    samples, targets = [], []
    for path in trajectories:
        pair = path.contrast
        if pair is None or (gaps and pair.kind != "combat_action"):
            continue
        sample = path.samples[pair.index]
        samples.extend((sample, replace(sample, action=pair.other)))
        targets.extend((path.outcomes[pair.index], pair.other_outcomes))
    if not samples:
        return
    with timed("backward"):
        labels = np.asarray(targets, dtype=float)
        _turn_wins(labels)
        batch = attention.Batch(result, samples, v9=True)
        loss = _gap_loss if gaps else _outcome_loss
        _, gradient = loss(batch.outcomes, labels)
        # No policy loss, value target or extra Adam step for the replay branch.
        grads = batch.backward(np.zeros_like(batch.probs), np.zeros_like(batch.values), gradient)
        norm = sqrt(sum((g * g).sum() for g in grads))
        _require(np.isfinite(norm), "Nonfinite paired prediction gradient")
        step = PAIR_PREDICTION_STEP / max(1., norm)
        for param, grad in zip(result.parameters(), grads, strict=True):
            param -= step * grad
    _check_cancel(cancelled)
    result.validate()


def update(state, trajectories, seed, cancelled, *, extended=False, relic_bonus=False, backend="numpy",
           v9=False, slow=False, weighted=False, focused=False, tactical=False, coverage=False, forecast=False, experiment=None):
    """Learn from complete, independently terminated on-policy episodes on a private copy."""
    _check_cancel(cancelled)
    _require(type(extended) is bool and type(relic_bonus) is bool, "Invalid PPO credit settings")
    state.validate()
    _require(type(v9) is bool and (not v9 or (state.turn is not None and extended and not relic_bonus)),
             "V9 requires extended V8 trajectories and outcome-only rewards")
    # Experiments never enter the resumable dashboard learner. Vary a single
    # component against V8 without changing its menu credit, reward or schedule.
    _require(experiment is None or (experiment in ("rate", "outcomes", "branches", "prompts") and not v9
             and state.turn is not None and extended and not relic_bonus), "Invalid learning experiment")
    v10 = type(state.actor) is act.V10Policy
    _require(type(weighted) is bool and (not weighted or v10), "Weighted replay requires V10")
    _require(type(focused) is bool and (not focused or (v10 and not weighted)),
             "Focused replay requires its own V10 objective")
    _require(type(tactical) is bool and (not tactical or (v10 and not weighted and not focused)),
             "Tactical replay requires its own V10 objective")
    _require(type(coverage) is bool and (not coverage or (v10 and not weighted and not focused and not tactical)),
             "Coverage replay requires its own V10 objective")
    _require(type(forecast) is bool and (not forecast or (v10 and not any((weighted, focused, tactical, coverage)))),
             "Forecast requires its own V10 objective")
    coverage = coverage or forecast
    _require(not v10 or (extended and not relic_bonus and not v9 and experiment is None),
             "V10 requires its own expanded outcome-only objective")
    _require(type(slow) is bool and (not slow or (type(state.actor) is act.ActionPolicy
             and state.turn is not None and extended and not relic_bonus and not v9 and experiment is None)),
             "Lower-rate V8 requires its own expanded outcome-only objective")
    learning_rate = rate(v10=v10, v9=v9, slow=slow or experiment in ("rate", "prompts"))
    paired = v10 or experiment in ("branches", "prompts")
    paired_targets = tactical or coverage
    condition = v9 or paired_targets or experiment == "outcomes"
    _require(backend in ("numpy", "torch-cpu", "cuda"), "Unknown PPO backend")
    if backend != "numpy":
        _require(state.turn is not None, "Torch requires V8 turn predictions")
    seed_parts = seed if isinstance(seed, (tuple, list)) else (seed,)
    _require(seed_parts and all(type(n) is int and n >= 0 for n in seed_parts)
             and isinstance(trajectories, (tuple, list)) and trajectories,
             "Expected on-policy PPO trajectories")
    rng = np.random.default_rng(seed)
    samples, advantages = [], []
    larger = isinstance(state.actor, act.AttentionPolicy)
    labels = []
    fingerprint = None
    for path in trajectories:
        if larger:
            _require(isinstance(path, Prepared) and isinstance(path.outcomes, list)
                     and len(path.outcomes) == len(path), "Missing PPO outcomes")
            labels.extend(path.outcomes)
        if isinstance(path, Prepared):
            _check_cancel(cancelled)
            fingerprint = fingerprint or sha256(act.pack(state.actor)).hexdigest()
            _require(path.actor_hash == fingerprint and np.array_equal(path.critic, state.critic)
                     and len(path) == len(path.rewards) > 0, "Stale PPO replay")
            _require(path.contrast is None or paired and (path.contrast.details is not None) == (v10 or experiment == "prompts"),
                     "Unexpected intervention in PPO replay")
            _require(not (focused or paired_targets) or path.contrast is None or not path.failed_alternative,
                     "Unverified focused replay contrast")
            if path.contrast is not None:
                _require((path.contrast.other_outcomes is not None) == paired_targets,
                         "Missing or unexpected alternative outcomes")
            samples.extend(path.samples)
            advantages.extend(_advantages(path, [s.value for s in path.samples],
                                           extended=extended, relic_bonus=relic_bonus, v9=v9 or tactical))
            continue
        _require(isinstance(path, (tuple, list)) and path, "Empty PPO trajectory")
        values = []
        for row in path:
            _check_cancel(cancelled)
            _require(isinstance(row, (tuple, list)) and len(row) == 3 and type(row[2]) is int and row[2] >= 0,
                     "Invalid PPO transition")
            sample = ppo_net.encode(state, row[0], row[1])
            samples.append(sample)
            values.append(sample.value)
        advantages.extend(_advantages(path, values, extended=extended, relic_bonus=relic_bonus))

    if larger:
        _require(len(labels) == len(samples), "Missing PPO outcomes")
        if paired_targets:
            # Validate the alternative with the same checks as the control, then
            # keep it out of the on-policy sample list and minibatch statistics.
            labels.extend(path.contrast.other_outcomes for path in trajectories if path.contrast is not None)
        labels = np.asarray(labels)
        context = isinstance(state.actor, act.ContextPolicy)
        _require(labels.ndim == 2 and labels.shape[1] == (state.critic.shape[1] - 1 if context else 3)
                 and (labels.dtype.kind in "if" if context else labels.dtype.kind == "i")
                 and np.isin(labels[:, 0], [-1, 0, 1]).all() and np.isin(labels[:, 1:3], [0, 1]).all(),
                 "Invalid PPO outcomes")
        if context:
            hp, progress = labels[:, 3], labels[:, 6]
            _require(np.isin(labels[:, 4:6], [-1, 0, 1]).all()
                     and ((hp == -1) | ((hp >= 0) & (hp <= 1))).all()
                     and ((progress >= 0) & (progress <= 1)).all(), "Invalid long-term outcomes")
        if isinstance(state.actor, act.CombatPolicy):
            extra = labels[:, 7:10]
            _require(np.isin(extra[:, 0], [-1, 0, 1]).all()
                     and ((extra == -1) | ((extra >= 0) & (extra <= 1))).all()
                     and ((extra == -1) == (extra[:, :1] == -1)).all(), "Invalid combat outcomes")
        if isinstance(state.actor, act.ActionPolicy):
            immediate = labels[:, 10:]
            _require(np.isin(immediate[:, 2], [-1, 0, 1]).all()
                     and ((immediate == -1) | ((immediate >= 0) & (immediate <= 1))).all()
                     and ((immediate == -1) == (immediate[:, :1] == -1)).all()
                     and (immediate[:, 2] <= labels[:, 7]).all(), "Invalid action outcomes")
        if paired_targets:
            labels = labels[:len(samples)]
            _turn_wins(labels)
    adv = np.asarray(advantages)
    targets = adv + np.array([s.value for s in samples])
    std = adv.std()
    if std > 1e-8:
        adv = (adv - adv.mean()) / std
    contrasts = (counterfactual.coefficients(trajectories, REWARD_SCALE, balance=v10, weighted=weighted)
                 if paired else None)
    result = deepcopy(state)

    def refine(learned):
        if focused or paired_targets:
            _focus(learned, samples, contrasts, cancelled, separate_health=coverage)
        if paired_targets:
            _predict_pairs(learned, trajectories, cancelled, gaps=coverage)

    if backend != "numpy":
        from . import ppo_torch
        result, report = ppo_torch.learn(result, samples, adv, targets, labels, rng, cancelled,
                                         device="cpu" if backend == "torch-cpu" else "cuda", v9=v9,
                                         learning_rate=learning_rate, condition=condition,
                                         contrasts=contrasts, weighted=weighted, forecast=forecast)
        refine(result)
        return result, report
    totals = np.zeros(4)
    auxiliary = 0.0
    # Forward and backward finish before the next minibatch. Reuse the large
    # dense observation buffer across passes within this update only.
    workspace = np.empty((min(MINIBATCH, len(samples)), state.actor.inputs)) if larger else None
    if forecast:
        # Freeze before the first Adam step. Only policy advantages change,
        # never critic targets, recorded campaign rewards or legal masks.
        with timed("forward"):
            for start in range(0, len(samples), MINIBATCH):
                _check_cancel(cancelled)
                span = slice(start, start + MINIBATCH)
                frozen = attention.Batch(state, samples[span], workspace=workspace, v9=True)
                adv[span] += FORECAST_WEIGHT * _forecast(frozen, labels[span, 7])
    scratch = np.empty(max(p.size for p in result.parameters()))
    seen = 0
    for _ in range(EPOCHS):
        record("passes", 1)
        order = rng.permutation(len(samples))
        epoch_kl = 0.0
        for indices in np.array_split(order, (len(order) + MINIBATCH - 1) // MINIBATCH):
            _check_cancel(cancelled)
            record("minibatches", 1)
            with timed("forward"):
                selected = [samples[i] for i in indices]
                batch = (attention.Batch(result, selected, workspace=workspace, v9=condition) if larger
                         else ppo_net.Batch(result, selected))
            with timed("loss"):
                metrics, dlogits, dvalue = _loss(batch, adv[indices], targets[indices], v9=v9, weighted=weighted)
                if contrasts is not None:
                    dlogits -= contrasts[indices] / len(indices)
                if not seen:
                    _require(metrics[3] < 1e-8, "PPO rollout probability mismatch")
                totals += metrics * len(indices)
                epoch_kl += metrics[3] * len(indices)
                seen += len(indices)
                if larger:
                    loss, gradient = _outcome_loss(batch.outcomes, labels[indices])
                    auxiliary += loss * len(indices)
            with timed("backward"):
                grads = (batch.backward(dlogits, dvalue, gradient) if larger
                         else batch.backward(dlogits, dvalue))
            with timed("adam"):
                _adam(result, grads, scratch, learning_rate=learning_rate)
        # Measure drift over a complete pass. A single unusual minibatch must
        # never keep the remaining trajectories from contributing a gradient.
        if epoch_kl / len(samples) > MAX_KL:
            break
    _check_cancel(cancelled)
    result.validate()
    refine(result)
    report = dict(zip(("policy_loss", "value_loss", "entropy", "kl"), map(float, totals / seen), strict=True))
    if larger:
        report["outcome_loss"] = float(auxiliary / seen)
    return result, dict(report, decisions=len(samples))
