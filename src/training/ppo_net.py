"""Batched differentiation of the existing v4 campaign policy and a scalar value head."""

from dataclasses import dataclass
from functools import cached_property, lru_cache
from time import perf_counter

import numpy as np

from . import act_embeddings as emb, act_policy as act
from .act_one import _require
from .. import ppo_profile


_START = act.INPUTS - act.MAX_MENU * act._OPTION
_CANDIDATE = slice(_START, _START + act._OPTION)
_POOL = slice(_START + act._OPTION, _START + 2 * act._OPTION)
_WIDTH = np.arange(emb.WIDTH)
_COLUMN_DTYPE = np.min_scalar_type(act.CONTEXT_INPUTS)
_REPLAY_ROWS = 64


@lru_cache(maxsize=2048)
def _table_rows(kind, name):
    return kind * emb._SHAPE[1] + emb._indices(name)


@lru_cache(maxsize=64)
def _inventory_refs(cards, relics):
    # Share immutable references across successive hands in the encoder process.
    # Three adjacent vectors as normalized in act_embeddings._inventory.
    start = act.linked.INPUTS + 4 + emb.WIDTH
    refs = []
    for name, level in cards:
        refs.append((start, emb.CARD, name, 0.1))
        if level:
            refs.append((start + emb.WIDTH, emb.CARD, name, level / 10))
    for name in relics:
        refs.append((start + 2 * emb.WIDTH, emb.RELIC, name, 0.2))
    return tuple(refs)


class _Lookups:
    """Trace which table rows produced each visible feature. Never differentiate an ID."""

    def __init__(self, actor):
        self.actor = actor
        self.refs = []

    def at(self, column):
        self.column = column
        return self

    def embedding(self, kind, name):
        self.refs.append((self.column, kind, name, 1.0))
        return self.actor.embedding(kind, name)

    def inventory(self, cards, relics):
        self.refs.extend(_inventory_refs(cards, relics))
        return self.actor.inventory(cards, relics)


@dataclass
class Sample:
    # Keep only the nonzero fixed inputs and a recipe to re-embed on every new minibatch.
    cols: np.ndarray
    values: np.ndarray
    refs: list
    mask: np.ndarray
    action: int
    old: np.ndarray  # Probabilities at legal slots, including any rounded to zero.
    value: float

    @cached_property
    def lookups(self):
        # Only indices and coefficients survive a shuffle. Values change every step.
        groups = {}
        targets = [groups.setdefault(col, len(groups)) for col, _, _, _ in self.refs]
        indices = [_table_rows(kind, name) for _, kind, name, _ in self.refs]
        weights = [weight for _, _, _, weight in self.refs]
        return np.array(list(groups)), np.array(targets), np.array(indices), np.array(weights)


def _decision(state, frame, action):
    trace = _Lookups(state.actor)
    try:
        index = frame["observation"]["run"].get("act_index", 0)
    except (KeyError, AttributeError, TypeError) as exc:
        raise ValueError("Missing PPO observation") from exc
    profiling = ppo_profile.active()
    if profiling:
        start = perf_counter()
    decision = act._encode_decision(frame, None, index, campaign=True, model=state.actor, trace=trace)
    if profiling:
        ppo_profile.record("replay_encoding", perf_counter() - start)
    mask = decision.mask
    _require(mask.sum() >= 2 and type(action) is str and action in decision.slots,
             "Expected a nonforced legal PPO action")
    return decision, mask, decision.slots.index(action), trace.refs


def encode(state, frame, action):
    decision, mask, slot, refs = _decision(state, frame, action)
    # Evaluate with the exact inference path before any training. The critic sees
    # the current legal options and never the sampled action or future observations.
    x = decision.vector
    with ppo_profile.timed("replay_inference"):
        hidden, old = state.actor._readout(x, mask, prefix=decision.prefix(mask))
        if hidden.ndim == 2:
            hidden = hidden.mean(axis=0)
        critic = state.critic[:, 0] if isinstance(state.actor, act.AttentionPolicy) else state.critic
        value = float(hidden @ critic[:-1] + critic[-1])
    return _sample(x, mask, slot, refs, old, value)


def encode_v10(state, path):
    """Score independent replay rows with the frozen V10 actor, limiting temporary storage."""
    from .attention import Forward
    samples = []
    critic = state.critic[:, 0]
    for start in range(0, len(path), _REPLAY_ROWS):
        rows = [_decision(state, frame, action) for frame, action, _ in path[start:start + _REPLAY_ROWS]]
        with ppo_profile.timed("replay_inference"):
            inputs = np.stack([decision.vector for decision, _, _, _ in rows])
            masks = np.stack([mask for _, mask, _, _ in rows])
            _require(np.isfinite(inputs).all(), "Invalid attention input")
            outputs = Forward(state.actor, inputs, masks)
            values = outputs.hidden @ critic[:-1] + critic[-1]
        for i, (decision, mask, slot, refs) in enumerate(rows):
            samples.append(_sample(decision.vector, mask, slot, refs, outputs.probs[i], float(values[i])))
    return samples


def _sample(x, mask, slot, refs, old, value):
    _require(old[slot] > 0, "Impossible PPO sample")
    # An entire deck can contribute to one span. Clear it only once but
    # retain every contribution in order for the embedding gradient.
    for col in {r[0] for r in refs}:
        x[col:col + emb.WIDTH] = 0
    cols = np.flatnonzero(x != 0)
    return Sample(cols.astype(_COLUMN_DTYPE), x[cols], refs, mask, slot, old[mask], value)


class _Table:
    """Scatter repeated contributions into features and gather their adjoints."""

    def __init__(self, samples):
        starts, targets, indices, coefficients = zip(*(s.lookups for s in samples))
        counts = np.array(list(map(len, starts)))
        offsets = counts.cumsum() - counts
        owner = np.repeat(np.arange(len(samples)), counts)
        self.locations = owner[:, None], np.concatenate(starts)[:, None] + _WIDTH
        self.target = np.concatenate(targets) + np.repeat(offsets, list(map(len, targets)))
        self.indices = np.concatenate(indices).ravel()
        self.weights = np.concatenate(coefficients)[:, None]

    def insert(self, x, weights):
        table = weights.reshape(-1, weights.shape[-1])
        rows = np.take(table, self.indices, axis=0).reshape(-1, emb.WIDTH)
        rows *= self.weights
        # Accumulate repeated destinations in reference order, one bin per scalar.
        targets = self.target[:, None] * emb.WIDTH + _WIDTH
        features = np.bincount(targets.ravel(), rows.ravel()).reshape(-1, emb.WIDTH)
        # The production encoder rounds every feature to float32 before projection.
        x[self.locations] = features.astype(np.float32)

    def gradient(self, dx, weights):
        rows = dx[self.locations].take(self.target, axis=0)
        rows *= self.weights
        width = weights.shape[-1]
        channels = rows.reshape(-1, width).T
        grad = np.array([np.bincount(self.indices, channel, minlength=weights.size // width)
                         for channel in channels])
        return grad.T.reshape(weights.shape).copy()


class Batch:
    """Shared menu scoring uses the same candidate and offer projections as MenuPolicy."""

    def __init__(self, state, samples):
        self.state = state
        model = state.actor
        self.mask = np.stack([s.mask for s in samples])
        self.actions = np.arange(len(samples)), np.array([s.action for s in samples])
        self.old = np.zeros(self.mask.shape)
        self.old[self.mask] = np.concatenate([s.old for s in samples])
        # Reuse the same column-major scratch space for the input derivative.
        # Both passes gather or scatter complete columns for dense products.
        x = self.scratch = np.zeros((len(samples), act.MENU_INPUTS), order="F")
        used = np.zeros(act.MENU_INPUTS, dtype=bool)
        last = _START
        for i, s in enumerate(samples):
            # Compact in transit, native-width for repeated indexing.
            cols = s.cols.astype(np.intp, copy=False)
            x[i, cols] = s.values
            if x[i, act.INPUTS]:
                # Shared menus replace their raw option columns with the pool.
                # Each visible option has a nonzero kind flag, even if masked.
                last = max(last, cols[cols.searchsorted(act.INPUTS) - 1])
                cols = cols[(cols < _START) | (cols >= act.INPUTS)]
            used[cols] = True
        self.table = _Table(samples)
        self.table.insert(x, model._embeddings)
        self.shared = shared = np.flatnonzero(x[:, act.INPUTS])
        if shared.size:
            # Spatial rows, including Crystal Sphere, retain their original encoding.
            width = (last - _START) // act._OPTION + 1
            self.offer = slice(_START, _START + width * act._OPTION)
            options = x[shared, self.offer].reshape(len(shared), width, act._OPTION)
            active = options.any(axis=2)
            self.visible = active.sum(axis=1)
            owner, slot = np.nonzero(self.mask[shared, act.MENU:])
            self.legal = shared[owner], act.MENU + slot
            self.candidates = options[owner, slot]
            self.starts = np.flatnonzero(np.r_[True, np.diff(owner) != 0])
            self.counts = np.bincount(owner)
            x[shared, self.offer] = 0
            x[shared, _POOL] = options.sum(axis=1) / self.visible[:, None]
            used[_POOL] |= x[shared, _POOL].any(axis=0)
        # Omit zero padding from dense products. Keep trainable zero inputs in the
        # derivative even when every instance of that input is currently zero.
        used[self.table.locations[1].ravel()] = True
        self.columns = np.flatnonzero(used)
        self.features = x[:, self.columns]
        self.weights = model._w1[:, self.columns]
        base = self.features @ self.weights.T + model._b1
        self.hidden = np.tanh(base)
        if shared.size:
            self.choices = np.tanh(base[self.legal[0]] + self.candidates @ model._w1[:, _CANDIDATE].T)
            self.hidden[shared] = np.add.reduceat(self.choices, self.starts, axis=0) / self.counts[:, None]
        self.values = self.hidden @ state.critic[:-1] + state.critic[-1]
        logits = self.hidden @ model._w2.T + model._b2
        if shared.size:
            logits[self.legal] = self.choices @ model._w2[act.MENU]
        logits[~self.mask] = -np.inf
        weights = np.exp(logits - logits.max(axis=1, keepdims=True))
        self.probs = weights / weights.sum(axis=1, keepdims=True)

    def backward(self, dlogits, dvalue):
        """Map derivatives of the minimized loss to the State parameter order."""
        model = self.state.actor
        dc = np.r_[dvalue @ self.hidden, dvalue.sum()]
        standard = dlogits.copy()
        standard[self.shared] = 0
        dw2 = standard.T @ self.hidden
        db2 = standard.sum(axis=0)
        dh = standard @ model._w2 + dvalue[:, None] * self.state.critic[:-1]
        dz = dh * (1 - self.hidden ** 2)
        if self.shared.size:
            owners, _ = self.legal
            logits = dlogits[self.legal]
            dw2[act.MENU] += logits @ self.choices
            choice = logits[:, None] * model._w2[act.MENU]
            choice += np.repeat(dh[self.shared] / self.counts[:, None], self.counts, axis=0)
            choice *= 1 - self.choices ** 2
            dz[self.shared] = np.add.reduceat(choice, self.starts, axis=0)
        dw1 = np.zeros_like(model._w1)
        dw1[:, self.columns] = dz.T @ self.features
        dx = self.scratch
        dx[:, self.columns] = dz @ self.weights
        if self.shared.size:
            # Every visible option contributes to the mean, including masked picks.
            dw1[:, _CANDIDATE] += choice.T @ self.candidates
            pool = dz[self.shared] @ model._w1[:, _POOL] / self.visible[:, None]
            options = dx[:, self.offer].reshape(len(dz), -1, act._OPTION)
            options[self.shared] = pool[:, None, :]
            options[owners, self.legal[1] - act.MENU] += choice @ model._w1[:, _CANDIDATE]
        return dw1, dz.sum(axis=0), dw2, db2, self.table.gradient(dx, model._embeddings), dc
