"""Batched differentiation of the existing v4 campaign policy and a scalar value head."""

from dataclasses import dataclass

import numpy as np

from . import act_embeddings as emb, act_policy as act
from .act_one import _require


_START = act.INPUTS - act.MAX_MENU * act._OPTION
_CANDIDATE = slice(_START, _START + act._OPTION)
_POOL = slice(_START + act._OPTION, _START + 2 * act._OPTION)
_WIDTH = np.arange(emb.WIDTH)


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
        # Three adjacent vectors in act_policy._context, normalized as in act_embeddings._inventory.
        start = act.linked.INPUTS + 4 + emb.WIDTH
        for name, level in cards:
            self.refs.append((start, emb.CARD, name, 0.1))
            if level:
                self.refs.append((start + emb.WIDTH, emb.CARD, name, level / 10))
        for name in relics:
            self.refs.append((start + 2 * emb.WIDTH, emb.RELIC, name, 0.2))
        return self.actor.inventory(cards, relics)


@dataclass
class Sample:
    # Keep only the nonzero fixed inputs and a recipe to re-embed on every new minibatch.
    cols: np.ndarray
    values: np.ndarray
    refs: list
    mask: np.ndarray
    action: int
    old: np.ndarray
    value: float


def encode(state, frame, action):
    trace = _Lookups(state.actor)
    try:
        index = frame["observation"]["run"].get("act_index", 0)
    except (KeyError, AttributeError, TypeError) as exc:
        raise ValueError("Missing PPO observation") from exc
    decision = act._encode_decision(frame, None, index, campaign=True, model=state.actor, trace=trace)
    mask = decision.mask
    _require(mask.sum() >= 2 and type(action) is str and action in decision.slots,
             "Expected a nonforced legal PPO action")
    slot = decision.slots.index(action)
    # Evaluate with the exact inference path before any training. The critic sees all
    # legal options equally and never the sampled action or any future observations.
    x = decision.vector
    hidden, old = state.actor._readout(x, mask, prefix=decision.prefix(mask))
    _require(old[slot] > 0, "Impossible PPO sample")
    if hidden.ndim == 2:
        hidden = hidden.mean(axis=0)
    value = float(hidden @ state.critic[:-1] + state.critic[-1])
    for col, _, _, _ in trace.refs:
        x[col:col + emb.WIDTH] = 0
    cols = np.flatnonzero(x)
    return Sample(cols, x[cols], trace.refs, mask, slot, old, value)


class _Table:
    """Scatter repeated contributions into features and gather their adjoints."""

    def __init__(self, samples):
        groups = {}
        indices, coefficients, targets, kinds = [], [], [], []
        for i, sample in enumerate(samples):
            for col, kind, name, weight in sample.refs:
                targets.append(groups.setdefault((i, col), len(groups)))
                indices.append(emb._indices(name))
                kinds.append(kind)
                coefficients.append(weight)
        self.target = np.array(targets)
        self.indices = np.array(kinds)[:, None], np.array(indices)
        self.weights = np.array(coefficients)[:, None]
        owner, start = np.array(list(groups)).T
        self.locations = owner[:, None], start[:, None] + _WIDTH
        self.count = len(groups)

    def insert(self, x, weights):
        rows = weights[self.indices].reshape(-1, emb.WIDTH)
        features = np.zeros((self.count, emb.WIDTH))
        np.add.at(features, self.target, rows * self.weights)
        # The production encoder rounds every feature to float32 before projection.
        x[self.locations] = features.astype(np.float32)

    def gradient(self, dx, weights):
        rows = dx[self.locations][self.target] * self.weights
        grad = np.zeros_like(weights)
        np.add.at(grad, self.indices, rows.reshape(-1, emb._BLOCKS, weights.shape[-1]))
        return grad


class Batch:
    """Shared menu scoring uses the same candidate and offer projections as MenuPolicy."""

    def __init__(self, state, samples):
        self.state = state
        model = state.actor
        self.mask = np.stack([s.mask for s in samples])
        self.actions = np.arange(len(samples)), np.array([s.action for s in samples])
        self.old = np.stack([s.old for s in samples])
        # Reuse the same column-major scratch space for the input derivative.
        # Both passes gather or scatter complete columns for dense products.
        x = self.scratch = np.zeros((len(samples), act.MENU_INPUTS), order="F")
        used = np.zeros(act.MENU_INPUTS, dtype=bool)
        for i, s in enumerate(samples):
            x[i, s.cols] = s.values
            cols = s.cols
            if x[i, act.INPUTS]:
                # Shared menus replace their raw option columns with the pool.
                cols = cols[(cols < _START) | (cols >= act.INPUTS)]
            used[cols] = True
        self.table = _Table(samples)
        self.table.insert(x, model._embeddings)
        self.shared = shared = np.flatnonzero(x[:, act.INPUTS])
        if shared.size:
            # Spatial rows, including Crystal Sphere, retain their original encoding.
            options = x[shared, _START:act.INPUTS].reshape(len(shared), act.MAX_MENU, act._OPTION)
            active = options.any(axis=2)
            self.visible = active.sum(axis=1)
            owner, slot = np.nonzero(self.mask[shared, act.MENU:])
            self.legal = shared[owner], act.MENU + slot
            self.candidates = options[owner, slot]
            self.starts = np.flatnonzero(np.r_[True, np.diff(owner) != 0])
            self.counts = np.bincount(owner)
            x[shared, _START:act.INPUTS] = 0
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
            options = dx[:, _START:act.INPUTS].reshape(len(dz), act.MAX_MENU, act._OPTION)
            options[self.shared] = pool[:, None, :]
            options[owners, self.legal[1] - act.MENU] += choice @ model._w1[:, _CANDIDATE]
        return dw1, dz.sum(axis=0), dw2, db2, self.table.gradient(dx, model._embeddings), dc
