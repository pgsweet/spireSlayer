"""Optional PPO backend. Only the private learner runs on the accelerator."""

from math import sqrt
from types import SimpleNamespace

import numpy as np
import torch

from . import act_policy as act, attention as a, ppo, ppo_net
from .act_one import _require
from ..ppo_profile import active, record


class _ObservationRound(torch.autograd.Function):
    """Match NumPy's float32 observation values and float64 embedding gradients."""

    @staticmethod
    def forward(ctx, inputs):
        return inputs.float().double()

    @staticmethod
    def backward(ctx, gradient):
        return gradient


class _ReadObservation(torch.autograd.Function):
    """Gather the four learnable views with a single observation-sized gradient."""

    @staticmethod
    def forward(ctx, x, hand, owner, cols, menus, menu_end):
        ctx.save_for_backward(hand, owner, cols, menus)
        ctx.shape, ctx.menu_end = x.shape, menu_end
        return (x[:, hand], x[owner[:, None], cols],
                x[:, a._SEGMENTS[1]], x[menus, a._MENU:menu_end])

    @staticmethod
    def backward(ctx, dhand, dtokens, dinventory, dmenu):
        hand, owner, cols, menus = ctx.saved_tensors
        dx = dhand.new_zeros(ctx.shape)
        # Hand, inventory and menu occupy disjoint columns. A token can refer
        # to any of them, and several legal targets may share the same card.
        dx[:, hand] = dhand
        dx[:, a._SEGMENTS[1]] = dinventory
        if len(menus):
            dx[menus, a._MENU:ctx.menu_end] = dmenu
        dx.index_put_((owner[:, None], cols), dtokens, accumulate=True)
        return dx, None, None, None, None, None


def _ranges(offsets, ids):
    """Rows in a packed ragged array, in minibatch order, and their new owners."""
    lengths = offsets[ids + 1] - offsets[ids]
    starts = np.cumsum(lengths) - lengths
    owner = np.repeat(np.arange(len(ids)), lengths)
    return np.arange(len(owner)) + (offsets[ids] - starts)[owner], owner


class Replay:
    """Transfer fixed observations and embedding recipes once for all PPO passes."""

    def __init__(self, samples, adv, targets, labels, device, contrasts=None, *, weighted=False):
        def put(data):
            return torch.from_numpy(data).to(device, non_blocking=True)

        self.put = put
        n = len(samples)
        self.fixed = torch.zeros((n, act.CONTEXT_INPUTS), dtype=torch.float32, device=device)
        rows = np.repeat(np.arange(n), [len(s.cols) for s in samples])
        cols = np.concatenate([s.cols for s in samples]).astype(np.int64)
        values = np.concatenate([s.values for s in samples])
        self.fixed[put(rows), put(cols)] = put(values.astype(np.float32, copy=False))
        mask = np.stack([s.mask for s in samples])
        owner, slots = np.nonzero(mask)
        self.counts = mask.sum(axis=1)
        self.offsets = np.r_[0, self.counts.cumsum()]
        actions = np.array([s.action for s in samples])
        _require(self.counts.min() > 0 and ((actions >= 0) & (actions < act.ACTIONS)).all()
                 and mask[np.arange(n), actions].all(), "Missing chosen legal action")
        self.chosen = (mask & (np.arange(act.ACTIONS) < actions[:, None])).sum(axis=1)
        old = np.concatenate([s.old for s in samples])
        self.old = put(old)
        self.weighted = weighted
        self.contrasts = None if contrasts is None else put(contrasts[mask])
        self.targets = put(np.column_stack((adv, targets, labels)).astype(float, copy=False))
        # Derive modes from the same fixed columns as the CPU forward pass.
        flags = np.zeros((n, 3))
        for i, column in enumerate((0, 1, act.INPUTS)):
            found = cols == column
            flags[rows[found], i] = values[found]
        self.modes = np.where(flags[:, 0], a._COMBAT_MODE,
                              np.where(flags[:, 2], a._MENU_MODE,
                                       np.where(mask[:, act.MAP:act.MENU].any(1), a._MAP_MODE, a._SPHERE_MODE)))
        self.kinds = a._KINDS[self.modes[owner], slots]
        _require((self.kinds >= 0).all() and not flags[:, 1].any(), "Unexpected attention action")
        # Keep one shared layout rather than expanding every token into a
        # full row of column indices on the host and transferring that copy.
        self.columns = put(a._COLUMNS)
        self.routes = put(self.modes[owner])
        self.slots = put(slots)
        # Visible options carry fixed kind bits, including masked choices.
        # Use the last occupied row, not the number of legal actions.
        visible = (cols >= a._MENU) & (cols < act.INPUTS)
        self.menu_ends = np.full(n, a._MENU, dtype=np.intp)
        widths = (cols[visible] - a._MENU) // act._OPTION + 1
        np.maximum.at(self.menu_ends, rows[visible], a._MENU + widths * act._OPTION)
        self.hand, self.foes = put(a._HAND_COLS), put(a._ENEMY_COLS)
        self.bins = put(a._BINS)
        self.numbers = [(put(indices), put(scale)) for indices, scale in (
            (a._PLAYER_NUMBERS, a._PLAYER_SCALES), (a._FOE_NUMBERS, a._FOE_SCALES),
            (a._MOVE_NUMBERS, a._MOVE_SCALES))]
        # A hand or inventory repeats across decisions. Store its lookup
        # recipes once, keeping an ordered index for every contribution.
        recipes = {}
        self.refs = np.r_[0, np.cumsum([len(s.refs) for s in samples])]
        rows = (recipes.setdefault(ref, len(recipes)) for sample in samples for ref in sample.refs)
        self.ref_rows = put(np.fromiter(rows, dtype=np.intp, count=self.refs[-1]))
        self.indices = put(np.asarray([ppo_net._table_rows(kind, name) for _, kind, name, _ in recipes],
                                      dtype=np.intp))
        self.weights = put(np.array([weight for _, _, _, weight in recipes], dtype=float)[:, None])
        self.dest = put(np.array([column for column, _, _, _ in recipes], dtype=np.intp))
        self.channels = put(np.arange(a.BITS))

    def batch(self, ids, embeddings):
        legal, owner = _ranges(self.offsets, ids)
        refs, holder = _ranges(self.refs, ids)
        chosen = self.counts[ids].cumsum() - self.counts[ids] + self.chosen[ids]
        modes = self.modes[ids]
        menu_end = int(self.menu_ends[ids[modes == a._MENU_MODE]].max(initial=a._MENU))
        parts = [ids, legal, owner, self.kinds[legal], chosen, refs, holder,
                 *(np.flatnonzero(modes == mode) for mode in (a._MAP_MODE, a._MENU_MODE, a._SPHERE_MODE))]
        # One upload for all variable-length index lists, with no device-to-host size queries.
        ids, legal, owner, kinds, chosen, refs, holder, maps, menus, spheres = (
            self.put(np.concatenate(parts)).split(list(map(len, parts))))
        x = self.fixed.index_select(0, ids).double()
        # Only recipes are fixed. Read the current embedding table after every Adam step.
        refs = self.ref_rows[refs]
        features = embeddings.flatten(0, 1).index_select(0, self.indices[refs].flatten()).reshape(-1, a.BITS)
        features = features * self.weights[refs]
        # Repeated deck and offer references accumulate before float32 observation rounding.
        x.index_put_((holder[:, None], self.dest[refs, None] + self.channels), features, accumulate=True)
        # Older CUDA checkpoints retain their original backward rounding.
        x = _ObservationRound.apply(x) if self.weighted else x.float().double()
        slots = self.slots[legal]
        return SimpleNamespace(x=x, owner=owner, kinds=kinds, chosen=chosen,
                               weighted=self.weighted,
                               contrasts=None if self.contrasts is None else self.contrasts[legal],
                               maps=maps, menus=menus, menu_end=menu_end, spheres=spheres,
                               cols=self.columns[self.routes[legal], slots], slots=slots,
                               old=self.old[legal], targets=self.targets[ids])

    def encode_numbers(self, data, group):
        cols, scale = self.numbers[group]
        units = (data.detach().index_select(-1, cols) * scale).round().long()
        return self.bins[units.clamp_(0, len(self.bins) - 1)].flatten(-2)

    def gauges(self, inputs):
        if not hasattr(self, "gauge_bins"):
            self.gauge_bins = self.put(a._GAUGE_BINS)
            self.gauge_cols = self.put(a._GAUGE_NUMBERS)
            self.gauge_scales = self.put(a._GAUGE_SCALES)
            self.hp_edges = self.put(a._HP_EDGES[:-1])
            self.hp_steps = self.put(np.diff(a._HP_EDGES))
        units = (inputs.detach().index_select(1, self.gauge_cols) * self.gauge_scales).round()
        counts = self.gauge_bins[units.long().clamp_(0, len(self.gauge_bins) - 1)]
        fraction = units[:, :1] / units[:, 1:2].clamp_min(1)
        ramps = ((fraction - self.hp_edges) / self.hp_steps).clamp_(0, 1)
        return torch.cat((counts.flatten(1), ramps[:, :-1] - ramps[:, 1:], ramps[:, -1:]), 1)


def _pool(data, owner, n):
    return data.new_zeros((n, *data.shape[1:])).index_add_(0, owner, data)


def _softmax(data, owner, n, *, log=False):
    maximum = data.new_full((n, *data.shape[1:]), -torch.inf)
    indices = owner if data.ndim == 1 else owner[:, None].expand_as(data)
    maximum.scatter_reduce_(0, indices, data.detach(), "amax")
    shifted = data - maximum[owner]
    weights = shifted.exp()
    sums = _pool(weights, owner, n)
    return shifted - sums.log()[owner] if log else weights / sums[owner]


def _forward(w, data, batch, *, v9=False, condition=False, forecast=False):
    x, owner, kinds = batch.x, batch.owner, batch.kinds
    n = len(x)
    fixed = x.detach()
    combat = (fixed[:, 0] != 0).double()[:, None]
    hand, tokens, context, options = _ReadObservation.apply(
        x, data.hand, owner, batch.cols, batch.menus, batch.menu_end)
    hand = hand * combat[:, None]
    foes = fixed[:, data.foes] * combat[:, None]
    bottles = (fixed[:, a._POTIONS:a._COMBAT].reshape(n, -1, a.BITS).sum(1)
               + fixed[:, act.MENU_INPUTS:act.ATTENTION_INPUTS].reshape(n, -1, a.BITS).sum(1))
    menu = x.new_zeros((n, 2 * act._OPTION))
    m = batch.menus
    if len(m):
        options = options.reshape(len(m), -1, act._OPTION)
        counts = options.detach().ne(0).any(2).sum(1, keepdim=True)
        selected = options[:, :, -1] * options[:, :, act.KINDS.index("choose_cards")]
        menu[m] = torch.cat((options.sum(1) / counts, (selected[:, :, None] * options).sum(1)), 1)
    parts = [context if i == 1 else fixed[:, region] for i, region in enumerate(a._SEGMENTS)]
    inputs = torch.cat((*parts, bottles, hand.sum(1) / a._HAND_DIVISOR,
                        foes.sum(1) / a._FOE_DIVISOR, menu), 1)
    base = inputs @ w.context + w.bias
    if len(batch.maps):
        base[batch.maps] += fixed[batch.maps, a._MAP:a._MENU] @ w.spatial[:a.act_map.INPUTS]
    if len(batch.spheres):
        board = fixed[batch.spheres, a._MENU:act.INPUTS].reshape(len(batch.spheres), -1, act._OPTION)
        base[batch.spheres] += torch.cat((board[:, :, -1], board[:, 0, -3:-1]), 1) @ w.spatial[a.act_map.INPUTS:]
    deck = inputs[:, a._DECK:a._DECK + a.BITS]
    relics = inputs[:, a._RELICS:a._RELICS + a.BITS]
    inventory = torch.cat((fixed[:, act.ATTENTION_INPUTS:a._OFFER_DATA], deck * relics), 1)
    meta = fixed[:, a._OFFER_DATA:].reshape(n, -1, act.context.DETAIL)
    meta = meta[owner, (batch.slots - act.MENU).clamp(0, act.MAX_MENU - 1)] * (kinds == a._OFFER)[:, None]
    meta[:, 2] += (kinds == a._PLAY) * tokens.detach()[:, a._CARD - 2]
    meta[:, 3] += kinds == a._PLAY
    identity = tokens[:, :a.BITS]
    interaction = torch.cat((meta, identity * meta[:, 2:3], identity * relics[owner]), 1)
    keys = tokens @ w.token + w.kind[kinds] + interaction @ w.interaction
    resources = fixed[:, a._RESOURCES] * combat
    resources = resources @ w.resource_encoder + data.encode_numbers(resources, 0) @ w.player_numbers
    cards = (hand @ w.hand_encoder).tanh().sum(1) / a._HAND_DIVISOR
    enemies = (foes @ w.foe_encoder + data.encode_numbers(foes, 1) @ w.enemy_numbers).tanh().sum(1) / a._FOE_DIVISOR
    battle = torch.cat((cards, enemies, resources), 1)
    h = (base + inventory @ w.composition + battle @ w.combat_state).tanh()
    pair = (tokens[:, :a._CARD] @ w.hand_encoder + tokens[:, a._ITEM:] @ w.foe_encoder
            + data.encode_numbers(tokens, 2) @ w.move_numbers)
    cross = (pair + (cards + enemies + resources)[owner]).tanh() * combat[owner]
    keys = (keys + cross @ w.combat_key).tanh()
    queries = (h @ w.query) / sqrt(a.WIDTH)
    if hasattr(w, "gauge_query"):
        queries = queries + data.gauges(inputs) @ w.gauge_query
    dots = (keys * queries[owner]).reshape(-1, a.HEADS, a.WIDTH).sum(2)
    alpha = _softmax(dots, owner, n)
    pool = _pool((keys.view(-1, a.HEADS, a.WIDTH) * alpha.unsqueeze(-1)).flatten(1), owner, n)
    choices = (keys + (h @ w.state + pool @ w.mix)[owner]).tanh()
    if forecast:
        # Same legal-action expectation as ppo._forecast, detached before PPO.
        common = torch.cat((h, pool), 1) @ w.critic[:-1, 8] + w.critic[-1, 8]
        chance = (common[owner] + choices @ w.turn[:, 0]).sigmoid()
        expected = _pool(chance * batch.old, owner, n)
        wins = batch.targets[:, 2 + 7]
        return torch.where(wins == -1, 0., wins - expected)
    logits = choices @ w.score + a.HEAD_SCALE * dots.sum(1)
    if batch.contrasts is not None:
        batch.logits = logits
    if v9 or batch.weighted:
        batch.logp = _softmax(logits, owner, n, log=True)
        probs = batch.logp.exp()
    else:
        probs = _softmax(logits, owner, n)
    action = choices[batch.chosen]
    common = torch.cat((h, pool), 1) @ w.critic[:-1, :-3]
    selected = torch.cat((h, action), 1)
    if v9 or condition:
        common[:, 1:8] = selected @ w.critic[:-1, 1:8]
    immediate = selected @ w.critic[:-1, -3:]
    predictions = torch.cat((common, immediate), 1) + w.critic[-1]
    predictions[:, 8:11] += action @ w.turn
    return probs, predictions


def _loss(batch, probs, predictions, *, v9=False):
    adv, returns, labels = batch.targets[:, 0], batch.targets[:, 1], batch.targets[:, 2:]
    ratio = probs[batch.chosen] / batch.old[batch.chosen]
    raw = adv * ratio
    clipped = adv * ratio.clamp(1 - ppo.CLIP, 1 + ppo.CLIP)
    policy = -torch.where(raw <= clipped, raw, clipped).mean()
    tiny = torch.finfo(probs.dtype).tiny
    logp = batch.logp if v9 or batch.weighted else probs.clamp_min(tiny).log()
    entropy = -(probs * logp).sum() / len(adv)
    kl = (batch.old * (batch.old.clamp_min(tiny).log() - logp.detach())).sum().clamp_min(0) / len(adv)
    value = 0.5 * (predictions[:, 0] - returns).square().mean()
    mask = labels != -1
    errors = torch.nn.functional.binary_cross_entropy_with_logits(predictions[:, 1:], labels, reduction="none")
    auxiliary = (errors * mask).sum() / mask.sum()
    loss = policy + ppo.VALUE_WEIGHT * value - ppo.ENTROPY_BONUS * entropy + ppo.OUTCOME_WEIGHT * auxiliary
    if batch.contrasts is not None:
        loss = loss - (batch.logits * batch.contrasts).sum() / len(adv)
    if batch.weighted:
        # The omitted target entropy is constant with respect to the policy.
        loss = loss - ppo.DRIFT * (batch.old * logp).sum() / len(adv)
    if v9:
        # Each ragged row contains all and only legal choices. Use stable
        # log probabilities here, even for a choice rounded to probability zero.
        count = _pool(torch.ones_like(probs), batch.owner, len(adv))
        uniform = -(_pool(logp, batch.owner, len(adv)) / count + count.log()).mean()
        drift = (batch.old * (batch.old.clamp_min(tiny).log() - logp)).sum() / len(adv)
        loss = loss + ppo.EXPLORATION * uniform + ppo.DRIFT * drift
    return loss, torch.stack((policy, value, entropy, kl, auxiliary)).detach()


@torch.no_grad()
def _adam(weights, first, second, step, *, learning_rate):
    gradient = weights.grad
    gradient.mul_(ppo.MAX_NORM / gradient.norm().clamp_min(ppo.MAX_NORM))
    first.mul_(0.9).add_(gradient, alpha=0.1)
    second.mul_(0.999).addcmul_(gradient, gradient, value=0.001)
    correction = sqrt(1 - 0.999**step)
    rate = learning_rate * correction / (1 - 0.9**step)
    weights.addcdiv_(first, second.sqrt().add_(1e-5 * correction), value=-rate)
    weights.grad = None


def learn(result, samples, advantages, targets, labels, rng, cancelled, *, device, v9, condition, learning_rate,
          contrasts, weighted=False, forecast=False):
    """Keep one flat parameter vector and both Adam moments resident throughout an update."""
    if device == "cuda":
        _require(torch.cuda.is_available(), "CUDA is unavailable")
    data = Replay(samples, advantages, targets, labels, device, contrasts, weighted=weighted)
    groups = result.parameters(), result.first, result.second
    weights, first, second = vectors = tuple(data.put(np.concatenate([p.ravel() for p in g])) for g in groups)
    weights.requires_grad_()
    names = [*result.actor.shapes(), "critic", "turn"]
    shapes = [p.shape for p in groups[0]]
    sizes = [p.size for p in groups[0]]
    profile = active() and device == "cuda"
    if forecast:
        if profile:
            begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            begin.record()
        with torch.no_grad():
            w = SimpleNamespace(**{k: t.view(shape) for k, t, shape in
                                   zip(names, weights.split(sizes), shapes, strict=True)})
            # Frozen predictions are independent and retain no gradients.
            # Group them on CUDA without changing any optimizer minibatch.
            span = 1024 if device == "cuda" else ppo.MINIBATCH
            for start in range(0, len(samples), span):
                ppo._check_cancel(cancelled)
                stop = min(len(samples), start + span)
                batch = data.batch(np.arange(start, stop), w._embeddings)
                delta = _forward(w, data, batch, forecast=True)
                data.targets[start:stop, 0].add_(delta, alpha=ppo.FORECAST_WEIGHT)
        if profile:
            end.record()
    totals = np.zeros(5)
    seen = 0
    # CUDA kernels are asynchronous. Measure on their stream without forcing a
    # device synchronization for every operation or including cold import time.
    for epoch_index in range(ppo.EPOCHS):
        record("passes", 1)
        order = rng.permutation(len(samples))
        epoch = weights.new_zeros(5)
        events = []
        for ids in np.array_split(order, (len(order) + ppo.MINIBATCH - 1) // ppo.MINIBATCH):
            ppo._check_cancel(cancelled)
            record("minibatches", 1)
            if profile:
                times = [torch.cuda.Event(enable_timing=True) for _ in range(5)]
                events.append(times)
                times[0].record()
            w = SimpleNamespace(**{k: t.view(shape) for k, t, shape in
                                   zip(names, weights.split(sizes), shapes, strict=True)})
            batch = data.batch(ids, w._embeddings)
            predictions = _forward(w, data, batch, v9=v9, condition=condition)
            if profile:
                times[1].record()
            loss, metrics = _loss(batch, *predictions, v9=v9)
            if not seen:
                _require(metrics[3].item() < 1e-8, "PPO rollout probability mismatch")
            epoch.add_(metrics, alpha=len(ids))
            seen += len(ids)
            if profile:
                times[2].record()
            loss.backward()
            if profile:
                times[3].record()
            result.step += 1
            _adam(weights, first, second, result.step, learning_rate=learning_rate)
            if profile:
                times[4].record()
        # Only synchronize on the initial policy check and at epoch boundaries.
        values = epoch.cpu().numpy()
        if profile:
            if forecast and epoch_index == 0:
                record("forward", begin.elapsed_time(end) / 1000)
            for i, key in enumerate(("forward", "loss", "backward", "adam")):
                record(key, sum(t[i].elapsed_time(t[i + 1]) for t in events) / 1000)
        _require(np.isfinite(values).all(), "Invalid PPO loss")
        totals += values
        if values[3] / len(samples) > ppo.MAX_KL:
            break
    for group, vector in zip(groups, vectors, strict=True):
        for dest, src in zip(group, vector.detach().cpu().split(sizes), strict=True):
            dest[:] = src.view(dest.shape).numpy()
    ppo._check_cancel(cancelled)
    result.validate()
    metrics = ("policy_loss", "value_loss", "entropy", "kl", "outcome_loss")
    return result, dict(zip(metrics, map(float, totals / seen), strict=True), decisions=len(samples))
