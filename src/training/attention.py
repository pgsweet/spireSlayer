"""Shared legal-action attention. The collector and PPO use the same forward pass."""

from functools import lru_cache
from math import prod

import numpy as np

from . import act_policy as act, act_embeddings as emb, act_map, linked_policy as linked
from .act_one import _require

HIDDEN = 192
HEADS, WIDTH = 4, 16
KEY = HEADS * WIDTH
HEAD_SCALE = HEADS ** -0.5
_QUERY_DIVISOR = np.sqrt(WIDTH)
VALUE = HIDDEN + KEY
BITS = emb.WIDTH
_COMBAT = linked.INPUTS + act._CONTEXT
_HAND = _COMBAT + (act.MAX_ENEMIES + 1) * 3 * BITS
_CARDS = linked.HEADER + act.MAX_ENEMIES * linked.ENEMY_WIDTH
_MAP = _COMBAT + act._COMBAT
_MENU = _MAP + act_map.INPUTS
_POTIONS = linked.INPUTS + 4 + 4 * BITS
_CARD = BITS + 1 + linked.CARD_WIDTH
_FOE = linked.ENEMY_WIDTH + 3 * BITS
_HAND_DIVISOR, _FOE_DIVISOR = 5, 3
# Option identity first in all token types, then properties, then the actual target.
_ITEM = max(_CARD, act._OPTION)
_TOKEN = _ITEM + _FOE
_SEGMENTS = (slice(0, linked.HEADER), slice(linked.INPUTS, _POTIONS), slice(_COMBAT, _COMBAT + 3 * BITS),
             slice(act.INPUTS, act.MENU_INPUTS))
_BASE_COLS = np.concatenate([np.arange(region.start, region.stop) for region in _SEGMENTS])
_BASE = len(_BASE_COLS)
_GLOBAL = _BASE + BITS + _CARD + _FOE + 2 * act._OPTION
_SPATIAL = act_map.INPUTS + act.MAX_MENU + 2
_COMBAT_MODE, _MAP_MODE, _MENU_MODE, _SPHERE_MODE = range(4)
_PLAY, _END, _DISCARD, _DRINK, _SELF, _TARGET, _OFFER, _COLUMN = range(8)
_CELL = _COLUMN + act_map.ACTIONS

# Ordered weight layout is part of the binary actor and optimizer format.
SHAPES = dict(context=(_GLOBAL, HIDDEN), spatial=(_SPATIAL, HIDDEN), bias=(HIDDEN,),
              token=(_TOKEN, KEY), kind=(_CELL + act.MAX_MENU, KEY), query=(HIDDEN, KEY),
              state=(HIDDEN, KEY), mix=(KEY, KEY), score=(KEY,), _embeddings=emb._SHAPE)
POLICY_BYTES = len(act._ATTENTION_HEADER) + 8 * sum(map(prod, SHAPES.values()))
CONTEXT_SHAPES = dict(SHAPES, composition=(act.context.SHARED + BITS, HIDDEN),
                      interaction=(act.context.DETAIL + 2 * BITS, KEY))
CONTEXT_BYTES = len(act._CONTEXT_HEADER) + 8 * sum(map(prod, CONTEXT_SHAPES.values()))
# V7 reuses V6 observations. Project each entity before pooling so its
# attributes stay associated, even when none of the legal moves target it.
_UNIT = 16
_RESOURCES = slice(2, 6 + linked.STATS)
COMBAT_SHAPES = dict(CONTEXT_SHAPES, hand_encoder=(_CARD, _UNIT), foe_encoder=(_FOE, _UNIT),
                     resource_encoder=(_RESOURCES.stop - _RESOURCES.start, _UNIT),
                     combat_state=(3 * _UNIT, HIDDEN), combat_key=(_UNIT, KEY))
COMBAT_OUTPUTS = ("combat_state", "combat_key")
COMBAT_BYTES = len(act._COMBAT_HEADER) + 8 * sum(map(prod, COMBAT_SHAPES.values()))
# V8 retains the continuous features. Each extra channel is a cumulative
# piecewise-linear encoding of one observed count. Use unit steps at the
# low end, then progressively wider steps. A missing item stays all zero.
_EDGES = np.r_[0:17, 20, 24, 32, 40, 48, 64, 96, 128]
_BINS = np.clip((np.arange(_EDGES[-1] + 1)[:, None] - _EDGES[:-1]) / np.diff(_EDGES), 0, 1)
_FOE_HP = 3 * BITS + len(linked.ENEMIES)
_FOE_NUMBERS = np.array([_FOE_HP, _FOE_HP + 2, _FOE - 2, _FOE - 1])
_FOE_SCALES = np.array([100, 20, 20, 5])  # HP, block, damage and repeats
_MOVE_NUMBERS = np.r_[_CARD - 2, _CARD - 1, _ITEM + _FOE_NUMBERS]
_MOVE_SCALES = np.r_[1, 5, _FOE_SCALES]  # upgrade, energy cost and target
_PLAYER_NUMBERS = np.array([6, 8, 3]) - _RESOURCES.start
_PLAYER_SCALES = np.array([100, 20, 10])  # HP, block and energy
ACTION_SHAPES = dict(COMBAT_SHAPES, player_numbers=(len(_PLAYER_NUMBERS) * _BINS.shape[1], _UNIT),
                     enemy_numbers=(len(_FOE_NUMBERS) * _BINS.shape[1], _UNIT),
                     move_numbers=(len(_MOVE_NUMBERS) * _BINS.shape[1], _UNIT))
ACTION_OUTPUTS = ("player_numbers", "enemy_numbers", "move_numbers")
ACTION_BYTES = len(act._ACTION_HEADER) + 8 * sum(map(prod, ACTION_SHAPES.values()))
# V10 interpolates observations between numeric knots. The raw, continuous
# inputs remain available beyond the final knot. Use player HP and maximum
# on every decision, then player block, energy, max energy and pooled foes.
_GAUGE_EDGES = np.array([0, 1, 2, 3, 4, 6, 8, 12, 16, 20, 24, 32, 48, 64,
                         80, 96, 112, 120, 124, 126, 127, 128, 160, 192, 256, 384, 512])
_PLAYER_GAUGES = np.array([linked.HEADER, linked.HEADER + 1, 8, 3, 4])
_GAUGE_NUMBERS = np.r_[_PLAYER_GAUGES, _BASE + BITS + _CARD + _FOE_NUMBERS]
# The first two foe channels encode observed HP and block. Keep their
# training-only slice tied to the existing V10 weight layout.
FOE_HEALTH_GAUGES = slice(len(_PLAYER_GAUGES) * (len(_GAUGE_EDGES) - 1),
                          (len(_PLAYER_GAUGES) + 2) * (len(_GAUGE_EDGES) - 1))
_GAUGE_SCALES = np.r_[100, 100, 20, 10, 10, _FOE_DIVISOR * _FOE_SCALES]
_HP_EDGES = _GAUGE_EDGES[_GAUGE_EDGES <= 128] / 128
_GAUGE_WIDTH = len(_GAUGE_NUMBERS) * (len(_GAUGE_EDGES) - 1) + len(_HP_EDGES) - 1
V10_SHAPES = dict(ACTION_SHAPES, gauge_query=(_GAUGE_WIDTH, KEY))
V10_OUTPUTS = ("gauge_query",)
V10_BYTES = len(act._V10_HEADER) + 8 * sum(map(prod, V10_SHAPES.values()))
# Position of the pooled learned deck and relic vectors in the shared input.
_DECK = linked.HEADER + 4 + BITS
_RELICS = _DECK + 2 * BITS
_OFFER_DATA = act.ATTENTION_INPUTS + act.context.SHARED


def _layout():
    """Compile slot-to-observation gathers. No hand or enemy index is a learned feature."""
    # Column 1 is the legacy two-room reward flag, always zero in campaign observations.
    columns = np.full((4, act.ACTIONS, _TOKEN), 1, dtype=np.intp)
    kinds = np.full((4, act.ACTIONS), -1, dtype=np.intp)
    cards, enemies = [], []
    for i in range(act.MAX_ENEMIES + 1):
        if i == act.MAX_ENEMIES:
            # The sixth living enemy uses otherwise idle menu columns in combat.
            enemies.append(np.arange(_MENU, _MENU + _FOE))
        else:
            start = _COMBAT + (i + 1) * 3 * BITS
            stats = linked.HEADER + i * linked.ENEMY_WIDTH
            enemies.append(np.r_[start:start + 3 * BITS, stats:stats + linked.ENEMY_WIDTH])
    for i in range(act.MAX_CARDS):
        start = _HAND + i * (BITS + 1)
        stats = _CARDS + i * linked.CARD_WIDTH
        cards.append(np.r_[start:start + BITS + 1, stats:stats + linked.CARD_WIDTH])
        for target in range(len(enemies) + 1):
            slot = i * linked.STRIDE + target if target < linked.STRIDE else act.MENU + i
            kinds[_COMBAT_MODE, slot] = _PLAY
            columns[_COMBAT_MODE, slot, :_CARD] = cards[-1]
            if target:
                columns[_COMBAT_MODE, slot, _ITEM:] = enemies[target - 1]
    kinds[_COMBAT_MODE, linked.END_TURN] = _END
    for i in range(act.MAX_POTIONS + act.EXTRA_POTIONS):
        start = _POTIONS + i * BITS if i < act.MAX_POTIONS else act.MENU_INPUTS + (i - act.MAX_POTIONS) * BITS
        for offset in range(act.POTION_STRIDE + 1):
            slot = act.potion_slot(i, offset)
            kinds[_COMBAT_MODE, slot] = _DISCARD + min(offset, 3)
            columns[_COMBAT_MODE, slot, :BITS] = np.arange(start, start + BITS)
            if offset >= 3:
                columns[_COMBAT_MODE, slot, _ITEM:] = enemies[offset - 3]
    kinds[_MAP_MODE, act.MAP:act.MENU] = _COLUMN + np.arange(act_map.ACTIONS)
    for i in range(act.MAX_MENU):
        start = _MENU + i * act._OPTION
        kinds[_MENU_MODE, act.MENU + i] = _OFFER
        kinds[_SPHERE_MODE, act.MENU + i] = _CELL + i
        columns[_MENU_MODE:, act.MENU + i, :act._OPTION] = np.r_[
            start + len(act.KINDS):start + act._OPTION, start:start + len(act.KINDS)]
    return columns, kinds, np.stack(cards), np.stack(enemies)


_COLUMNS, _KINDS, _HAND_COLS, _ENEMY_COLS = _layout()
_KIND_BINS = np.arange(prod(SHAPES["kind"])).reshape(SHAPES["kind"])


def _interpolate(values, edges):
    # Differences of adjacent ramps leave at most two active knots. Omit
    # the knot at zero so that missing combat fields contribute nothing.
    ramps = np.clip((values - edges[:-1]) / np.diff(edges), 0, 1)
    ramps[:, :-1] -= ramps[:, 1:]
    return ramps


_GAUGE_BINS = _interpolate(np.arange(_GAUGE_EDGES[-1] + 1)[:, None], _GAUGE_EDGES)


@lru_cache(maxsize=1024)
def _hp_row(hp, maximum):
    # Several consecutive decisions usually have the same HP. Cache only
    # the fixed basis so learned weights always take effect immediately.
    row = _interpolate(np.array([[hp / max(1, maximum)]]), _HP_EDGES)
    row.flags.writeable = False
    return row


def _gauges(inputs):
    # All columns are fixed observation fields. Restore the integral units
    # before dividing so float32 reconstruction cannot shift an HP boundary.
    units = np.rint(inputs.take(_GAUGE_NUMBERS, axis=1) * _GAUGE_SCALES)
    counts = _GAUGE_BINS.take(units.astype(np.intp), axis=0, mode="clip")
    if len(inputs) == 1:
        hp = _hp_row(units[0, 0], units[0, 1])
    else:
        hp = _interpolate(units[:, :1] / np.maximum(1, units[:, 1:2]), _HP_EDGES)
    return np.concatenate((counts.reshape(len(inputs), -1), hp), axis=1)


def _entities(x, combat):
    """Gather contiguous blocks instead of indexing every entity feature separately."""
    n = len(combat)
    hand = np.concatenate((x[combat, _HAND:_MAP].reshape(n, act.MAX_CARDS, -1),
                           x[combat, _CARDS:linked.INPUTS].reshape(n, act.MAX_CARDS, -1)), axis=2)
    foes = np.empty((n, act.MAX_ENEMIES + 1, _FOE), dtype=x.dtype)
    split = 3 * BITS
    foes[:, :-1, :split] = x[combat, _COMBAT + split:_HAND].reshape(n, act.MAX_ENEMIES, split)
    foes[:, :-1, split:] = x[combat, linked.HEADER:_CARDS].reshape(n, act.MAX_ENEMIES, -1)
    foes[:, -1] = x[combat, _MENU:_MENU + _FOE]
    return hand, foes


def _numbers(rows, columns, scales):
    # Restore integral units before indexing. Inference sees float32 and
    # PPO minibatches reconstruct those same observations in float64.
    units = np.rint(rows.take(columns, axis=-1) * scales)
    values = _BINS.take(units.astype(np.intp), axis=0, mode="clip")
    return values.reshape(*rows.shape[:-1], -1)


_FIRST = np.array([0], dtype=np.intp)
_FIRST.flags.writeable = False
_EMPTY = _FIRST[:0]
_SINGLE_ROWS = tuple(tuple(_FIRST if i == mode else _EMPTY for i in range(4)) for mode in range(4))


def _batch_routes(x, mask, owner):
    modes = np.where(x[:, 0], _COMBAT_MODE,
                     np.where(x[:, act.INPUTS], _MENU_MODE,
                              np.where(mask[:, act.MAP:act.MENU].any(axis=1), _MAP_MODE, _SPHERE_MODE)))
    return modes[owner], tuple(np.flatnonzero(modes == i) for i in range(4)), owner


def _routes(x, mask, owner):
    if len(x) != 1:
        return _batch_routes(x, mask, owner)
    # Inference and replay have just one observation. Every choice shares
    # its row, so use broadcasting instead of copying it once per choice.
    mode = (_COMBAT_MODE if x[0, 0] else _MENU_MODE if x[0, act.INPUTS]
            else _MAP_MODE if mask[0, act.MAP:act.MENU].any() else _SPHERE_MODE)
    return mode, _SINGLE_ROWS[mode], slice(None)


class Forward:
    """One query per head from the current state attends over ragged legal choices."""

    def __init__(self, model, x, mask):
        self.model = model
        self.legal = np.nonzero(mask)
        owner, slot = self.legal
        self.starts = _FIRST
        if len(x) > 1:
            starts = np.flatnonzero(owner[1:] != owner[:-1]) + 1
            _require(len(starts) == len(x) - 1, "Empty attention mask")
            self.starts = np.empty(len(x), dtype=np.intp)
            self.starts[0] = 0
            self.starts[1:] = starts
        modes, row_ids, expand = _routes(x, mask, owner)
        self.kinds = _KINDS[modes, slot]
        _require(slot.size and (self.kinds >= 0).all() and not x[:, 1].any(),
                 "Unexpected attention action")
        self.cols = _COLUMNS[modes, slot]
        g = self.inputs = np.zeros((len(x), _GLOBAL))
        # The singleton route already broadcasts one owner. Gather its columns
        # directly and use ordinary row slices instead of repeated index arrays.
        self.single = isinstance(expand, slice)
        if self.single:
            self.tokens = x[0, self.cols]
            g[0, :_BASE] = x[0, _BASE_COLS]
        else:
            self.tokens = x[owner[:, None], self.cols]
            start = 0
            for region in _SEGMENTS:
                end = start + region.stop - region.start
                g[:, start:end] = x[:, region]
                start = end
        bottles = g[:, _BASE:_BASE + BITS]
        bottles[:] = x[:, _POTIONS:_COMBAT].reshape(len(x), -1, BITS).sum(axis=1)
        bottles += x[:, act.MENU_INPUTS:act.ATTENTION_INPUTS].reshape(len(x), -1, BITS).sum(axis=1)
        c = self.combat = row_ids[_COMBAT_MODE]
        if c.size:
            if self.single:
                hand = x[0, _HAND_COLS][None]
                foes = x[0, _ENEMY_COLS][None]
            elif len(c) == 1:
                hand = x[c[:, None, None], _HAND_COLS]
                foes = x[c[:, None, None], _ENEMY_COLS]
            else:
                hand, foes = _entities(x, c)
            combat_rows = expand if self.single else c
            start = _BASE + BITS
            g[combat_rows, start:start + _CARD] = hand.sum(axis=1, dtype=float) / _HAND_DIVISOR
            start += _CARD
            g[combat_rows, start:start + _FOE] = foes.sum(axis=1, dtype=float) / _FOE_DIVISOR
        self.menus = row_ids[_MENU_MODE]
        if self.menus.size:
            m = expand if self.single else self.menus
            # The encoder packs ordinary menu rows consecutively, including
            # unavailable picks. Avoid copying 128 rows per small offer.
            rows = x[:, _MENU:act.INPUTS].reshape(len(x), -1, act._OPTION)
            width = 8
            while width < act.MAX_MENU and rows[m, width, :len(act.KINDS)].any():
                width *= 2
            options = rows[m, :width]
            self.counts = options.any(axis=2).sum(axis=1)
            _require((self.counts > 0).all(), "Missing visible choices")
            g[m, -2 * act._OPTION:-act._OPTION] = options.sum(axis=1, dtype=float) / self.counts[:, None]
            # Keep the identities of already selected cards distinct from the rest.
            self.selected = options[:, :, -1] * options[:, :, act.KINDS.index("choose_cards")]
            g[m, -act._OPTION:] = np.einsum("ij,ijk->ik", self.selected, options, dtype=float)
        base = g @ model.context + model.bias
        self.spatial = []
        for mode in (_MAP_MODE, _SPHERE_MODE):
            ids = row_ids[mode]
            if not ids.size:
                continue
            if mode == _MAP_MODE:
                features, region = x[ids, _MAP:_MENU], slice(0, act_map.INPUTS)
            else:
                board = x[ids, _MENU:act.INPUTS].reshape(len(ids), -1, act._OPTION)
                features = np.column_stack((board[:, :, -1], board[:, 0, -3:-1]))
                region = slice(act_map.INPUTS, None)
            self.spatial.append((ids, features, region))
            base[ids] += features @ model.spatial[region]
        keys = self.tokens @ model.token + model.kind[self.kinds]
        if isinstance(model, act.ContextPolicy):
            self._context_features(x, owner, slot)
            base += self.inventory @ model.composition
            keys += self.interaction @ model.interaction
        if c.size and isinstance(model, act.CombatPolicy):
            self._combat_features(x, owner, hand, foes, base, keys)
        h = self.h = np.tanh(base)
        self.keys = np.tanh(keys)
        self.q = (h @ model.query) / _QUERY_DIVISOR
        if isinstance(model, act.V10Policy):
            # This residual interacts directly with each option's learned
            # key, both in attention pooling and in the legal action logits.
            self.gauges = _gauges(g)
            self.q += self.gauges @ model.gauge_query
        dots = (self.keys * self.q[expand]).reshape(-1, HEADS, WIDTH).sum(axis=2)
        weights = np.exp(dots - np.maximum.reduceat(dots, self.starts, axis=0)[expand])
        self.alpha = weights / self.reduce(weights)[expand]
        self.pool = self.reduce(self.weighted(self.keys))
        self.hidden = np.concatenate((h, self.pool), axis=1)
        self.choices = np.tanh(self.keys + (h @ model.state + self.pool @ model.mix)[expand])
        # A shared context shift can cancel between competing actions. Also
        # let each state's queries score the matching action keys directly.
        logits = self.choices @ model.score + HEAD_SCALE * dots.sum(axis=1)
        scores = np.exp(logits - np.maximum.reduceat(logits, self.starts)[expand])
        self.probs = np.zeros(mask.shape)
        self.probs[self.legal] = scores / self.reduce(scores)[expand]
        _require(np.isfinite(self.probs).all(), "Nonfinite attention logits")

    def _context_features(self, x, owner, slot):
        """Pair each identity with its upgrade level and the learned relic inventory."""
        self.deck = self.inputs[:, _DECK:_DECK + BITS]
        self.relics = self.inputs[:, _RELICS:_RELICS + BITS]
        self.inventory = np.empty((len(x), act.context.SHARED + BITS))
        self.inventory[:, :act.context.SHARED] = x[:, act.ATTENTION_INPUTS:_OFFER_DATA]
        np.multiply(self.deck, self.relics, out=self.inventory[:, -BITS:])
        self.interaction = np.empty((len(slot), act.context.DETAIL + 2 * BITS))
        meta = self.interaction[:, :act.context.DETAIL]
        meta.fill(0)
        if self.menus.size:
            rows = x[:, _OFFER_DATA:].reshape(len(x), act.MAX_MENU, act.context.DETAIL)
            if self.single:
                meta[:] = rows[0, slot - act.MENU]
            else:
                offers = self.kinds == _OFFER
                meta[offers] = rows[owner[offers], slot[offers] - act.MENU]
        if self.combat.size:
            play = self.kinds == _PLAY
            meta[play, 2] = self.tokens[play, _CARD - 2]
            meta[play, 3] = 1
        self.level = meta[:, 2:3]
        identity = self.tokens[:, :BITS]
        np.multiply(identity, self.level, out=self.interaction[:, -2 * BITS:-BITS])
        held = self.relics if len(x) == 1 else self.relics[owner]
        np.multiply(identity, held, out=self.interaction[:, -BITS:])

    def _combat_features(self, x, owner, hand, foes, base, keys):
        """Share encoders between all visible entities and each legal item/target pair."""
        model, c = self.model, self.combat
        self.hand, self.foes = hand, foes
        rows = slice(None) if self.single else c
        self.resources = x[rows, _RESOURCES]
        # No biases here. Absent cards, enemies and targets contribute exactly zero.
        self.cards = np.tanh(hand @ model.hand_encoder)
        enemy_features = foes @ model.foe_encoder
        resources = self.resources @ model.resource_encoder
        if isinstance(model, act.ActionPolicy):
            self.player_numbers = _numbers(self.resources, _PLAYER_NUMBERS, _PLAYER_SCALES)
            self.enemy_numbers = _numbers(foes, _FOE_NUMBERS, _FOE_SCALES)
            resources += self.player_numbers @ model.player_numbers
            enemy_features += self.enemy_numbers @ model.enemy_numbers
        self.enemies = np.tanh(enemy_features)
        cards = self.cards.sum(axis=1) / _HAND_DIVISOR
        enemies = self.enemies.sum(axis=1) / _FOE_DIVISOR
        self.battle = np.concatenate((cards, enemies, resources), axis=1)
        base[rows] += self.battle @ model.combat_state
        if c.size == len(x):
            self.moves, self.move_starts = slice(None), self.starts
        else:
            # Compact mixed minibatches. Order within each legal action set is unchanged.
            self.moves = np.flatnonzero(self.kinds <= _TARGET)
            self.move_starts = np.searchsorted(self.moves, self.starts[c])
            owner = np.searchsorted(c, owner[self.moves])
        moves = self.tokens[self.moves]
        self.items, self.targets = moves[:, :_CARD], moves[:, _ITEM:]
        pairs = self.items @ model.hand_encoder + self.targets @ model.foe_encoder
        if isinstance(model, act.ActionPolicy):
            self.move_numbers = _numbers(moves, _MOVE_NUMBERS, _MOVE_SCALES)
            pairs += self.move_numbers @ model.move_numbers
        pooled = cards + enemies + resources
        self.cross = np.tanh(pairs + (pooled if self.single else pooled[owner]))
        keys[self.moves] += self.cross @ model.combat_key

    def reduce(self, rows):
        return np.add.reduceat(rows, self.starts, axis=0)

    def weighted(self, rows):
        return (rows.reshape(-1, HEADS, WIDTH) * self.alpha[:, :, None]).reshape(-1, KEY)


class Batch(Forward):
    """Differentiate through the candidate scores, normalized attention and shared embeddings."""

    def __init__(self, state, samples, *, workspace=None, v9=False):
        from .ppo_net import _Table
        self.critic = state.critic
        self.turn = state.turn
        self.v9 = v9
        self.mask = np.stack([s.mask for s in samples])
        self.actions = np.arange(len(samples)), np.array([s.action for s in samples])
        self.old = np.zeros(self.mask.shape)
        self.old[self.mask] = np.concatenate([s.old for s in samples])
        if workspace is None:
            workspace = np.empty((len(samples), state.actor.inputs))
        x = self.scratch = workspace[:len(samples)]
        x.fill(0)
        for i, sample in enumerate(samples):
            x[i, sample.cols] = sample.values
        self.table = _Table(samples)
        self.table.insert(x, state.actor._embeddings)
        super().__init__(state.actor, x, self.mask)
        if isinstance(state.actor, act.ActionPolicy):
            # The selected choice is available only after scoring all legal options.
            # Keep the value baseline independent of it.
            owners, slots = self.legal
            self.chosen = np.flatnonzero(slots == self.actions[1][owners])
            _require(len(self.chosen) == len(samples), "Missing chosen legal action")
            self.action_features = np.column_stack((self.h, self.choices[self.chosen]))
            predictions = np.column_stack((self.hidden @ self.critic[:-1, :-3],
                                           self.action_features @ self.critic[:-1, -3:])) + self.critic[-1]
            if self.turn is not None:
                # Add to the original state predictions, preserving them exactly on upgrade.
                predictions[:, 8:11] += self.action_features[:, HIDDEN:] @ self.turn
            if self.v9:
                # Future outcomes use the chosen action in place of the pooled
                # offer. Column zero remains a state-only bootstrap estimate.
                predictions[:, 1:8] = self.action_features @ self.critic[:-1, 1:8] + self.critic[-1, 1:8]
        else:
            predictions = self.hidden @ self.critic[:-1] + self.critic[-1]
        self.values, self.outcomes = predictions[:, 0], predictions[:, 1:]

    def backward(self, dlogits, dvalue, doutcomes):
        model = self.model
        owner = self.legal[0]
        dv = np.column_stack((dvalue, doutcomes))
        logits = dlogits[self.legal]
        dscore = logits @ self.choices
        dz = logits[:, None] * model.score
        if isinstance(model, act.ActionPolicy):
            common = dv[:, :-3]
            if self.v9:
                common = common.copy()
                common[:, 1:8] = 0
            critic = np.column_stack((self.hidden.T @ common, self.action_features.T @ dv[:, -3:]))
            dh = common @ self.critic[:-1, :-3].T
            da = dv[:, -3:] @ self.critic[:-1, -3:].T
            if self.v9:
                critic[:, 1:8] = self.action_features.T @ dv[:, 1:8]
                da += dv[:, 1:8] @ self.critic[:-1, 1:8].T
            dh[:, :HIDDEN] += da[:, :HIDDEN]
            dz[self.chosen] += da[:, HIDDEN:]
            if self.turn is not None:
                dz[self.chosen] += dv[:, 8:11] @ self.turn.T
        else:
            critic = self.hidden.T @ dv
            dh = dv @ self.critic[:-1].T
        critic = np.vstack((critic, dv.sum(axis=0)))
        dz *= 1 - self.choices ** 2
        shared = self.reduce(dz)
        dstate = self.h.T @ shared
        dmix = self.pool.T @ shared
        dp = dh[:, HIDDEN:] + shared @ model.mix.T
        # Softmax derivative for each head, including the value path through the same keys.
        diff = (self.keys - self.pool[owner]) * dp[owner]
        ddot = self.alpha * diff.reshape(-1, HEADS, WIDTH).sum(axis=2)
        ddot += HEAD_SCALE * logits[:, None]
        scalar = np.repeat(ddot, WIDTH, axis=1)
        dqueries = self.reduce(scalar * self.keys)
        dq = dqueries / _QUERY_DIVISOR
        dquery = self.h.T @ dq
        dk = (dz + self.weighted(dp[owner]) + scalar * self.q[owner]) * (1 - self.keys ** 2)
        # Bins accumulate in legal-action order, including repeated actions of one kind.
        dkind = np.bincount(_KIND_BINS[self.kinds].ravel(), dk.ravel(),
                            minlength=model.kind.size).reshape(model.kind.shape)
        dtoken = self.tokens.T @ dk
        dh = dh[:, :HIDDEN] + shared @ model.state.T + dq @ model.query.T
        base = dh * (1 - self.h ** 2)
        spatial = np.zeros_like(model.spatial)
        for ids, features, region in self.spatial:
            spatial[region] = features.T @ base[ids]
        context = self.inputs.T @ base
        g, item = base @ model.context.T, dk @ model.token[:BITS].T
        extra = ()
        if isinstance(model, act.ContextPolicy):
            extra = self.inventory.T @ base, self.interaction.T @ dk
            cross = base @ model.composition[-BITS:].T
            level, held = np.split(dk @ model.interaction[-2 * BITS:].T, 2, axis=1)
            item += level * self.level + held * self.relics[owner]
            g[:, _DECK:_DECK + BITS] += cross * self.relics
            g[:, _RELICS:_RELICS + BITS] += cross * self.deck + self.reduce(held * self.tokens[:, :BITS])
        hand_delta = None
        if isinstance(model, act.CombatPolicy):
            combat, hand_delta = self._combat_gradient(base, dk, item)
            extra += combat
        if isinstance(model, act.V10Policy):
            extra += (self.gauges.T @ dqueries,)
        table = self._embedding_gradient(g, item, hand_delta)
        gradients = context, spatial, base.sum(axis=0), dtoken, dkind, dquery, dstate, dmix, dscore, table, *extra, critic
        if self.turn is not None:
            gradients += (self.action_features[:, HIDDEN:].T @ dv[:, 8:11],)
        return gradients

    def _combat_gradient(self, base, dk, item):
        model, c = self.model, self.combat
        if not c.size:
            return tuple(np.zeros(shape) for name, shape in model.shapes().items()
                         if name in ACTION_SHAPES and name not in CONTEXT_SHAPES), None
        dbase, dkeys = base[c], dk[self.moves]
        dpair = (dkeys @ model.combat_key.T) * (1 - self.cross ** 2)
        # Each pool feeds both the state projection and every action in that state.
        pooled = (dbase @ model.combat_state.T).reshape(len(c), 3, _UNIT)
        pooled += np.add.reduceat(dpair, self.move_starts, axis=0)[:, None, :]
        dcards = pooled[:, :1] * (1 - self.cards ** 2) / _HAND_DIVISOR
        denemies = pooled[:, 1:2] * (1 - self.enemies ** 2) / _FOE_DIVISOR
        hand = self.items.T @ dpair + self.hand.reshape(-1, _CARD).T @ dcards.reshape(-1, _UNIT)
        foe = self.targets.T @ dpair + self.foes.reshape(-1, _FOE).T @ denemies.reshape(-1, _UNIT)
        resources = self.resources.T @ pooled[:, 2]
        item[self.moves] += dpair @ model.hand_encoder[:BITS].T
        gradients = hand, foe, resources, self.battle.T @ dbase, self.cross.T @ dkeys
        if isinstance(model, act.ActionPolicy):
            enemy = self.enemy_numbers.reshape(-1, self.enemy_numbers.shape[-1])
            gradients += (self.player_numbers.T @ pooled[:, 2],
                          enemy.T @ denemies.reshape(-1, _UNIT),
                          self.move_numbers.T @ dpair)
        return gradients, dcards @ model.hand_encoder[:BITS].T

    def _embedding_gradient(self, g, item, hand_delta):
        # Only inventory, hand and offer identity columns refer to trainable embeddings.
        dx = self.scratch
        dx[self.table.locations] = 0
        dx[:, linked.INPUTS:_POTIONS] = g[:, linked.HEADER:linked.HEADER + _POTIONS - linked.INPUTS]
        if self.combat.size:
            start = _BASE + BITS
            cards = g[self.combat, None, start:start + BITS] / _HAND_DIVISOR
            if hand_delta is not None:
                cards = cards + hand_delta
            dx[self.combat[:, None, None], _HAND_COLS[:, :BITS]] = cards
        if self.menus.size:
            m = self.menus
            options = dx[:, _MENU:act.INPUTS].reshape(len(dx), -1, act._OPTION)
            options[m, :self.selected.shape[1]] = (
                g[m, None, -2 * act._OPTION:-act._OPTION] / self.counts[:, None, None]
                + self.selected[:, :, None] * g[m, None, -act._OPTION:])
        owner, columns = self.legal[0][:, None], self.cols[:, :BITS]
        if dx.flags.c_contiguous:
            # One flat index per scalar preserves the ordered scatter even when
            # several legal targets point to the same hand embedding.
            np.add.at(dx.ravel(), (owner * dx.shape[1] + columns).ravel(), item.ravel())
        else:
            np.add.at(dx, (owner, columns), item)
        return self.table.gradient(dx, self.model._embeddings)
