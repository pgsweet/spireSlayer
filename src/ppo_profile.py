"""Per-job PPO diagnostics. No measurements enter policy data or checkpoint records."""

from collections import Counter
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, timezone
import json
import logging
from math import ceil
from threading import Lock
from time import perf_counter

from .ppo_resources import Resources


_current = ContextVar("ppo_timing", default=None)
_PHASES = ("rollout", "replay_wait", "learning", "save")
_WORKER = {"simulation", "encoding", "inference", "packet"}
_DETAILED_WORKER = _WORKER | {"native", "serialize", "decode"}
# Fixed order of ActionClock fields in divine-campaign-profile.patch.
NATIVE_STAGES = ("native_reset", "native_validate", "native_play", "native_end_turn",
                 "native_room", "native_action", "native_settle", "native_creatures",
                 "native_piles", "native_legal", "native_observation", "native_hash", "native_capture",
                 "native_construct", "native_map", "native_event", "native_reward", "native_choice",
                 "native_advance", "native_potion")
_CAMPAIGN_WORKER = _DETAILED_WORKER.union(NATIVE_STAGES)
_ACTION_TIMES = _CAMPAIGN_WORKER | {"choice_calls", "turn_calls", "slow_choices",
                                   "slow_turns", "slow_choice_s", "slow_turn_s"}
_ACTION_INDEX = tuple((NATIVE_STAGES.index(stage) + 2, stage, label) for stage, label in
                      (("native_choice", "choice"), ("native_end_turn", "turn")))
_SLOW_TICKS = 100_000  # 10 ms in TimeSpan ticks. Diagnostic only.


@contextmanager
def collect():
    values = Counter()
    token = _current.set(values)
    try:
        yield values
    finally:
        _current.reset(token)


def active():
    return _current.get() is not None


def record(name, value):
    values = _current.get()
    if values is not None:
        if name == "trial_max":
            values[name] = max(values[name], value)
        else:
            values[name] += value


@contextmanager
def timed(name):
    start = perf_counter()
    try:
        yield
    finally:
        record(name, perf_counter() - start)


def record_rpc(ticks, decode):
    """TimeSpan ticks (100 ns). A bad diagnostic never invalidates a game."""
    values = _current.get()
    if (values is None or type(ticks) is not list or len(ticks) not in (2, 2 + len(NATIVE_STAGES))
            or not all(type(t) is int and 0 <= t <= 300_000_000 for t in ticks)
            or sum(ticks[2:]) > ticks[0]):
        return
    values["native"] += ticks[0] / 10_000_000
    values["serialize"] += ticks[1] / 10_000_000
    values["decode"] += decode
    if len(ticks) > 2:
        # Most stages are zero on any one RPC. Initialize the full schema
        # once per game and charge only the active stages thereafter.
        if "choice_calls" not in values:
            values.update(dict.fromkeys(_ACTION_TIMES - _DETAILED_WORKER, 0))
        for name, value in zip(NATIVE_STAGES, ticks[2:], strict=True):
            if value:
                values[name] += value / 10_000_000
        for index, _, label in _ACTION_INDEX:
            if ticks[index]:
                values[label + "_calls"] += 1
                if ticks[index] >= _SLOW_TICKS:
                    values["slow_" + label + "s"] += 1
                    values["slow_" + label + "_s"] += ticks[index] / 10_000_000


def worker_metrics(data):
    """Only propagate bounded numerical diagnostics from a restricted worker."""
    if (type(data) is not dict or data.keys() not in (_WORKER, _DETAILED_WORKER, _CAMPAIGN_WORKER, _ACTION_TIMES)
            or not all(type(v) in (int, float) and 0 <= v <= 86400 for v in data.values())):
        return None
    if data.keys() == _WORKER:
        return data
    # The residual includes request encoding, pipe I/O and scheduler delays.
    residual = data["simulation"] - data["native"] - data["serialize"] - data["decode"]
    if data.keys() == _ACTION_TIMES:
        for _, stage, label in _ACTION_INDEX:
            calls, slow = data[label + "_calls"], data["slow_" + label + "s"]
            duration = data["slow_" + label + "_s"]
            if (type(calls) is not int or type(slow) is not int or slow > calls
                    or (not slow and duration) or duration > data[stage] + 1e-9
                    or duration + 1e-9 < slow * _SLOW_TICKS / 10_000_000):
                return None
    if "native_play" in data:
        remaining = data["native"] - sum(data[name] for name in NATIVE_STAGES)
        if remaining < -1e-9:
            return None
        data = dict(data, native_other=max(0.0, remaining))
    return dict(data, transport=residual) if residual >= 0 else None


def pair_metrics(rows, *, played):
    """Validate each completed game on a paired lane before adding its times."""
    if type(rows) is not list or len(rows) != 1 + played:
        return None
    combined = Counter(pair_alt_games=0)
    for label, row in zip(("pair_base_", "pair_alt_"), rows):
        game = worker_metrics(row)
        if game is None:
            return None
        combined.update(game)
        combined[label + "games"] = 1
        for key in ("simulation", "encoding", "inference", "native_choice", "native_end_turn"):
            if key in game:
                combined[label + key] = game[key]
    return dict(combined)


class Profile:
    """One request, including setup, evaluations, completed updates and shutdown."""

    def __init__(self, directory, run_id, start, target, *, interval, campaign_interval, extended):
        self.log = directory / "ppo-performance.jsonl"
        self.job = dict(run_id=run_id, started=datetime.now(timezone.utc).isoformat(),
                        start=start, target=target)
        self.resources = Resources()
        self.lock = Lock()
        self.interval = interval
        self.campaign_interval = campaign_interval
        self.extended = extended
        self.setup = self.evaluation = 0.0
        self.evaluation_parts = Counter()
        self.sums = Counter()
        self.times = []
        self.panels = {False: [], True: []}
        self.last_panel = start
        self.evaluating = None
        self.began = perf_counter()
        self.end = self.batch_start = None

    def _write(self, kind, **data):
        if self.log is None:
            return
        try:
            line = json.dumps(dict(self.job, event=kind, **data), allow_nan=False)
            with self.log.open("a", encoding="utf-8") as output:
                output.write(line + "\n")
        except (OSError, ValueError):
            logging.getLogger(__name__).warning("Cannot write PPO performance log", exc_info=True)
            self.log = None

    @contextmanager
    def measure(self, kind, update, *, campaign=False):
        start = perf_counter()
        with self.lock:
            if kind == "update":
                self.batch_start = start
            elif kind == "evaluation":
                self.evaluating = (campaign, start)
        complete = False
        with collect() as data:
            try:
                yield
                complete = True
            finally:
                seconds = perf_counter() - start
                with self.lock:
                    if kind == "setup":
                        self.setup += seconds
                    elif kind == "evaluation":
                        self.evaluating = None
                        self.evaluation += seconds
                        self.evaluation_parts.update(data)
                        if complete:
                            self.panels[campaign].append(seconds)
                            self.last_panel = update
                    else:
                        self.batch_start = None
                        if complete:
                            self.times.append(seconds)
                            self.sums.update(data)
                self._write(kind, update=update, campaign=campaign, complete=complete, seconds=seconds,
                            metrics=data, resources=self.resources.view())

    def finish(self, status):
        self.resources.stop()
        with self.lock:
            self.end = perf_counter()
        self._write("end", status=status, summary=self.view())

    def _eta(self, now):
        if self.end is not None or not self.times:
            return None, False
        start, target = self.job["start"], self.job["target"]
        left = target - start - len(self.times)
        # Exclude the cold update once a warm one exists. Account for work already in flight.
        recent = self.times[max(1, len(self.times) - 10):] or self.times
        mean = sum(recent) / len(recent)
        used = min(mean, now - self.batch_start) if self.batch_start is not None else 0
        seconds = max(0, left * mean - used)
        partial = False
        # Recovered panels at the starting update inform cost but don't replace future panels.
        full = target // self.campaign_interval - self.last_panel // self.campaign_interval if self.extended else 0
        total = target // self.interval - self.last_panel // self.interval
        for campaign, count in ((True, full), (False, total - full)):
            if not count:
                continue
            samples = self.panels[campaign]
            if not samples:
                partial = True
                continue
            duration = sum(samples) / len(samples)
            seconds += count * duration
            if self.evaluating and self.evaluating[0] == campaign:
                seconds -= min(duration, now - self.evaluating[1])
        return (seconds if seconds > 0 else None), partial

    def view(self):
        with self.lock:
            now = self.end if self.end is not None else perf_counter()
            eta, partial = self._eta(now)
            evaluating = now - self.evaluating[1] if self.evaluating else 0
            result = dict(elapsed_s=now - self.began, setup_s=self.setup, evaluation_s=self.evaluation + evaluating,
                          evaluation_parts=dict(self.evaluation_parts),
                          eta_s=eta, eta_partial=partial, updates=len(self.times), resources=self.resources.view())
            if not self.times:
                return result
            n, total, sums = len(self.times), sum(self.times), self.sums
            phases = {k: sums[k] / n for k in _PHASES}
            phases["other"] = max(0, total / n - sum(phases.values()))
            detail = {k: v / n for k, v in sums.items() if k not in phases}
            if sums["worker_capacity"]:
                detail["worker_pct"] = 100 * sums["worker_busy"] / sums["worker_capacity"]
            if sums["attempts"]:
                detail["trial_mean"] = sums["worker_busy"] / sums["attempts"]
            return dict(result, mean_s=total / n, latest_s=self.times[-1], first_s=self.times[0],
                        warm_mean_s=(total - self.times[0]) / (n - 1) if n > 1 else None,
                        p95_s=sorted(self.times)[ceil(.95 * n) - 1],
                        games_per_min=60 * sums["games"] / total if total else None,
                        decisions_per_s=sums["decisions"] / total if total else None,
                        phases=phases, detail=detail)
