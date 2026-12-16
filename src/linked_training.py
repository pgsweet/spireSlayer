"""Bounded two-room genetic experiment. Never label these results as Act 1 clears."""

import hashlib
import json
import logging
from threading import Event, Thread

import numpy as np

from . import benchmark_worker as workers
from .linked_cases import NETWORKS, SEEDS, compact, validate_cases
from .training.evolution import _breed
from .training.linked_policy import ACTIONS, INPUTS, VERSION
from .training.policy import NeuralPolicy
from .training.rewards import ActOneTrial
from .training.storage import atomic_output, unique_fields
from tests.check_divine_catalog import BUILD

LOG = logging.getLogger(__name__)
LIMIT = 100
BLOCK = 5
HOLDOUT = [9000, 9001, 9002, 9003]
TOTAL = len(NETWORKS) * len(SEEDS) * len(HOLDOUT)
GENETICS = dict(elites=3, parents=6, mutation_rate=0.05, mutation_strength=0.1)
SPEC = dict(schema=1, policy=VERSION, inputs=INPUTS, actions=ACTIONS, hidden=workers.LINKED_HIDDEN,
            networks=NETWORKS, seeds=list(SEEDS), build=BUILD, genetics=GENETICS,
            holdout=HOLDOUT, draw_start=1000, mutation_seed=2026)


def _require(ok):
    if not ok:
        raise ValueError("Invalid linked training evidence")


def training_draws(generation):
    first = SPEC["draw_start"] + (generation - 1) * len(HOLDOUT)
    return list(range(first, first + len(HOLDOUT)))


def _verified_case(case):
    """Count unique final defeats per room again at the worker boundary."""
    ledger = ActOneTrial()
    _require(case["phased"] is True and case["replay"] is False and case["policy_version"] == VERSION)
    for index, fight in enumerate(case["fights"]):
        seen = set()
        _require(index < 2 and len(fight["outcomes"]) == (3, 1)[index])
        for event in fight["outcomes"]:
            key = event["combat_id"]
            _require(type(key) is int and key >= 0 and key not in seen
                     and event["outcome"] in ("alive", "defeated", "escaped"))
            seen.add(key)
            if event["outcome"] == "defeated":
                ledger.confirm_enemy_defeat(fight=index, combat_id=key)
    _require(case["enemy_points"] == ledger.enemy_points)
    return compact(case)


def score(cases, openings, draws):
    _require(len(draws) == len(set(draws)) == len(HOLDOUT))
    validate_cases(cases, openings, draws, complete=True)
    scores = [0] * len(NETWORKS)
    for case in cases:
        scores[case["network"]] += case["enemy_points"]
    return scores, dict(points=sum(scores), best=max(scores),
                        wins=sum(c["second_won"] is True for c in cases))


def _initial():
    return [NeuralPolicy(INPUTS, ACTIONS, seed=i) for i in NETWORKS]


def _check_state(state):
    _require(set(state) == {"before", "after", "history", "validated_generation", "openings"})
    rows = state["history"]
    n = state["validated_generation"]
    _require(isinstance(rows, list) and len(rows) <= LIMIT and type(n) is int and 0 <= n <= len(rows)
             and (state["after"] is None) == (n == 0))
    hashes = state["openings"]
    _require(isinstance(hashes, dict) and set(hashes) == set(SEEDS)
             and all(isinstance(v, str) and len(v) == 64 and all(c in "0123456789abcdef" for c in v)
                     for v in hashes.values()))

    def check_summary(row, generation=None):
        fields = {"best", "wins", "points"}
        if generation is not None:
            fields.add("generation")
        _require(isinstance(row, dict) and set(row) == fields)
        if generation is not None:
            _require(type(row["generation"]) is int and row["generation"] == generation)
        _require(all(type(row[k]) is int for k in ("points", "best", "wins"))
                 and 0 <= row["wins"] <= TOTAL
                 and 0 <= row["best"] <= 4 * TOTAL // len(NETWORKS)
                 and row["best"] <= row["points"] <= len(NETWORKS) * row["best"])

    check_summary(state["before"])
    if n:
        check_summary(state["after"])
    for i, row in enumerate(rows, 1):
        check_summary(row, i)


def save(path, population, state):
    """Single atomic snapshot: canonical header, fixed-size weights and checksum."""
    _check_state(state)
    _require(len(population) == len(NETWORKS))
    header = json.dumps([SPEC, state], sort_keys=True, allow_nan=False).encode()
    payload = header + b"\n" + b"".join(workers.pack_policy(p) for p in population)
    with atomic_output(path) as file:
        file.write(hashlib.sha256(payload).digest() + payload)


def load(path, read):
    data = read(path, 8 * 1024 * 1024)
    payload = data[32:]
    _require(hashlib.sha256(payload).digest() == data[:32])
    header, weights = payload.split(b"\n", 1)
    _, state = json.loads(header, object_pairs_hook=unique_fields)
    _require(header == json.dumps([SPEC, state], sort_keys=True, allow_nan=False).encode())
    _check_state(state)
    width = workers.POLICY_BYTES
    _require(len(weights) == width * len(NETWORKS))
    return [workers.unpack_policy(weights[i:i + width]) for i in range(0, len(weights), width)], state


class Training:
    """One resumable population per simulator history; explicit start, never auto-run."""

    def __init__(self, runs, runtime, read):
        self.runs = runs
        self.runtime = runtime
        self.path = runs.directory / "linked-training.bin"
        self.cancelled = Event()
        if self.path.exists() or self.path.is_symlink():
            self.population, self.state = load(self.path, read)
            validated = self.generation and self.generation == self.state["validated_generation"]
            self.status = "completed" if validated else "interrupted"
        else:
            self.population = _initial()
            self.state = dict(before=None, after=None, history=[], validated_generation=0, openings=None)
            self.status = "ready"
        self.target = self.generation
        self.phase = None
        self.done = 0

    @property
    def generation(self):
        return len(self.state["history"])

    def view(self):
        # The caller holds runs.lock. Published state is immutable.
        return {k: v for k, v in self.state.items() if k != "openings"} | dict(
            generation=self.generation, target=self.target, status=self.status, phase=self.phase,
            done=self.done, total=TOTAL, limit=LIMIT, cancelling=self.status == "running"
            and self.cancelled.is_set())

    def request(self, generation, *, stop=False):
        if type(generation) is not int or not 0 <= generation <= LIMIT:
            raise ValueError("Invalid generation")
        with self.runs.lock:
            if self.runs.closed or generation != self.generation:
                return None
            if stop:
                if self.status != "running":
                    return None
                self.cancelled.set()
                return generation
            if self.runs.worker and self.runs.worker.is_alive():
                return None
            if generation == LIMIT and self.state["validated_generation"] == LIMIT:
                return None
            # Retry a missing holdout before advancing to a new block.
            validation_due = generation and self.state["validated_generation"] < generation
            self.target = generation if validation_due else min(generation + BLOCK, LIMIT)
            self.cancelled.clear()
            self.status = "running"
            self.done = 0
            self.runs.worker = Thread(target=self._run, daemon=True)
            try:
                self.runs.worker.start()
            except RuntimeError:
                self.status = "failed"
                raise
            return generation

    def _check_stop(self):
        if self.cancelled.is_set() or self.runs.closed:
            raise InterruptedError

    def _batch(self, phase, draws):
        with self.runs.lock:
            self._check_stop()
            self.phase, self.done = phase, 0
        cases = []

        def progress(i, total, case):
            self._check_stop()
            _require(i == len(cases) + 1 and total == TOTAL)
            cases.append(_verified_case(case))
            with self.runs.lock:
                self.done = i

        openings = workers.run_population(self.runtime, self.population, draws, progress, self.cancelled)
        self._check_stop()
        _require(self.state["openings"] in (None, openings))
        scores, summary = score(cases, openings, draws)
        return scores, summary, openings

    def _commit(self, population, **updates):
        with self.runs.lock:
            self._check_stop()
            state = self.state | updates
            save(self.path, population, state)
            self.population, self.state = population, state

    def _run(self):
        status = "completed"
        try:
            if self.state["before"] is None:
                _, baseline, hashes = self._batch("baseline", HOLDOUT)
                self._commit(self.population, before=baseline, openings=hashes)
            while self.generation < self.target:
                n = self.generation + 1
                scores, summary, _ = self._batch("training", training_draws(n))
                # A generation-specific stream makes restarts independent of worker timing.
                rng = np.random.default_rng([SPEC["mutation_seed"], n])
                children = _breed(self.population, scores, rng=rng, **GENETICS)
                rows = [*self.state["history"], dict(generation=n, **summary)]
                self._commit(children, history=rows)
            _, result, _ = self._batch("validation", HOLDOUT)
            self._commit(self.population, after=result, validated_generation=self.generation)
        except Exception:
            status = "cancelled" if self.cancelled.is_set() else "failed"
            if status == "failed":
                LOG.exception("Training stopped after generation %d", self.generation)
        finally:
            with self.runs.lock:
                self.status = status
                self.phase = None
