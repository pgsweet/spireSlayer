"""Bounded two-room genetic experiment. Never label these results as Act 1 clears."""

import hashlib
import json
import logging
import secrets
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
from tests.check_linked import STARTER_CARDS, STARTER_RELICS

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
    result = compact(case)
    if case["card_taken"] is not None:
        result["card_upgrades"] = case["card_upgrades"]
    return result


def score(cases, openings, draws):
    _require(len(draws) == len(set(draws)) == len(HOLDOUT))
    validate_cases(cases, openings, draws, complete=True, training=True)
    scores = [0] * len(NETWORKS)
    for case in cases:
        scores[case["network"]] += case["enemy_points"]
    return scores, dict(points=sum(scores), best=max(scores),
                        wins=sum(c["second_won"] is True for c in cases))


def _new_id():
    return secrets.randbelow(2**52 - 1) + 1


def _initial(run_id=0):
    # Zero preserves the exact original population for pre-run-ID checkpoints.
    return [NeuralPolicy(INPUTS, ACTIONS, seed=run_id * len(NETWORKS) + i) for i in NETWORKS]


def _empty_state():
    return dict(before=None, after=None, history=[], validated_generation=0, openings=None)


def _check_state(state):
    fields = set(_empty_state())
    if "matrices" in state:
        fields.add("matrices")
        if "replayed_through" in state:
            fields.add("replayed_through")
    if "run_id" in state:
        _require(type(state["run_id"]) is int and 0 < state["run_id"] < 2**52)
        fields.add("run_id")
    _require(set(state) == fields)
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
    matrices = state.get("matrices", {})
    _require(isinstance(matrices, dict))
    replayed = state.get("replayed_through", 0)
    _require(type(replayed) is int and 0 <= replayed <= len(rows)
             and all(str(i) in matrices for i in range(1, replayed + 1)))
    for key, cases in matrices.items():
        phase, generation, draws = _batch_info(key, n)
        if phase == "training":
            _require(1 <= generation <= len(rows))
            summary = rows[generation - 1]
        else:
            summary = state["before" if phase == "baseline" else "after"]
        _, actual = score(cases, hashes, draws)
        _require(summary is not None and all(summary[k] == v for k, v in actual.items()))


def _batch_info(key, validated):
    if key in ("baseline", "validation"):
        return key, 0 if key == "baseline" else validated, HOLDOUT
    _require(isinstance(key, str) and key.isdecimal() and str(int(key)) == key)
    return "training", int(key), training_draws(int(key))


def _header(state):
    schema = 3 if "matrices" in state else 2 if "run_id" in state else 1
    spec = SPEC | {"schema": schema}
    return json.dumps([spec, state], sort_keys=True, allow_nan=False).encode()


def _snapshot(population, state):
    _check_state(state)
    _require(len(population) == len(NETWORKS))
    header = _header(state)
    payload = header + b"\n" + b"".join(workers.pack_policy(p) for p in population)
    return hashlib.sha256(payload).digest() + payload


def save(path, population, state):
    """Single atomic snapshot: canonical header, fixed-size weights and checksum."""
    data = _snapshot(population, state)
    with atomic_output(path) as file:
        file.write(data)


def load(path, read):
    data = read(path, 8 * 1024 * 1024)
    payload = data[32:]
    _require(hashlib.sha256(payload).digest() == data[:32])
    header, weights = payload.split(b"\n", 1)
    _, state = json.loads(header, object_pairs_hook=unique_fields)
    _require(isinstance(state, dict) and header == _header(state))
    _check_state(state)
    width = workers.POLICY_BYTES
    _require(len(weights) == width * len(NETWORKS))
    return [workers.unpack_policy(weights[i:i + width]) for i in range(0, len(weights), width)], state


class Training:
    """One resumable population per simulator history; explicit start, never auto-run."""

    def __init__(self, runs, runtime, read):
        self.runs = runs
        self.runtime = runtime
        self.read = read
        self.path = runs.directory / "linked-training.bin"
        self.cancelled = Event()
        if self.path.exists() or self.path.is_symlink():
            self.population, self.state = load(self.path, read)
            validated = self.generation and self.generation == self.state["validated_generation"]
            self.status = "completed" if validated else "interrupted"
        else:
            self.population = _initial()
            self.state = _empty_state()
            self.status = "ready"
        self.target = self.generation
        self.phase = None
        self.done = TOTAL if self.status == "completed" else 0
        self.live = None
        self.previous = None

    @property
    def generation(self):
        return len(self.state["history"])

    def view(self, selection=None):
        # The caller holds runs.lock. Published state is immutable.
        matrices = self.state.get("matrices", {})
        available = sorted(int(k) for k in matrices if k.isdecimal())
        detail = None
        if self.live and selection is None:
            detail = self.live | {"cases": self.live["cases"].copy()}
        else:
            key = selection or str(self.generation)
            if key in matrices:
                phase, generation, draws = _batch_info(key, self.state["validated_generation"])
                detail = dict(phase=phase, generation=generation, draws=draws,
                              cases=matrices[key], complete=True,
                              replayed=generation <= self.state.get("replayed_through", -1))
        return {k: v for k, v in self.state.items() if k not in ("openings", "matrices")} | dict(
            detail=detail, available=available, holdouts=[k for k in ("baseline", "validation") if k in matrices],
            starter=dict(cards=STARTER_CARDS, relics=STARTER_RELICS),
            run_id=self.state.get("run_id", 0), generation=self.generation, target=self.target,
            status=self.status, phase=self.phase,
            done=self.done, total=TOTAL, limit=LIMIT, cancelling=self.status == "running"
            and self.cancelled.is_set())

    def request(self, generation, *, run_id=0, generations=None, fresh=False, stop=False):
        if type(generation) is not int or not 0 <= generation <= LIMIT:
            raise ValueError("Invalid generation")
        if type(run_id) is not int or not 0 <= run_id < 2**52 or type(fresh) is not bool:
            raise ValueError("Invalid training run")
        if generations is not None and (type(generations) is not int or not 1 <= generations <= LIMIT):
            raise ValueError("Invalid generation count")
        with self.runs.lock:
            if self.runs.closed or generation != self.generation or run_id != self.state.get("run_id", 0):
                return None
            if stop:
                if self.status != "running":
                    return None
                self.cancelled.set()
                return generation
            if self.runs.worker and self.runs.worker.is_alive():
                return None
            if fresh:
                new_id = _new_id()
                if new_id == run_id:
                    raise RuntimeError("Duplicate training run")
                population = _initial(new_id)
                self.previous = self.population, self.state
                self.population, self.state = population, _empty_state() | {"run_id": new_id}
                self.target = generations or BLOCK
            elif self.state["validated_generation"] < generation:
                # Retry missing validation without silently ignoring a requested count.
                if generations is not None:
                    return None
                self.target = generation
            elif generation == LIMIT:
                return None
            elif generations is not None and generation + generations > LIMIT:
                raise ValueError("Generation limit exceeded")
            else:
                self.target = generation + (generations or min(BLOCK, LIMIT - generation))
            self.cancelled.clear()
            self.status = "running"
            self.done = 0
            self.runs.worker = Thread(target=self._run, daemon=True)
            try:
                self.runs.worker.start()
            except RuntimeError:
                self._finish("failed")
                raise
            return generation

    def _finish(self, status):
        # Before the baseline commits, the on-disk checkpoint is still the old run.
        if self.previous is not None:
            self.population, self.state = self.previous
            self.previous = None
            self.target, self.done = self.generation, 0
        self.status, self.phase, self.live = status, None, None

    def _check_stop(self):
        if self.cancelled.is_set() or self.runs.closed:
            raise InterruptedError

    def _batch(self, phase, draws):
        cases = []
        seen = set()
        with self.runs.lock:
            self._check_stop()
            self.phase, self.done = phase, 0
            self.live = dict(phase=phase, generation=self.generation + int(phase == "training"),
                             draws=draws, cases=cases, complete=False)

        def progress(i, total, case):
            self._check_stop()
            _require(i == len(cases) + 1 and total == TOTAL)
            result = _verified_case(case)
            validate_cases([result], None, draws, complete=False, training=True)
            key = result["network"], result["seed"], result["draw_seed"]
            _require(key not in seen)
            seen.add(key)
            with self.runs.lock:
                cases.append(result)
                self.done = i

        openings = workers.run_population(self.runtime, self.population, draws, progress, self.cancelled)
        self._check_stop()
        _require(self.state["openings"] in (None, openings))
        scores, summary = score(cases, openings, draws)
        return scores, summary, openings

    def _archive(self, population, state):
        if state["before"] is None:
            return
        name = f"linked-training-{state.get('run_id', 0)}-g{len(state['history'])}.bin"
        archive = self.path.with_name(name)
        data = _snapshot(population, state)
        if archive.exists() or archive.is_symlink():
            # The previous attempt may have saved this backup but not the new baseline.
            if self.read(archive, len(data)) != data:
                raise OSError("Conflicting checkpoint archive")
            return
        with atomic_output(archive) as file:
            file.write(data)

    def _commit(self, population, **updates):
        with self.runs.lock:
            self._check_stop()
            key = str(self.live["generation"]) if self.phase == "training" else self.phase
            # Canonical order keeps snapshots independent of worker completion order.
            cases = sorted(self.live["cases"], key=lambda r: (r["network"], r["seed"], r["draw_seed"]))
            matrices = self.state.get("matrices", {}) | {key: cases}
            state = self.state | updates | {"matrices": matrices}
            if self.previous is not None:
                self._archive(*self.previous)
            save(self.path, population, state)
            self.previous = None
            self.live = self.phase = None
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
                self._finish(status)
