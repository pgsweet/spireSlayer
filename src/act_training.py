"""Neow-to-boss evolution. No partial trials, strategic features or live inputs."""

from contextlib import closing
from hashlib import sha256
import json
import logging
import secrets
import sqlite3
from threading import Event, Thread

import numpy as np

from . import act_worker
from .training import act_genetics, act_policy
from .training.evolution import _rank
from .training.storage import unique_fields
from tests.check_divine_catalog import BUILD
from tests.check_linked_build import ACT_PIN, CAMPAIGN_PIN
from tests.linked_diagnostic import SEEDS

LOG = logging.getLogger(__name__)
SIZE = act_worker.NETWORKS
TOTAL = SIZE * len(SEEDS)
LIMIT = 1000
MAX_RETRIES = 3
SPEC = dict(schema=3, host=ACT_PIN, policy=act_policy.VERSION, inputs=act_policy.INPUTS, actions=act_policy.ACTIONS,
            build=BUILD, seeds=list(SEEDS), networks=SIZE, genetics="adaptive-v1", reward="progress-v1", draw_start=20000)
# Sequential card choices changed the host and policy, not the weights or scoring.
SCHEMA_2_SPEC = dict(SPEC, schema=2, host="95C949B9ED2BC2DA630F1A3C9AD08A6587CCD614992A528669014AA485FE7848",
                     policy=1)
# Identical schema, policy and scoring before suppressing the Demon Form scene node.
PRE_FORM_SPEC = dict(SPEC, host="0F8B88CF664BACE0129A3DB215C75AE842197B9EBF21B803BCD0FAD19211F9CD")
PRE_GREED_SPEC = dict(SPEC, host="E4DBA218CAABC628E02FDC113B5FF5279015D26F83469A4841D61F0CAE7C9CDC")
PRE_BOULDER_SPEC = dict(SPEC, host="FED5208F49A77161321379574B591E436AE2D96B4FE2C3D0248B4A1DAFC2C5CA")
PRE_TOOLBOX_SPEC = dict(SPEC, host="82DAECC3F0EA862562866667E53E64B3C806E659ED547C984535DF4B6658A684")
PRE_HOLDOUT_SPEC = dict(SPEC, host="C5DE6850737048F35DFBCC8B29F675D697B9C87715137BFFA8F13085F0CD5A23")
PRE_POOL_SPEC = dict(SPEC, host="65196238E706158561794A74407FE2E2B832C073EC82EF07B6DDAFF0396695BB")
POOL_SPEC = dict(SPEC, schema=4, seeds=list(act_worker.TRAINING_POOL), schedule="shuffle-pairs-v1")
CAMPAIGN_SPEC = dict(POOL_SPEC, schema=6, host=CAMPAIGN_PIN, reward="campaign-progress-v1")
PRE_AMALGAMATOR_SPEC = dict(CAMPAIGN_SPEC, host="1A926EE592FE04D37BD04B982FBFA74DFCA13E01DAB93C5DEFAFEB58F8A85540")
PRE_SIX_SPEC = dict(CAMPAIGN_SPEC, schema=5, host="5418F3EA5503D1B464D2F07C97061F3E358A1DEC5DE1C749551852180D2BEBD0")
PRE_EVENT_SPEC = dict(PRE_SIX_SPEC, host="F8E4B83490DE0EC7F290DAE83416EE7D03C7CD2D244233E16676BBFAA20D260B")
LEGACY_SPEC = dict(schema=1, host="04191F0176B49402710DA87184012108D2DAC8AE8DFA0A75515E38B2E39890B8",
                   policy=1, inputs=act_policy.INPUTS, actions=act_policy.ACTIONS, build=BUILD, seeds=list(SEEDS),
                   networks=SIZE, genetics=dict(elites=3, parents=6, mutation_rate=0.05, mutation_strength=0.02),
                   draw_start=20000)


def _require(valid):
    if not valid:
        raise ValueError("Invalid Act 1 training result")


def _validate(case, draw, *, legacy=False):
    act_worker.validate_case(case, legacy=legacy)
    _require(case["draw"] == draw)


def _rng(run_id, generation):
    return np.random.default_rng([run_id, generation])


def seed_pair(run_id, generation):
    # Independent of policy sampling and breeding. Restarting cannot reroll a pair.
    block, offset = divmod(generation - 1, len(act_worker.TRAINING_POOL) // 2)
    prefix = f"shuffle-pairs-v1:{run_id}:{block}:".encode()
    order = sorted(act_worker.TRAINING_POOL, key=lambda s: sha256(prefix + s.encode()).digest())
    return tuple(order[2 * offset:2 * offset + 2])


def evaluate(run_id, generation, cases, *, legacy=False, seeds=SEEDS):
    """The isolated pilot verifies deaths and boss evidence; require a complete common matrix."""
    _require(isinstance(cases, list) and len(cases) == TOTAL)
    base = SPEC["draw_start"] + generation
    draw = cases[0]["draw"] if isinstance(cases[0], dict) and "acts" in cases[0] else base
    _require(draw in range(base, base + (MAX_RETRIES + 1) * LIMIT, LIMIT))
    groups = [{} for _ in range(SIZE)]
    for case in cases:
        _validate(case, draw, legacy=legacy)
        row = groups[case["network"]]
        _require(case["seed"] in seeds and case["seed"] not in row)
        row[case["seed"]] = case
    _require(len({"acts" in c for c in cases}) == 1)
    scores = [(sum(c.get("clears", int(c["outcome"] == "boss_clear")) for c in row.values()),
               sum(c["points" if legacy else "fitness"] for c in row.values())) for row in groups]
    # Use exactly the same permutation as breeding, without consuming its RNG.
    best = int(_rank(scores, _rng(run_id, generation))[0])
    trials = [groups[best][seed] for seed in seeds]
    winner = dict(generation=generation, network=best, clears=scores[best][0],
                  points=sum(c["points"] for c in trials), furthest=max(len(c["route"]) for c in trials), cases=trials)
    if not legacy:
        if "acts" in trials[0]:
            winner["retries"] = (draw - base) // LIMIT
            winner["reached"] = [sum(len(c["acts"]) >= a for c in cases) for a in (2, 3)]
            winner["victories"] = sum(c["outcome"] == "victory" for c in cases)
        def depth(case):
            return sum(len(a["route"]) for a in case.get("acts", [case]))
        rows = [depth(c) for c in cases]
        winner["furthest"] = max(map(depth, trials))
        winner.update(fitness=scores[best][1], max_fitness=max(s[1] for s in scores),
                      avg_fitness=sum(s[1] for s in scores) / SIZE,
                      avg_row=sum(rows) / TOTAL, max_row=max(rows), survival=sum(r > 1 for r in rows) / TOTAL)
    return scores, winner


def _history_row(winner):
    # The inspector fetches full cases by generation. Don't resend every deck on each poll.
    if "cases" not in winner:
        return winner
    columns = ("network", "seed", "draw", "outcome", "hp", "max_hp", "fights",
               "points", "elites", "damage_bonus", "fitness", "clears")
    cases = []
    for trial in winner["cases"]:
        summary = {k: trial[k] for k in columns if k in trial}
        summary["route"] = trial["route"][-1:]
        if "acts" in trial:
            summary["act_count"] = len(trial["acts"])
            summary["depth"] = sum(len(a["route"]) for a in trial["acts"])
        cases.append(summary)
    return dict(winner, cases=cases)


def _metrics(history, winner, diversity):
    # Only compare generations ranked under the same objective.
    scored = [h for h in history if "fitness" in h and
              ("acts" in h["cases"][0]) == ("acts" in winner["cases"][0])]
    temperature, stagnant = act_genetics.schedule([*scored, winner], start=len(history) - len(scored) + 1)
    if history and not scored:
        origin = "legacy elite" if winner["network"] < 3 else "legacy mutation"
    else:
        origin = act_genetics.origin(winner["generation"], winner["network"])
    winner.update(temperature=round(temperature, 6), stagnation=stagnant, origin=origin, diversity=diversity)


def is_campaign_spec(spec):
    versions = CAMPAIGN_SPEC, PRE_AMALGAMATOR_SPEC, PRE_SIX_SPEC, PRE_EVENT_SPEC
    return any(spec == _json(version) for version in versions)


def is_modern_spec(spec):
    versions = (SPEC, POOL_SPEC, PRE_POOL_SPEC, PRE_HOLDOUT_SPEC, PRE_TOOLBOX_SPEC, PRE_BOULDER_SPEC,
                PRE_GREED_SPEC, PRE_FORM_SPEC, SCHEMA_2_SPEC)
    return is_campaign_spec(spec) or any(spec == _json(version) for version in versions)


def _json(value):
    return json.dumps(value, allow_nan=False, sort_keys=True, separators=(",", ":"))


class CheckpointFailure(RuntimeError):
    """A completed matrix could not be committed."""


class Checkpoints:
    """Commit the winning parent, all trial summaries and resumable children together."""

    def __init__(self, directory):
        self.path = directory / "act-training.sqlite3"

    def _connect(self):
        if self.path.is_symlink():
            raise ValueError("Unexpected Act 1 database link")
        db = sqlite3.connect(self.path)
        db.execute("PRAGMA trusted_schema=OFF")
        return db

    def save(self, run_id, generation, cases, parent, children, *, diversity, seeds=None):
        _require(len(children) == SIZE)
        record = dict(cases=cases, diversity=diversity)
        if seeds is not None:
            _require(seeds == seed_pair(run_id, generation))
            record["seeds"] = list(seeds)
        raw = _json(record)
        champion = act_worker.pack_policy(parent)
        checksum = sha256(raw.encode() + champion).digest()
        with closing(self._connect()) as db, db:
            db.execute("CREATE TABLE IF NOT EXISTS champions (run INTEGER, gen INTEGER, cases TEXT, "
                       "model BLOB, digest BLOB, PRIMARY KEY(run,gen))")
            db.execute("CREATE TABLE IF NOT EXISTS active (id INTEGER PRIMARY KEY, run INTEGER, "
                       "gen INTEGER, spec TEXT)")
            db.execute("CREATE TABLE IF NOT EXISTS population (slot INTEGER PRIMARY KEY, "
                       "model BLOB, digest BLOB)")
            db.execute("INSERT INTO champions VALUES (?,?,?,?,?)",
                       (run_id, generation, raw, champion, checksum))
            spec = POOL_SPEC if seeds is not None else SPEC
            if "acts" in cases[0]:
                _require(seeds is not None)
                spec = CAMPAIGN_SPEC
            db.execute("INSERT OR REPLACE INTO active VALUES (1,?,?,?)", (run_id, generation, _json(spec)))
            for i, child in enumerate(children):
                model = act_worker.pack_policy(child)
                db.execute("INSERT OR REPLACE INTO population VALUES (?,?,?)", (i, model, sha256(model).digest()))

    def load(self):
        if not self.path.exists():
            return 0, [], None, []
        with closing(self._connect()) as db:
            current = db.execute("SELECT run,gen,spec FROM active WHERE id=1").fetchone()
            if current is None:
                return 0, [], None, []
            run_id, gen, spec = current
            modern_spec = is_modern_spec(spec)
            _require((modern_spec or spec == _json(LEGACY_SPEC)) and 0 < run_id < 2**52 and 1 <= gen <= LIMIT)
            batches, history = [], []
            modern = False
            rotating = False
            campaign = False
            for n, raw, champion, digest in db.execute(
                    "SELECT gen,cases,model,digest FROM champions WHERE run=? ORDER BY gen", (run_id,)):
                _require(n == len(batches) + 1 and sha256(raw.encode() + champion).digest() == digest)
                act_worker.unpack_policy(champion)
                record = json.loads(raw, object_pairs_hook=unique_fields)
                legacy = isinstance(record, list)
                _require(not (modern and legacy))
                seeds = SEEDS
                if not legacy:
                    modern = True
                    _require(isinstance(record, dict))
                    if "seeds" in record:
                        rotating = True
                        seeds = seed_pair(run_id, n)
                        _require(record.pop("seeds") == list(seeds))
                    else:
                        _require(not rotating)
                    _require(isinstance(record, dict) and set(record) == {"cases", "diversity"}
                             and type(record["diversity"]) in (int, float) and 0 <= record["diversity"] <= 1)
                cases = record if legacy else record["cases"]
                _, winner = evaluate(run_id, n, cases, legacy=legacy, seeds=seeds)
                _require(not campaign or "acts" in cases[0])
                campaign = "acts" in cases[0]
                if not legacy:
                    _metrics(history, winner, record["diversity"])
                batches.append(cases)
                history.append(winner)
            _require(modern == modern_spec)
            _require(campaign == is_campaign_spec(spec))
            _require(rotating == (campaign or spec == _json(POOL_SPEC)))
            _require(len(batches) == gen)
            population = []
            for i, data, digest in db.execute("SELECT slot,model,digest FROM population ORDER BY slot"):
                _require(i == len(population) and sha256(data).digest() == digest)
                population.append(act_worker.unpack_policy(data))
            _require(len(population) == SIZE)
            return run_id, batches, population, history


class ActTraining:
    """One job slot shared with frozen, synthetic and two-room work."""

    def __init__(self, runs, runtime):
        self.runs = runs
        self.runtime = runtime
        self.store = Checkpoints(runs.directory)
        self.run_id, self.batches, self.population, self.history = self.store.load()
        self.target = self.generation
        self.status = "completed" if self.batches else "ready"
        self.error = None
        self.live = None
        self.previous = None
        self.cancelled = Event()
        self.retry = 0
        self.assessing = None
        self.measurements = []
        self.measurement_error = None
        from . import measurements
        self.interval = measurements.INTERVAL
        for n in range(self.interval, self.generation + 1, self.interval):
            try:
                report = measurements.read(self.runs.directory, self.run_id, n)
                if report is not None:
                    self._publish_measurement(report)
            except (OSError, sqlite3.Error, ValueError, TypeError, KeyError, OverflowError, RecursionError):
                self.measurement_error = f"Could not verify the generation {n} evaluation."
                LOG.warning("Ignoring an invalid measurement for generation %s", n, exc_info=True)

    def _publish_measurement(self, report):
        trials = SIZE * sum(len(row["cases"]) for row in self.history[:report["generation"]])
        self.measurements = [*self.measurements, dict(report, trials=trials)]

    def _assess(self):
        """Use a separate Act 1 pool after commit. Scores never flow back into selection."""
        from . import measurements
        n = self.generation
        if (not n or n % self.interval or
                any(item["generation"] == n for item in self.measurements)):
            return
        self._check_stop()
        with self.runs.lock:
            self.assessing = n
        try:
            with act_worker.prepared(self.runtime[0]) as lanes:
                report = measurements.measure(lanes, self.runs.directory, self.run_id, n, self.cancelled)
            with self.runs.lock:
                self._publish_measurement(report)
                self.measurement_error = None
        except Exception:
            self._check_stop()
            LOG.exception("Independent evaluation failed for generation %s", n)
            with self.runs.lock:
                self.measurement_error = f"Generation {n} was saved but its evaluation failed."
        finally:
            with self.runs.lock:
                self.assessing = None

    @property
    def generation(self):
        return len(self.batches)

    def view(self, selection=None):
        detail = None
        if self.live is not None and selection is None and self.assessing is None:
            detail = dict(generation=self.generation + 1, complete=False, cases=self.live.copy())
        elif 0 < (n := selection or self.generation) <= self.generation:
            detail = dict(generation=n, complete=True, cases=self.batches[n - 1])
        upcoming = seed_pair(self.run_id, self.generation + 1)
        seeds = upcoming
        if detail and detail["complete"]:
            champion = self.history[detail["generation"] - 1]
            seeds = tuple(c["seed"] for c in champion["cases"]) if "cases" in champion else SEEDS
        return dict(run_id=self.run_id, status=self.status, generation=self.generation,
                    legacy=bool(self.history and "fitness" not in self.history[-1]),
                    target=self.target, limit=LIMIT, error=self.error, seeds=list(seeds), networks=SIZE,
                    pool_size=len(act_worker.TRAINING_POOL), upcoming=list(upcoming),
                    interval=self.interval, assessing=self.assessing, measurements=self.measurements,
                    measurement_error=self.measurement_error,
                    retry=self.retry,
                    cancelling=self.status == "running" and self.cancelled.is_set(),
                    done=len(self.live) if self.live is not None else TOTAL if self.generation else 0,
                    total=TOTAL, history=[_history_row(h) for h in self.history], detail=detail)

    def request(self, generation, run_id, *, generations=None, fresh=False, stop=False):
        _require(type(generation) is int and 0 <= generation <= LIMIT and type(run_id) is int
                 and 0 <= run_id < 2**52 and type(fresh) is bool)
        if not stop:
            _require(type(generations) is int and 1 <= generations <= LIMIT - (0 if fresh else generation))
        with self.runs.lock:
            if self.runs.closed or (generation, run_id) != (self.generation, self.run_id):
                return None
            if stop:
                if self.status != "running":
                    return None
                self.cancelled.set()
                return run_id
            if self.runs.worker and self.runs.worker.is_alive():
                return None
            if fresh:
                new_id = secrets.randbelow(2**52 - 1) + 1
                _require(new_id != self.run_id)
                self.previous = (self.run_id, self.population, self.batches, self.history,
                                 self.measurements, self.measurement_error)
                self.run_id, self.population, self.batches, self.history = new_id, None, [], []
                self.measurements, self.measurement_error = [], None
            elif not self.population:
                return None
            self.error = None
            self.cancelled.clear()
            self.status, self.target, self.live = "running", self.generation + generations, []
            self.runs.worker = Thread(target=self._run, daemon=True)
            try:
                self.runs.worker.start()
            except RuntimeError:
                self._finish("failed", "Could not start Act 1 training.")
                raise
            return self.run_id

    def _finish(self, status, error):
        if self.previous is not None:
            (self.run_id, self.population, self.batches, self.history,
             self.measurements, self.measurement_error) = self.previous
            self.previous = None
            self.target = self.generation
        self.live, self.status, self.error = None, status, error

    def _check_stop(self):
        if self.cancelled.is_set() or self.runs.closed:
            raise InterruptedError

    def _generation(self, runtime):
        n = self.generation + 1
        draw = SPEC["draw_start"] + n
        seeds = seed_pair(self.run_id, n)
        seen = set()

        def progress(index, total, case):
            self._check_stop()
            _validate(case, draw)
            _require(case["seed"] in seeds)
            key = case["network"], case["seed"]
            _require(key not in seen and index == len(seen) + 1 and total == TOTAL)
            seen.add(key)
            with self.runs.lock:
                self.live.append(case)

        parents = self.population
        if parents is None:
            parents = [act_policy.policy(self.run_id * SIZE + i) for i in range(SIZE)]
        # All parents must face the same pair and action stream. A failed batch
        # contributes no points; never reroll just the failing individual.
        for attempt in range(MAX_RETRIES + 1):
            self._check_stop()
            with self.runs.lock:
                self.retry = attempt
                self.live = []
            seen.clear()
            draw = SPEC["draw_start"] + n + attempt * LIMIT
            try:
                act_worker.run_population(runtime, parents, draw, progress, self.cancelled, seeds=seeds)
                break
            except act_worker.TrialFailure as exc:
                if attempt == MAX_RETRIES or not isinstance(runtime, act_worker._Lanes) or not runtime.campaign:
                    raise
                LOG.warning("Discarding incomplete campaign generation %s: %s", n, exc)
        self._check_stop()
        cases = sorted(self.live, key=lambda c: (c["network"], c["seed"]))
        scores, best = evaluate(self.run_id, n, cases, seeds=seeds)
        _metrics(self.history, best, act_genetics.diversity(parents))
        children = act_genetics.breed(parents, scores, rng=_rng(self.run_id, n), temperature=best["temperature"])
        with self.runs.lock:
            self._check_stop()
            try:
                self.store.save(self.run_id, n, cases, parents[best["network"]], children,
                                diversity=best["diversity"], seeds=seeds)
            except (sqlite3.Error, OSError, ValueError) as exc:
                raise CheckpointFailure from exc
            self.population, self.previous = children, None
            self.history = [*self.history, best]
            self.batches.append(cases)
            self.live = [] if n < self.target else None

    def _run(self):
        status, error = "completed", None
        try:
            # Build the separate pinned Act host only when explicitly requested.
            self._assess()  # A previous stop may have interrupted the last evaluation.
            with act_worker.prepared(self.runtime[0], campaign=True) as runtime:
                while self.generation < self.target:
                    self._check_stop()
                    self._generation(runtime)
                    self._assess()
        except Exception as exc:
            if self.cancelled.is_set() or self.runs.closed:
                status = "cancelled"
            else:
                LOG.exception("Act 1 job failed after generation %s", self.generation)
                status = "failed"
                n = self.generation + 1
                if isinstance(exc, act_worker.TrialFailure):
                    error = f"Generation {n} stopped during simulation ({exc})."
                elif isinstance(exc, CheckpointFailure):
                    error = f"Generation {n} finished but its checkpoint could not be saved."
                elif self.generation == self.target:
                    error = f"Generation {self.generation} was saved, but simulator shutdown failed."
                else:
                    error = f"Generation {n} stopped before saving. Check the local training log."
                error += " No incomplete generation was scored."
        finally:
            with self.runs.lock:
                self._finish(status, error)
