"""Independent, transactional PPO checkpoints. No writes to the genetic campaign."""

from contextlib import closing, contextmanager
from hashlib import sha256
import json
import math
import sqlite3

from . import act_worker, measurements
from .act_training import CAMPAIGN_HOSTS
from .training import act_policy, ppo
from .training.act_one import _require
from .training.storage import unique_fields
from tests.check_divine_catalog import BUILD
from tests.check_linked_build import ACT_PIN, CAMPAIGN_PIN

LIMIT = 2500
REPEATS = 2
GAMES = REPEATS * len(act_worker.TRAINING_POOL)
RETRIES = 3
INTERVAL = measurements.INTERVAL
METRICS = ("policy_loss", "value_loss", "entropy", "kl", "decisions")


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _spec(campaign=CAMPAIGN_PIN):
    return _json(dict(schema=1, learning=ppo.VERSION, policy=act_policy.MENU_VERSION, build=BUILD,
                      campaign=campaign, evaluation=ACT_PIN, reward="campaign-progress-v1",
                      maps=act_worker.TRAINING_POOL, repeats=REPEATS, retries=RETRIES,
                      interval=INTERVAL, holdouts=act_worker.HOLDOUTS, assessment_draw=measurements.DRAW))


def _specs():
    return tuple(_spec(host) for host in CAMPAIGN_HOSTS)


def _saved_spec(db, run, n):
    """Validate the active learner under the write transaction before updating it."""
    row = db.execute("SELECT spec FROM learners WHERE run=? AND n=? AND id=(SELECT max(id) FROM learners)",
                     (run, n)).fetchone()
    _require(row and row[0] in _specs(), "Stale PPO checkpoint")
    return row[0]


def schedule(run, n, retry):
    """A new action stream for every map, repeat and whole-batch retry."""
    _require(type(run) is int and 0 < run < 2**52 and type(n) is int and 1 <= n <= LIMIT
             and type(retry) is int and 0 <= retry <= RETRIES, "Invalid PPO schedule")
    offset = ((n - 1) * (1 + RETRIES) + retry) * GAMES
    # Keep the training draw stream separate from the fixed Act 1 evaluation.
    start = 1_000_000 + run % (2**32 - 1_000_000 - LIMIT * (1 + RETRIES) * GAMES)
    return [(seed, start + offset + i) for i, seed in enumerate(act_worker.TRAINING_POOL * REPEATS)]


def validate_batch(run, n, retry, cases):
    _require(len(cases) == GAMES, "Incomplete PPO batch")
    for case, (seed, draw) in zip(cases, schedule(run, n, retry), strict=True):
        act_worker.validate_case(case)
        _require("acts" in case and (case["seed"], case["draw"], case["network"]) == (seed, draw, 0),
                 "Mismatched PPO rollout")


def summary(n, retry, cases, metrics):
    """Results describe the frozen collector, before this update's optimizer step."""
    steps = sum(c["steps"] for c in cases)
    _require(isinstance(metrics, dict) and set(metrics) == set(METRICS)
             and all(type(x) in (int, float) and math.isfinite(x) for x in metrics.values())
             and type(metrics["decisions"]) is int and 0 < metrics["decisions"] <= steps,
             "Invalid PPO statistics")
    first = [c["acts"][0] for c in cases]
    return dict(update=n, games=len(cases), steps=steps, retries=retry,
                fitness=sum(c["fitness"] for c in cases) / (10 * len(cases)),
                floor=sum(len(a["route"]) for a in first) / len(cases),
                bosses=sum(a["route"][-1]["point_type"] == "Boss" for a in first),
                clears=sum(a["cleared"] for a in first), act3=sum(len(c["acts"]) >= 3 for c in cases),
                victories=sum(c["outcome"] == "victory" for c in cases), **metrics)


def _assessment(n, rows):
    result = measurements._summary(dict(generation=n, network=0), rows)
    return dict(result, update=n)


def _digest(run, n, spec, data, payload):
    return sha256(_json([run, n, spec]).encode() + data.encode() + payload).digest()


class Checkpoints:
    """One resumable learner per run, full case evidence and periodic frozen actors."""

    def __init__(self, directory):
        self.path = directory / "ppo-training.sqlite3"

    def _connect(self):
        _require(not self.path.is_symlink(), "Unexpected PPO database link")
        db = sqlite3.connect(self.path)
        db.execute("PRAGMA trusted_schema=OFF")
        return db

    def save(self, run, n, state, retry, cases, metrics):
        validate_batch(run, n, retry, cases)
        stats = summary(n, retry, cases, metrics)
        spec = _spec()
        raw = _json(dict(campaign=CAMPAIGN_PIN, retries=retry, cases=cases, metrics=metrics))
        payload = ppo.pack(state)
        actor = act_policy.pack(state.actor)
        fingerprint = sha256(actor).digest()
        frozen = actor if n % INTERVAL == 0 else None
        with closing(self._connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            db.execute("CREATE TABLE IF NOT EXISTS learners "
                       "(id INTEGER PRIMARY KEY, run INTEGER UNIQUE, n INTEGER, spec TEXT, state BLOB, digest BLOB)")
            db.execute("CREATE TABLE IF NOT EXISTS batches "
                       "(run INTEGER, n INTEGER, record TEXT, actor BLOB, fingerprint BLOB, digest BLOB, "
                       "assessment TEXT, assessment_digest BLOB, PRIMARY KEY(run,n))")
            data = (n, spec, payload, _digest(run, n, spec, "", payload), run)
            if n == 1:
                db.execute("INSERT INTO learners(n,spec,state,digest,run) VALUES (?,?,?,?,?)", data)
            else:
                previous = _saved_spec(db, run, n - 1)
                changed = db.execute("UPDATE learners SET n=?, spec=?, state=?, digest=? WHERE run=? AND n=? AND spec=?",
                                     (*data, n - 1, previous))
                _require(changed.rowcount == 1, "Stale PPO checkpoint")
            db.execute("INSERT INTO batches(run,n,record,actor,fingerprint,digest) VALUES (?,?,?,?,?,?)",
                       (run, n, raw, frozen, fingerprint, _digest(run, n, spec, raw, fingerprint)))
        return stats

    def assess(self, run, n, fingerprint, rows):
        _require(n % INTERVAL == 0, "Unexpected PPO assessment")
        stats = _assessment(n, rows)
        raw = _json(rows)
        with closing(self._connect()) as db, db:
            # A stopped evaluation can finish under the unchanged Act 1 host after an upgrade.
            db.execute("BEGIN IMMEDIATE")
            spec = _saved_spec(db, run, n)
            changed = db.execute("UPDATE batches SET assessment=?, assessment_digest=? "
                                 "WHERE run=? AND n=? AND fingerprint=? AND assessment IS NULL",
                                 (raw, _digest(run, n, spec, raw, fingerprint), run, n, fingerprint))
            _require(changed.rowcount == 1, "Stale PPO assessment")
        return stats

    def load(self):
        if not self.path.exists() and not self.path.is_symlink():
            return 0, None, [], []
        with self._snapshot() as (_, learner):
            return learner

    def load_actor(self, run_id=None, update=None):
        """Freeze one exact actor from the active run without opening the store for writing."""
        _require((run_id is None or type(run_id) is int and 0 < run_id < 2**52)
                 and (update is None or type(update) is int and 1 <= update <= LIMIT),
                 "Invalid PPO selection")
        with self._snapshot() as (db, learner):
            run, state, history, assessments = learner
            _require(run_id is None or run_id == run, "PPO run changed. Refresh Live Play.")
            n = len(history) if update is None else update
            if n == len(history):
                actor = state.actor
            else:
                _require(any(row["update"] == n for row in assessments), "PPO update is not retained")
                # The same read transaction verified this blob against its original batch.
                raw, = db.execute("SELECT actor FROM batches WHERE run=? AND n=?", (run, n)).fetchone()
                actor = act_policy.unpack(raw)
            _require(type(actor) is act_policy.MenuPolicy, "Unexpected PPO actor")
            for weights in actor._parameters():
                weights.flags.writeable = False
            return run, n, actor

    @contextmanager
    def _snapshot(self):
        _require(self.path.is_file() and not self.path.is_symlink(), "Missing or linked PPO checkpoint")
        with closing(sqlite3.connect(self.path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
            db.execute("PRAGMA trusted_schema=OFF")
            db.execute("BEGIN")
            row = db.execute("SELECT run,n,spec,state,digest FROM learners ORDER BY id DESC LIMIT 1").fetchone()
            _require(row is not None, "Missing PPO state")
            run, last, spec, payload, digest = row
            schedule(run, last, 0)
            specs = _specs()
            _require(spec in specs and digest == _digest(run, last, spec, "", payload), "Invalid PPO state")
            state = ppo.unpack(payload)
            history, assessments = [], []
            records = db.execute("SELECT n,record,actor,fingerprint,digest,assessment,assessment_digest "
                                 "FROM batches WHERE run=? ORDER BY n", (run,))
            # The original host (index zero) is the sole format without a host marker.
            previous = 0
            for n, raw, frozen, fingerprint, checksum, report, check in records:
                record = json.loads(raw, object_pairs_hook=unique_fields)
                _require(isinstance(record, dict) and ("campaign" not in record or
                         record["campaign"] in CAMPAIGN_HOSTS[1:]), "Unknown PPO campaign host")
                index = CAMPAIGN_HOSTS.index(record["campaign"], 1) if "campaign" in record else 0
                _require(index >= previous, "PPO campaign host went backwards")
                previous = index
                batch_spec = specs[index]
                _require(n == len(history) + 1 and checksum == _digest(run, n, batch_spec, raw, fingerprint)
                         and (frozen is not None) == (n % INTERVAL == 0)
                         and (frozen is None or sha256(frozen).digest() == fingerprint),
                         "Invalid PPO history")
                cases, retry = record["cases"], record["retries"]
                validate_batch(run, n, retry, cases)
                history.append(summary(n, retry, cases, record["metrics"]))
                if n == last:
                    _require(batch_spec == spec and sha256(act_policy.pack(state.actor)).digest() == fingerprint,
                             "Changed PPO actor or host")
                if report is not None:
                    _require(frozen is not None and check == _digest(run, n, batch_spec, report, fingerprint),
                             "Invalid PPO assessment")
                    assessments.append(_assessment(n, json.loads(report, object_pairs_hook=unique_fields)))
                else:
                    _require(check is None and (n == last or frozen is None), "Missing PPO assessment")
            _require(len(history) == last, "Incomplete PPO history")
            yield db, (run, state, history, assessments)
