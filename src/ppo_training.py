"""On-policy Ironclad training with an independent learner and a frozen Act 1 panel."""

from contextlib import ExitStack
from hashlib import sha256
import logging
import secrets
import sqlite3
from threading import Event, Thread

from . import act_worker, holdout, measurements
from . import ppo_checkpoint as store
from .training import act_policy, ppo
from .training.act_one import _require


LOG = logging.getLogger(__name__)


class PPOTraining:
    def __init__(self, runs, runtime):
        self.runs = runs
        self.runtime = runtime
        self.cancelled = Event()
        self.store = store.Checkpoints(runs.directory)
        self.previous = self.error = self.phase = None
        self.done = self.total = self.retry = 0
        self.blocked = False
        try:
            self.run_id, self.state, self.history, self.assessments = self.store.load()
            self.status = "completed" if self.history else "ready"
        except (ValueError, KeyError, IndexError, TypeError, OSError, sqlite3.Error, OverflowError, RecursionError):
            # The independent campaign and simulator should remain accessible.
            LOG.exception("Cannot verify saved PPO learner")
            self.run_id, self.state, self.history, self.assessments = 0, None, [], []
            self.blocked, self.status = True, "failed"
            self.error = "Could not verify the PPO checkpoint. Training is disabled to preserve it."
        self.target = self.update

    @property
    def update(self):
        return len(self.history)

    def view(self):
        return dict(run_id=self.run_id, update=self.update, target=self.target, limit=store.LIMIT,
                    interval=store.INTERVAL, games_per_update=store.GAMES, status=self.status,
                    phase=self.phase, done=self.done, total=self.total, retry=self.retry,
                    cancelling=self.status == "running" and self.cancelled.is_set(), blocked=self.blocked,
                    error=self.error, history=self.history, assessments=self.assessments)

    def request(self, update, run_id, *, fresh=False, updates=None, stop=False):
        _require(type(update) is int and 0 <= update <= store.LIMIT and type(run_id) is int
                 and 0 <= run_id < 2**52 and type(fresh) is bool and type(stop) is bool,
                 "Invalid PPO request")
        if stop:
            _require(updates is None and not fresh, "Invalid PPO cancellation")
        else:
            finishing = not fresh and update == store.LIMIT
            remaining = store.LIMIT if fresh else store.LIMIT - update
            _require(type(updates) is int and (0 if finishing else 1) <= updates <= remaining,
                     "Invalid PPO update count")
        with self.runs.lock:
            if self.blocked or self.runs.closed or (update, run_id) != (self.update, self.run_id):
                return None
            if stop:
                if self.status != "running":
                    return None
                self.cancelled.set()
                return self.run_id
            if self.runs.worker and self.runs.worker.is_alive():
                return None
            if fresh:
                new_id = secrets.randbelow(2**52 - 1) + 1
                _require(new_id != self.run_id, "PPO run ID collision")
                self.previous = self.run_id, self.state, self.history, self.assessments
                self.run_id, self.state, self.history, self.assessments = new_id, None, [], []
            elif self.state is None or (updates == 0 and not self._due()):
                return None
            self.target = self.update + updates
            self.status, self.error = "running", None
            self.cancelled.clear()
            self.runs.worker = Thread(target=self._run, daemon=True)
            try:
                self.runs.worker.start()
            except RuntimeError:
                self._finish("failed", "Could not start PPO training.")
                raise
            return self.run_id

    def _finish(self, status, error):
        if self.previous is not None:
            self.run_id, self.state, self.history, self.assessments = self.previous
            self.previous = None
            self.target = self.update
        self.status, self.error, self.phase = status, error, None
        self.done = self.total = self.retry = 0

    def _check_stop(self):
        if self.cancelled.is_set() or self.runs.closed:
            raise InterruptedError

    def _batch(self, lanes):
        n = self.update + 1
        state = self.state
        if state is None:
            # Match slot zero in the 25-network comparison for a given run ID.
            state = ppo.initialize(act_policy.policy(self.run_id * 25, embeddings=True, shared_menu=True))

        def report(done, total, case):
            with self.runs.lock:
                self._check_stop()
                self.done = done

        for retry in range(store.RETRIES + 1):
            with self.runs.lock:
                self._check_stop()
                self.phase, self.done, self.total, self.retry = "rollout", 0, store.GAMES, retry
            try:
                schedule = store.schedule(self.run_id, n, retry)
                rows = act_worker.run_rollouts(lanes, state.actor, schedule, report, self.cancelled)
                break
            except act_worker.TrialFailure as exc:
                if retry == store.RETRIES:
                    raise
                LOG.warning("Discarding incomplete PPO batch %s: %s", n, exc)

        self._check_stop()
        cases = [case for case, _ in rows]
        store.validate_batch(self.run_id, n, retry, cases)
        trajectories = []
        for case, trajectory in rows:
            _require(0 < len(trajectory) <= case["steps"]
                     and sum(reward for _, _, reward in trajectory) == case["fitness"],
                     "PPO reward evidence did not match campaign")
            trajectories.append(trajectory)
        with self.runs.lock:
            self._check_stop()
            self.phase = "learning"
        learned, stats = ppo.update(state, trajectories, [self.run_id, n], self.cancelled)
        _require(stats["decisions"] == sum(map(len, trajectories)) and learned.step > state.step,
                 "Incomplete PPO update")
        with self.runs.lock:
            self._check_stop()
            row = self.store.save(self.run_id, n, learned, retry, cases, stats)
            self.state, self.previous = learned, None
            self.history = [*self.history, row]
            self.phase = None

    def _due(self):
        return self.update and self.update % store.INTERVAL == 0 and (
            not self.assessments or self.assessments[-1]["update"] < self.update)

    def _assess(self, lanes):
        # This phase starts only after saving. A stop leaves a resumable update.
        self._check_stop()
        weights = act_policy.pack(self.state.actor)
        fingerprint = sha256(weights)
        models = [(dict(generation=self.update, network=0), fingerprint.hexdigest(), weights)]
        rows = holdout.compare(lanes, models, measurements.DRAW, cancelled=self.cancelled)
        with self.runs.lock:
            self._check_stop()
            result = self.store.assess(self.run_id, self.update, fingerprint.digest(), rows)
            self.assessments = [*self.assessments, result]
            self.phase = None

    def _run(self):
        status, error = "completed", None
        try:
            with ExitStack() as pools:
                training = assessment = None
                while True:
                    self._check_stop()
                    if self._due():
                        with self.runs.lock:
                            self.phase, self.done, self.total, self.retry = "assessment", 0, len(act_worker.HOLDOUTS), 0
                        if assessment is None:
                            assessment = pools.enter_context(act_worker.prepared(self.runtime[0]))
                        self._assess(assessment)
                    if self.update == self.target:
                        break
                    if training is None:
                        training = pools.enter_context(act_worker.prepared(self.runtime[0], campaign=True))
                    self._batch(training)
        except Exception as exc:
            if self.cancelled.is_set() or self.runs.closed:
                status = "cancelled"
            else:
                status = "failed"
                LOG.exception("PPO training stopped after update %s", self.update)
                if self.phase == "assessment":
                    error = f"Update {self.update} saved. Its Act 1 assessment failed."
                elif isinstance(exc, act_worker.TrialFailure):
                    error = f"PPO update {self.update + 1} stopped during simulation ({exc}). No partial batch was used."
                elif self.update == self.target:
                    error = "PPO updates saved. Simulator shutdown failed."
                else:
                    error = f"PPO update {self.update + 1} stopped before saving. Check the local training log."
        finally:
            with self.runs.lock:
                self._finish(status, error)
