"""On-policy Ironclad training with independent frozen evaluation panels."""

from contextlib import ExitStack
from hashlib import sha256
import logging
import secrets
import sqlite3
from threading import Event, Thread

from . import act_worker, behavior_probe, holdout, measurements
from . import ppo_checkpoint as store
from .ppo_profile import Profile, record, timed
from .training import act_policy, counterfactual, ppo, ppo_inventory
from .training.act_one import _require


LOG = logging.getLogger(__name__)


class PPOTraining:
    def __init__(self, runs, runtime, *, cuda=False):
        self.runs = runs
        self.v8_backend = "cuda" if cuda else "numpy"
        self.runtime = runtime
        self.cancelled = Event()
        self.store = store.Checkpoints(runs.directory)
        self.previous = self.error = self.phase = None
        self.profile = None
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
        self._restore_options()

    def _restore_options(self):
        row = self.history[-1] if self.history else {}
        self.attention = self.state is not None and isinstance(self.state.actor, act_policy.AttentionPolicy)
        self.action = self.state is not None and isinstance(self.state.actor, act_policy.ActionPolicy)
        self.combat = self.state is not None and isinstance(self.state.actor, act_policy.CombatPolicy)
        self.context = self.state is not None and isinstance(self.state.actor, act_policy.ContextPolicy)
        self.extended = row.get("extended", False)
        self.relic_bonus = row.get("relic_bonus", False)
        self.mixed = row.get("mixed", False)
        self.v9 = row.get("v9", False)
        self.slow = row.get("slow", False)
        self.v10 = row.get("v10", False)
        self.weighted = row.get("weighted", False)
        self.focused = row.get("focused", False)
        self.tactical = row.get("tactical", False)
        self.coverage = row.get("coverage", False)
        self.forecast = row.get("forecast", False)
        self.boss_replay = row.get("boss_replay", False)
        self.balanced_replay = row.get("balanced_replay", False)
        self.source = row.get("source")
        self.parent_policy = (self.store.parent_policy(self.run_id, self.update, self.source)
                              if self.v10 and self.mixed else None)

    @property
    def update(self):
        return len(self.history)

    def view(self):
        baseline = next((dict(update=h["update"] - 1, probe=h["_baseline"])
                         for h in self.history if "_baseline" in h), None)
        return dict(run_id=self.run_id, update=self.update, target=self.target, limit=store.LIMIT,
                    performance=self.profile.view() if self.profile else None,
                    interval=store.INTERVAL, games_per_update=store.GAMES, status=self.status,
                    phase=self.phase, done=self.done, total=self.total, retry=self.retry,
                    cancelling=self.status == "running" and self.cancelled.is_set(), blocked=self.blocked,
                    extended=self.extended, relic_bonus=self.relic_bonus, attention=self.attention,
                    context=self.context, combat=self.combat, action=self.action,
                    turn=self.state is not None and self.state.turn is not None,
                    v8_backend=self.v8_backend, mixed=self.mixed, source=self.source, v9=self.v9,
                    slow=self.slow, v10=self.v10, weighted=self.weighted, focused=self.focused, tactical=self.tactical,
                    learning_rate=ppo.rate(v10=self.v10, v9=self.v9, slow=self.slow),
                    replay_targets_per_update=2 * counterfactual.V10_PER_AREA,
                    coverage=self.coverage, forecast=self.forecast, parent_policy=self.parent_policy,
                    coverage_targets_per_update=2 * counterfactual.COVERAGE_PER_AREA,
                    forecast_targets_per_update=2 * counterfactual.COVERAGE_PER_AREA,
                    boss_replay=self.boss_replay,
                    boss_replay_targets_per_update=2 * counterfactual.BOSS_REPLAY_PER_AREA,
                    balanced_replay=self.balanced_replay,
                    balanced_replay_targets_per_update=2 * counterfactual.BALANCED_REPLAY_PER_AREA,
                    tactical_targets_per_update=2 * counterfactual.TACTICAL_PER_AREA,
                    baseline_probe=baseline, campaign_interval=store.CAMPAIGN_INTERVAL,
                    generalization_interval=store.CAMPAIGN_INTERVAL,
                    generalization=[a["generalization"] for a in self.assessments if "generalization" in a],
                    error=self.error, history=[{k: v for k, v in row.items() if not k.startswith("_")}
                                               for row in self.history],
                    assessments=[{k: v for k, v in row.items() if not k.startswith("_")}
                                 for row in self.assessments],
                    campaign_assessments=[a["campaign"] for a in self.assessments if "campaign" in a])

    def stats(self, window):
        """Read a stable saved prefix. Never aggregate large tables under the learner lock."""
        with self.runs.lock:
            if self.blocked or not self.history:
                return None
            # Both lists are replaced, never extended in place, on save or rollback.
            run, history, assessments = self.run_id, self.history, self.assessments
        latest = history[-1]
        fields = ("context", "combat", "action")
        start = next((r["update"] for r in reversed(history)
                      if any(bool(r.get(k)) != bool(latest.get(k)) for k in fields)), 0)
        if window == "evaluation":
            panel = next((a for a in reversed(assessments) if a["update"] > start and "_inventory" in a), None)
            if panel is None:
                return None
            return dict(panel["_inventory"], run_id=run, update=panel["update"], invalid=panel["campaign"]["invalid"])
        width = {"25": 25, "100": 100, "all": len(history)}[window]
        rows = history[max(start, len(history) - width):]
        report = ppo_inventory.combine([r["_inventory"] for r in rows])
        return dict(report, run_id=run, update=latest["update"], first=rows[0]["update"])

    def request(self, update, run_id, *, fresh=False, updates=None, stop=False, extended=None, relic_bonus=None,
                attention=None, context=None, combat=None, action=None, mixed=None, warm=None,
                v9=None, from_update=None, slow=None, v10=None, weighted=None, focused=None, tactical=None,
                coverage=None, forecast=None, boss_replay=None, balanced_replay=None, from_parent=None):
        _require(mixed is None or (mixed is True and fresh and not stop and action is True
                                   and extended is True and relic_bonus is False),
                 "Mixed training requires a new expanded action policy without a relic bonus")
        _require(warm is None or (warm is True and mixed is True), "Warm start requires a new mixed run")
        _require(from_parent is None or (from_parent is True and warm is True and (coverage is True or forecast is True)
                                         and from_update is None), "Previous policy requires a Coverage or Forecast warm start")
        _require(boss_replay is balanced_replay is None or warm is True, "Boss and Balanced replay require a warm start")
        v10_options = (v10, weighted, focused, tactical, coverage, forecast, boss_replay, balanced_replay)
        objectives = (slow, *v10_options)
        selected = sum(flag is not None for flag in (v9, *objectives))
        _require(selected <= 1 and (v9 is None or (type(v9) is bool and mixed is True and (v9 or warm)))
                 and all(flag is None or (flag is True and mixed is True) for flag in objectives),
                 "Learning objective selection requires a new mixed run")
        _require(from_update is None or (selected and warm and type(from_update) is int),
                 "Checkpoint selection requires a warm start and an explicit objective")
        _require(action is None or (action is True and not stop and combat is context is None
                                    and attention is not False), "Invalid V8 selection")
        _require(combat is None or (combat is True and not stop and context is None and attention is not False),
                 "Invalid V7 selection")
        _require(context is None or (context is True and not stop and attention is not False),
                 "Invalid V6 selection")
        _require(attention is None or (type(attention) is bool and fresh and not stop),
                 "The model can only be selected on a new PPO run")
        _require(type(update) is int and 0 <= update <= store.LIMIT and type(run_id) is int
                 and 0 <= run_id < 2**52 and type(fresh) is bool and type(stop) is bool,
                 "Invalid PPO request")
        if stop:
            _require(updates is None and not fresh and extended is relic_bonus is None, "Invalid PPO cancellation")
        else:
            _require((extended is None and relic_bonus is None) or
                     (type(extended) is type(relic_bonus) is bool and (extended or not relic_bonus)),
                     "Invalid PPO settings")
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
            if self.mixed and not fresh:
                _require(extended is not False and relic_bonus is not True,
                         "Cannot change mixed training settings on resume")
            if warm:
                _require(not (boss_replay or balanced_replay) or (self.mixed and self.v10),
                         "Boss and Balanced replay require a mixed V10 policy")
                _require(self.state is not None and self.action and self.extended and (not self.mixed or selected)
                         and (not self.v10 or any(v10_options))
                         and self.update,
                         "Warm start requires a compatible expanded policy")
                if from_parent:
                    _require(self.parent_policy is not None, "No retained previous V10 policy")
                if from_update is not None:
                    _require(0 < from_update < update and self.history[from_update - 1].get("action")
                             and any(a["update"] == from_update for a in self.assessments),
                             "Expected an earlier retained action policy")
            if action and not fresh:
                _require(self.state is not None and type(self.state.actor) is act_policy.CombatPolicy and updates,
                         "Only a V7 learner can upgrade to V8")
            if combat and not fresh:
                _require(self.state is not None and type(self.state.actor) is act_policy.ContextPolicy and updates,
                         "Only a V6 learner can upgrade to V7")
            if context and not fresh:
                _require(self.state is not None and type(self.state.actor) is act_policy.AttentionPolicy and updates,
                         "Only a V5 learner can upgrade to V6")
            if fresh:
                new_id = secrets.randbelow(2**52 - 1) + 1
                _require(new_id != self.run_id, "PPO run ID collision")
                self.source = None
                if warm:
                    if from_parent:
                        self.source = dict(self.parent_policy, via_run_id=run_id, via_update=update)
                    elif from_update is None:
                        self.source = dict(run_id=run_id, update=update,
                                           actor_sha256=sha256(act_policy.pack(self.state.actor)).hexdigest())
                    else:
                        self.source = dict(run_id=run_id, update=from_update, parent_update=update)
                self.mixed = mixed is True
                self.v9 = v9 is True
                self.slow = slow is True
                self.weighted = weighted is True
                self.focused = focused is True
                self.tactical = tactical is True
                self.coverage = coverage is True
                self.forecast = forecast is True
                self.boss_replay = boss_replay is True
                self.balanced_replay = balanced_replay is True
                self.parent_policy = None
                self.v10 = any(v10_options)
                self.previous = self.run_id, self.state, self.history, self.assessments
                self.run_id, self.state, self.history, self.assessments = new_id, None, [], []
            elif self.state is None or (updates == 0 and not self._due()):
                return None
            if extended is not None:
                self.extended, self.relic_bonus = extended, relic_bonus
            elif fresh:
                self._restore_options()
            if fresh:
                self.action = action is True
                self.combat = combat is True or self.action
                self.context = context is True or self.combat
                self.attention = attention is True or self.context
            elif action:
                self.action = True
            elif combat:
                self.combat = True
            elif context:
                self.context = True
            self.target = self.update + updates
            self.profile = Profile(self.runs.directory, self.run_id, self.update, self.target,
                                   interval=store.INTERVAL, campaign_interval=store.CAMPAIGN_INTERVAL,
                                   extended=self.extended)
            self.status, self.error = "running", None
            self.cancelled.clear()
            self.runs.worker = Thread(target=self._run, daemon=True)
            try:
                self.runs.worker.start()
            except RuntimeError:
                self.profile = None
                self._finish("failed", "Could not start PPO training.")
                raise
            return self.run_id

    def _finish(self, status, error):
        if self.previous is not None:
            self.profile = None
            self.run_id, self.state, self.history, self.assessments = self.previous
            self.previous = None
            self.target = self.update
        self.status, self.error, self.phase = status, error, None
        self._restore_options()
        self.done = self.total = self.retry = 0

    def _check_stop(self):
        if self.cancelled.is_set() or self.runs.closed:
            raise InterruptedError

    def _check_environment(self, lanes):
        mixed = isinstance(lanes, act_worker._Lanes) and lanes.mixed
        _require(mixed == self.mixed, "Wrong campaign environment for this PPO checkpoint")

    def _batch(self, lanes):
        self._check_environment(lanes)
        n = self.update + 1
        state = self.state
        baseline = None
        if state is not None:
            if self.action and type(state.actor) is act_policy.CombatPolicy:
                baseline = behavior_probe.measure(state.actor)
                state = ppo.upgrade_action(state)
            elif self.combat and type(state.actor) is act_policy.ContextPolicy:
                state = ppo.upgrade_combat(state)
            elif self.context and type(state.actor) is act_policy.AttentionPolicy:
                state = ppo.upgrade(state)
        upgrading = state is not self.state
        if state is None and self.source is not None:
            # Transfer the policy once. Keep predictions, Adam moments and
            # optimizer steps tied to the environment they were learned in.
            actor = self.previous[1].actor
            if "via_run_id" in self.source:
                actor = self.store.load_parent(self.source)
            elif "parent_update" in self.source:
                # Verify the earlier actor outside the request lock. The first
                # save rechecks both the active update and the source fingerprint.
                _, _, actor = self.store.load_actor(self.source["run_id"], self.source["update"])
                with self.runs.lock:
                    self._check_stop()
                    self.source = dict(self.source, actor_sha256=sha256(act_policy.pack(actor)).hexdigest())
            state = ppo.initialize(actor)
        if state is None:
            # Match slot zero in the 25-network comparison for a given run ID.
            seed = self.run_id * 25
            actor = (act_policy.V10Policy(seed) if self.v10 else act_policy.ActionPolicy(seed) if self.action else
                     act_policy.CombatPolicy(seed) if self.combat else
                     act_policy.ContextPolicy(seed) if self.context else act_policy.AttentionPolicy(seed) if self.attention
                     else act_policy.policy(seed, embeddings=True, shared_menu=True))
            state = ppo.initialize(actor)
        if self.v10 and type(state.actor) is act_policy.ActionPolicy:
            state = ppo.upgrade_v10(state)
        _require(self.v10 == (type(state.actor) is act_policy.V10Policy), "Wrong policy for selected learner")
        if self.action and state.turn is None:
            state = ppo.upgrade_turn(state)

        def report(done, total, case):
            with self.runs.lock:
                self._check_stop()
                self.done = done

        curriculum = self.history if self.extended else None
        options = dict(history=curriculum, context=self.context, combat=self.combat, action=self.action)
        if self.mixed:
            options["mixed"] = True
        replay = {}
        if self.balanced_replay:
            replay = dict(pairs_per_area=counterfactual.BALANCED_REPLAY_PER_AREA,
                          pair_version=counterfactual.BALANCED_REPLAY)
        elif self.boss_replay:
            replay = dict(pairs_per_area=counterfactual.BOSS_REPLAY_PER_AREA, pair_version=counterfactual.BOSS_REPLAY)
        elif self.coverage or self.forecast:
            replay = dict(pairs_per_area=counterfactual.COVERAGE_PER_AREA, pair_version=counterfactual.COVERAGE)
        elif self.tactical:
            replay = dict(pairs_per_area=counterfactual.TACTICAL_PER_AREA, pair_version=counterfactual.TACTICAL)
        elif self.v10:
            replay = dict(pairs_per_area=counterfactual.V10_PER_AREA, pair_version=counterfactual.V10)
        for retry in range(store.RETRIES + 1):
            with self.runs.lock:
                self._check_stop()
                self.phase, self.done, self.total, self.retry = "rollout", 0, store.GAMES, retry
            try:
                schedule = store.schedule(self.run_id, n, retry, **options)
                reserves = ([store.schedule(self.run_id, n, i, **options)
                             for i in range(1, act_worker.PPO_RESERVES + 1)] if self.extended else ())
                rows = act_worker.run_rollouts(lanes, state.actor, schedule, report, self.cancelled,
                                               reserves=reserves, critic=state.critic, **replay)
                if self.extended:
                    depth = {draw: i for i, batch in enumerate([schedule, *reserves]) for _, draw in batch}
                    retry = max((depth[case["draw"]] for case, _ in rows), default=0)
                break
            except act_worker.TrialFailure as exc:
                if self.extended or retry == store.RETRIES:
                    raise
                LOG.warning("Discarding incomplete PPO batch %s: %s", n, exc)

        self._check_stop()
        cases = [case for case, _ in rows]
        store.validate_batch(self.run_id, n, retry, cases, **options)
        trajectories, pickups = [], 0
        for case, trajectory in rows:
            ready = isinstance(trajectory, ppo.Prepared)
            rewards = trajectory.rewards if ready else [row[2] for row in trajectory]
            _require(0 < len(trajectory) <= case["steps"] and sum(rewards) == case["fitness"],
                     "PPO reward evidence did not match campaign")
            if self.extended:
                pickups += len(trajectory.pickups if ready else ppo.relic_pickups(trajectory))
            trajectories.append(trajectory)
        # Both replay samplers retain Forecast's credit and metrics.
        forecast_credit = self.forecast or self.boss_replay or self.balanced_replay
        pairs = (counterfactual.counts(trajectories, weighted=self.weighted or self.focused,
                                       tactical=self.tactical, coverage=self.coverage or forecast_credit)
                 if self.v10 else None)
        with self.runs.lock:
            self._check_stop()
            self.phase = "learning"
        with timed("learning"):
            backend = self.v8_backend if self.action else "numpy"
            record("cuda", int(backend == "cuda"))
            learned, stats = ppo.update(state, trajectories, [self.run_id, n], self.cancelled,
                                        extended=self.extended, relic_bonus=self.relic_bonus, backend=backend,
                                        v9=self.v9, slow=self.slow, weighted=self.weighted,
                                        focused=self.focused, tactical=self.tactical, coverage=self.coverage, forecast=forecast_credit)
        _require(stats["decisions"] == sum(map(len, trajectories)) and learned.step > state.step,
                 "Incomplete PPO update")
        decisions = None
        if self.combat:
            from .training import decision_stats
            decisions = decision_stats.combine([t.diagnostics for t in trajectories])
        with self.runs.lock:
            self._check_stop()
            with timed("save"):
                row = self.store.save(self.run_id, n, learned, retry, cases, stats,
                                      history=curriculum, relic_bonus=self.relic_bonus, pickups=pickups,
                                      upgrade=upgrading, decisions=decisions, baseline=baseline,
                                      mixed=self.mixed, source=self.source, v9=self.v9,
                                      slow=self.slow, v10=self.v10, weighted=self.weighted,
                                      focused=self.focused, tactical=self.tactical, coverage=self.coverage, forecast=self.forecast,
                                      boss_replay=self.boss_replay, balanced_replay=self.balanced_replay, pairs=pairs)
            self.state, self.previous = learned, None
            self.history = [*self.history, row]
            self.phase = None

    def _due(self):
        return self.update and self.update % store.INTERVAL == 0 and (
            not self.assessments or self.assessments[-1]["update"] < self.update)

    def _campaign_due(self):
        return self.update % store.CAMPAIGN_INTERVAL == 0 and self.history[-1].get("extended", False)

    def _assess(self, lanes, campaign=None):
        # This phase starts only after saving. A stop leaves a resumable update.
        self._check_stop()
        if self._campaign_due():
            self._check_environment(campaign)
        weights = act_policy.pack(self.state.actor)
        fingerprint = sha256(weights)
        models = [(dict(generation=self.update, network=0), fingerprint.hexdigest(), weights)]
        with timed("act1"):
            rows = holdout.compare(lanes, models, measurements.DRAW, cancelled=self.cancelled)
        if self._campaign_due():
            with self.runs.lock:
                self._check_stop()
                panel = (act_worker.COMBAT_HOLDOUTS if isinstance(self.state.actor, act_policy.CombatPolicy)
                         else act_worker.PPO_HOLDOUTS)
                self.phase, self.done, self.total = "campaign_assessment", 0, len(panel)

            def report(done, total, case):
                with self.runs.lock:
                    self._check_stop()
                    self.done = done

            with timed("campaign"):
                full = act_worker.run_ppo_holdout(campaign, self.state.actor, store.CAMPAIGN_DRAW,
                                                  report, self.cancelled)
            rows = dict(act1=rows, campaign=full)
            if self.v10:
                panel = store.rotating_panel(self.update)
                with self.runs.lock:
                    self._check_stop()
                    self.phase, self.done, self.total = "generalization", 0, len(panel) * len(act_worker.MIXED_AREAS)
                with timed("generalization"):
                    rows["generalization"] = act_worker.run_generalization(
                        campaign, self.state.actor, panel, report, self.cancelled)
        if isinstance(self.state.actor, act_policy.ActionPolicy):
            with timed("probe"):
                rows = dict(results=rows, probe=behavior_probe.measure(self.state.actor))
        _require(act_policy.pack(self.state.actor) == weights, "PPO evaluation changed weights")
        with self.runs.lock:
            self._check_stop()
            with timed("save"):
                result = self.store.assess(self.run_id, self.update, fingerprint.digest(), rows)
            self.assessments = [*self.assessments, result]
            self.phase = None

    def _run(self):
        status, error = "completed", None
        profile = self.profile

        def prepare(campaign):
            with profile.measure("setup", self.update, campaign=campaign):
                if campaign and self.mixed:
                    return pools.enter_context(act_worker.prepared_mixed(self.runtime[0]))
                return pools.enter_context(act_worker.prepared(self.runtime[0], campaign=campaign))

        try:
            profile.resources.start()
            with ExitStack() as pools:
                training = assessment = None
                while True:
                    self._check_stop()
                    if self._due():
                        with self.runs.lock:
                            self.phase, self.done, self.total, self.retry = "assessment", 0, len(act_worker.HOLDOUTS), 0
                        if assessment is None:
                            assessment = prepare(False)
                        if self._campaign_due() and training is None:
                            training = prepare(True)
                        with profile.measure("evaluation", self.update, campaign=self._campaign_due()):
                            self._assess(assessment, training)
                    if self.update == self.target:
                        break
                    if training is None:
                        training = prepare(True)
                    with profile.measure("update", self.update + 1):
                        self._batch(training)
                        row = self.history[-1]
                        for key in ("games", "decisions", "steps", "replacements"):
                            record(key, row.get(key, 0))
        except Exception as exc:
            if self.cancelled.is_set() or self.runs.closed:
                status = "cancelled"
            else:
                status = "failed"
                LOG.exception("PPO training stopped after update %s", self.update)
                if self.phase in ("assessment", "campaign_assessment", "generalization"):
                    error = f"Update {self.update} saved. Its evaluation failed and will retry on resume."
                elif isinstance(exc, act_worker.TrialFailure):
                    error = f"PPO update {self.update + 1} stopped during simulation ({exc}). No partial batch was used."
                elif self.update == self.target:
                    error = "PPO updates saved. Simulator shutdown failed."
                else:
                    error = f"PPO update {self.update + 1} stopped before saving. Check the local training log."
        finally:
            profile.finish(status)
            with self.runs.lock:
                self._finish(status, error)
