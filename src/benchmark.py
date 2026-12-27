"""Opt-in frozen simulator benchmark. HTTP never supplies worker paths or options."""

import json
import logging
import re
import secrets
import time
from threading import Event, Thread

from .training.linked_policy import VERSION
from .training import champion_archive
from live import play
from .linked_cases import compact, validate_cases
from .linked_training import Training
from .act_training import ActTraining
from .ppo_training import PPOTraining
from . import campaign
from .training.storage import atomic_output, unique_fields
from .benchmark_worker import run_isolated
from tests.check_linked_population import BENCHMARK_DRAWS as DRAWS, BENCHMARK_NETWORKS as NETWORKS, MAX_WORKERS
from tests.linked_diagnostic import SEEDS


WORKERS = MAX_WORKERS
LOG = logging.getLogger(__name__)


def config():
    return dict(networks=NETWORKS, draws=DRAWS, seeds=list(SEEDS), workers=WORKERS,
                target=len(NETWORKS) * len(DRAWS) * len(SEEDS), policy_version=VERSION)


def _check(ok):
    if not ok:
        raise ValueError("Invalid benchmark snapshot")


def _validate(run, number):
    _check(isinstance(run, dict) and set(run) == {
        "id", "config", "status", "started", "elapsed", "cases", "opening_sha256"})
    _check(type(run["id"]) is int and run["id"] == number
           and json.dumps(run["config"], sort_keys=True) == json.dumps(config(), sort_keys=True))
    _check(run["status"] in ("running", "cancelled", "interrupted", "failed", "completed"))
    _check(all(type(run[k]) in (int, float) and 0 <= run[k] < 10**12 for k in ("started", "elapsed")))
    validate_cases(run["cases"], run["opening_sha256"], DRAWS, run["status"] == "completed")


class Benchmarks:
    """Share the dashboard's single job slot, lock and history directory."""

    def __init__(self, runs, root, read, *, ppo_cuda=False):
        self.runs = runs
        self.root = root
        self.cancelled = Event()
        self.records = {}
        self.last_id = 0
        self.training = Training(runs, root, read)
        self.act = ActTraining(runs, root)
        self.ppo = PPOTraining(runs, root, cuda=ppo_cuda)
        self.pilot = None
        self.launching = False
        self.play_error = None
        self.evaluation = None
        self.holdout = None
        path = runs.directory / "holdout.json"
        if path.is_file():
            from .holdout import leaderboard
            try:
                report = json.loads(read(path, 512 * 1024), object_pairs_hook=unique_fields)
                if report["run_id"] == self.act.run_id:
                    self.holdout = leaderboard(report, self.act.history)
            except (OSError, ValueError, TypeError, KeyError, RecursionError, OverflowError):
                LOG.warning("Ignoring invalid holdout report")
        for path in runs.directory.glob("benchmark-*.json"):
            match = re.fullmatch(r"benchmark-([1-9][0-9]{0,9})", path.stem)
            if not match:
                continue
            number = int(match[1])
            self.last_id = max(self.last_id, number)
            if len(self.records) >= 100:
                raise ValueError("Too many benchmark snapshots")
            try:
                run = json.loads(read(path, 512 * 1024), object_pairs_hook=unique_fields)
                _validate(run, number)
            except (ValueError, TypeError, RecursionError, FileNotFoundError):
                LOG.warning("Ignoring invalid benchmark snapshot %s", path.name)
                continue
            if run["status"] == "running":
                self._save(run | {"status": "interrupted"})
            else:
                self.records[number] = run

    def _save(self, run):
        _validate(run, run["id"])
        with atomic_output(self.runs.directory / f"benchmark-{run['id']}.json") as temp:
            temp.write(json.dumps(run, allow_nan=False, separators=(",", ":")).encode())
        self.records[run["id"]] = run

    def view(self, number=None, *, generation=None, act_generation=None):
        with self.runs.lock:
            ids = sorted(self.records, reverse=True)
            selected = number if number is not None else (ids[0] if ids else None)
            run = self.records.get(selected)
            if number is not None and run is None:
                return None
            if run and run["status"] == "running":
                run = run | {"elapsed": time.monotonic() - self.started}
            active = next((i for i in ids if self.records[i]["status"] == "running"), None)
            act = self.act.view(act_generation)
            top = [h["generation"] for h in champion_archive.top(self.act.history)]
            act["live_play"] = dict(top_generations=top, best_generation=top[0] if top else None,
                                    game_open=self._game_open(), launching=self.launching, error=self.play_error)
            return dict(config=config(), ids=ids, run=run, active=active, training=self.training.view(generation),
                        act=act, ppo=self.ppo.view(), evaluation=self.evaluation, holdout=self.holdout,
                        cancelling=bool(active and self.cancelled.is_set()),
                        busy=bool(self.runs.worker and self.runs.worker.is_alive()))

    def _game_open(self):
        if self.pilot and self.pilot.is_alive() and not self.launching:
            return True
        try:
            return play.game_open()
        except (ImportError, OSError):
            return False

    def launch_champion(self, run_id, generation=None, network=None, *, update=None):
        with self.runs.lock:
            if (self.runs.closed or self.launching or self._game_open()
                    or (self.runs.worker and self.runs.worker.is_alive())
                    or self.runs.directory.resolve() != play.ROOT / "runs/simulator-dashboard"):
                return False
            if update is not None:
                if (generation is not None or network is not None or self.ppo.blocked
                        or self.ppo.state is None or run_id != self.ppo.run_id):
                    return False
                if update != self.ppo.update and not any(a["update"] == update for a in self.ppo.assessments):
                    return False
                launch, selection = play.launch_ppo, (run_id, update)
            else:
                if (run_id != self.act.run_id
                        or not any((h["generation"], h["network"]) == (generation, network)
                                   for h in champion_archive.top(self.act.history))):
                    return False
                launch, selection = play.launch_selected, (run_id, generation, network)
            self.launching = True
            self.play_error = None
            # Keep the frozen game companion independent of training cancellation.
            self.pilot = Thread(target=self._play, args=(launch, selection), daemon=True)
            try:
                self.pilot.start()
            except RuntimeError:
                self.launching = False
                raise
            return True

    def _play(self, launch, selection):
        try:
            session = launch(*selection)
            with self.runs.lock:
                self.launching = False
            play.monitor(*session, plan_route=True)
        except Exception:
            LOG.exception("Live Play failed for selection %s", selection)
            with self.runs.lock:
                self.launching = False
                self.play_error = "Live Play failed. Check the game, installed mod and dashboard log."

    def test_champion(self, run_id, generation, fresh_draw):
        if (type(run_id) is not int or run_id <= 0 or type(generation) is not int
                or generation < 1 or type(fresh_draw) is not bool):
            raise ValueError("Invalid evaluation")
        with self.runs.lock:
            if (self.runs.closed or (self.runs.worker and self.runs.worker.is_alive())
                    or self.act.run_id != run_id or generation > self.act.generation):
                return None
            champion = self.act.history[generation - 1]
            if not champion.get("weights_saved", True):
                return None
            draw = secrets.randbelow(2**32) if fresh_draw else champion["cases"][0]["draw"]
            previous = self.evaluation
            self.evaluation = dict(run_id=run_id, generation=generation, network=champion["network"],
                                   seeds=[case["seed"] for case in champion["cases"]],
                                   draw=draw, status="running", results=[])
            self.runs.worker = Thread(target=self._evaluate, args=(self.evaluation,), daemon=True)
            try:
                self.runs.worker.start()
            except RuntimeError:
                self.evaluation = previous
                raise
            return generation

    def _evaluate(self, job):
        status = "failed"
        try:
            model, info = campaign.load_champion(self.runs.directory, job["generation"])
            _check((info["run_id"], info["network"]) == (job["run_id"], job["network"]))
            with campaign.prepared(self.root[0]) as runtime:
                for seed in job["seeds"]:
                    if self.runs.closed:
                        return
                    trial = campaign.evaluate(runtime, model, info, seed, job["draw"])
                    with self.runs.lock:
                        job = job | {"results": [*job["results"], trial]}
                        self.evaluation = job
            status = "completed"
        except Exception:
            LOG.exception("Frozen evaluation failed: generation %s draw %s", job["generation"], job["draw"])
        finally:
            with self.runs.lock:
                self.evaluation = job | {"status": status}

    def start(self):
        with self.runs.lock:
            if self.runs.closed:
                raise RuntimeError("Dashboard closed")
            if self.runs.worker and self.runs.worker.is_alive():
                return None
            if len(self.records) >= 100 or self.last_id >= 9_999_999_999:
                raise OSError("Benchmark history full")
            self.cancelled.clear()
            number = self.last_id + 1
            self.started = time.monotonic()
            run = dict(id=number, config=config(), started=time.time(), elapsed=0,
                       status="running", cases=[], opening_sha256=None)
            self._save(run)
            self.last_id = number
            self.runs.worker = Thread(target=self._run, args=(run,), daemon=True)
            try:
                self.runs.worker.start()
            except RuntimeError:
                self._save(run | {"status": "failed"})
                raise
            return number

    def cancel(self, number):
        with self.runs.lock:
            if self.records.get(number, {}).get("status") != "running":
                return None
            self.cancelled.set()
            return number

    def _run(self, run):
        def publish(**changes):
            nonlocal run
            with self.runs.lock:
                if self.runs.closed:
                    raise InterruptedError
                if self.cancelled.is_set() and changes.get("status") not in ("cancelled", "failed"):
                    raise InterruptedError
                updated = run | changes | {"elapsed": time.monotonic() - self.started}
                self._save(updated)
                run = updated

        def progress(index, total, case):
            _check(index == len(run["cases"]) + 1 and total == run["config"]["target"])
            publish(cases=[*run["cases"], compact(case)])

        try:
            hashes = run_isolated(self.root, config(), progress, self.cancelled)
            publish(status="completed", opening_sha256=hashes)
            return
        except Exception:
            if self.runs.closed:
                return
            if not self.cancelled.is_set():
                LOG.exception("Simulator benchmark %d failed", run["id"])
        status = "cancelled" if self.cancelled.is_set() else "failed"
        try:
            publish(status=status)
        except OSError:
            LOG.exception("Cannot persist benchmark status")
            with self.runs.lock:
                self.records[run["id"]] = run | {"status": "failed"}
