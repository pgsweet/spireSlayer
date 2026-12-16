"""Opt-in frozen simulator benchmark. HTTP never supplies worker paths or options."""

import json
import logging
import re
import time
from threading import Event, Thread

from .training.linked_policy import CARDS, VERSION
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
    seen = set()
    _check(isinstance(run["cases"], list))
    for case in run["cases"]:
        _check(isinstance(case, dict) and set(case) == {
            "network", "seed", "draw_seed", "steps", "targeted_plays", "card_taken",
            "enemy_points", "first_won", "second_won", "hp"})
        _check(all(type(case[k]) is int for k in (
            "network", "draw_seed", "steps", "targeted_plays", "enemy_points")))
        cell = (case["network"], case["seed"], case["draw_seed"])
        _check(cell[0] in NETWORKS and cell[1] in SEEDS and cell[2] in DRAWS and cell not in seen)
        seen.add(cell)
        _check(0 <= case["targeted_plays"] <= case["steps"] <= 170
               and case["card_taken"] in (None, *CARDS) and type(case["first_won"]) is bool)
        first, second, hp = case["first_won"], case["second_won"], case["hp"]
        _check(isinstance(hp, list) and len(hp) == 1 + first
               and all(type(n) is int and 0 <= n <= 80 for n in hp)
               and (hp[0] > 0) == first and 0 <= case["enemy_points"] <= (4 if first else 3))
        if first:
            _check(type(second) is bool and (hp[1] > 0) == second)
        else:
            _check(second is None and case["card_taken"] is None)

    hashes = run["opening_sha256"]
    if run["status"] == "completed":
        _check(len(seen) == config()["target"] and isinstance(hashes, dict)
               and set(hashes) == set(SEEDS) and all(isinstance(v, str) and re.fullmatch(
                   "[a-f0-9]{64}", v) for v in hashes.values()))
    else:
        _check(hashes is None)


def _compact(case):
    keys = ("network", "seed", "draw_seed", "steps", "targeted_plays", "card_taken",
            "enemy_points", "first_won", "second_won")
    return {k: case[k] for k in keys} | {"hp": [f["hp"] for f in case["fights"]]}


class Benchmarks:
    """Share the dashboard's single job slot, lock and history directory."""

    def __init__(self, runs, root, read):
        self.runs = runs
        self.root = root
        self.cancelled = Event()
        self.records = {}
        self.last_id = 0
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

    def view(self, number=None):
        with self.runs.lock:
            ids = sorted(self.records, reverse=True)
            selected = number if number is not None else (ids[0] if ids else None)
            run = self.records.get(selected)
            if number is not None and run is None:
                return None
            if run and run["status"] == "running":
                run = run | {"elapsed": time.monotonic() - self.started}
            active = next((i for i in ids if self.records[i]["status"] == "running"), None)
            return dict(config=config(), ids=ids, run=run, active=active,
                        cancelling=bool(active and self.cancelled.is_set()),
                        busy=bool(self.runs.worker and self.runs.worker.is_alive()))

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
            publish(cases=[*run["cases"], _compact(case)])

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
