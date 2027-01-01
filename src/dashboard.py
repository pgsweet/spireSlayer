"""Loopback dashboard. Synthetic training and opt-in benchmarks start only on POST."""

import argparse
from contextlib import nullcontext
import gzip
import json
import logging
import os
import re
import socket
import subprocess
import time
from urllib.parse import parse_qsl
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock, Thread

from .training.evolution_smoke import model_config, run_experiment
from .training.storage import atomic_output, unique_fields


WEB = Path(__file__).resolve().with_name("web")
DIRECTORY = WEB.parent.parent / "runs" / "dashboard"
ASSETS = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/app.js": ("app.js", "text/javascript; charset=utf-8"),
    "/benchmark.js": ("benchmark.js", "text/javascript; charset=utf-8"),
    "/benchmark.css": ("benchmark.css", "text/css; charset=utf-8"),
    "/style.css": ("style.css", "text/css; charset=utf-8"),
    "/icons.svg": ("icons.svg", "image/svg+xml"),
    "/inter.woff2": ("inter.woff2", "font/woff2"),
}
MAX_RUNS = 100
MAX_REQUEST = 1024
MAX_SNAPSHOT = 512 * 1024
SUMMARY = ("id", "seed", "target", "started", "status", "elapsed", "completed", "rate")
LOG = logging.getLogger(__name__)


def _phone_access():
    """Pin the local node's MagicDNS name and owner at startup, never from HTTP."""
    try:
        status = json.loads(subprocess.check_output(
            ["tailscale", "status", "--json"], timeout=10))
        node = status["Self"]
        name = node["DNSName"].rstrip(".").lower()
        login = status["User"][str(node["UserID"])]["LoginName"]
        if (status["BackendState"] == "Running" and status["CurrentTailnet"]["MagicDNSEnabled"]
                and re.fullmatch(r"[a-z0-9-]+[.][a-z0-9-]+[.]ts[.]net", name)
                and isinstance(login, str) and login.strip()):
            return name, login
    except (subprocess.SubprocessError, KeyError, TypeError, AttributeError, ValueError) as exc:
        raise ValueError("Cannot determine the Tailscale device and owner") from exc
    raise ValueError("Phone access requires an active Tailscale login and MagicDNS")


def _encode(value):
    return json.dumps(value, allow_nan=False, separators=(",", ":")).encode()


def _valid(seed, generations):
    return (type(seed) is int and 0 <= seed < 2**32
            and type(generations) is int and 1 <= generations <= 100)


def _lock_history(file):
    # The OS releases the lock even if the dashboard exits mid-generation.
    if os.name == "nt":
        import msvcrt
        msvcrt.locking(file.fileno(), msvcrt.LK_NBLCK, 1)
    else:
        import fcntl
        fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)


def _read(path, limit):
    if path.is_symlink() or not path.is_file():
        raise FileNotFoundError
    with path.open("rb") as stream:
        data = stream.read(limit + 1)
    if len(data) > limit:
        raise ValueError("File too large")
    return data


def _rate(value):
    return type(value) in (int, float) and 0 <= value <= 1


def _training_rate(row, generation, config):
    trials, size = config["trials"], config["population"]
    if (not isinstance(row, dict) or set(row) != {"generation", "trials", "hits", "outcomes", "opening"}
            or type(row["generation"]) is not int or row["generation"] != generation
            or type(row["trials"]) is not int or row["trials"] != trials or not _rate(row["opening"])
            or not all(isinstance(row[k], list) and len(row[k]) == size for k in ("hits", "outcomes"))):
        raise ValueError("Invalid generation")
    for hits, outcomes in zip(row["hits"], row["outcomes"], strict=True):
        if (not isinstance(outcomes, str) or len(outcomes) != trials or set(outcomes) - {"0", "1"}
                or type(hits) is not int or hits != outcomes.count("1")):
            raise ValueError("Inconsistent outcomes")
    return sum(row["hits"]) / (size * trials)


def _validate_metrics(run):
    # Treat restored files as untrusted. A partial generation must never count as losses.
    if run["config"] != model_config() or any(
        type(run[k]) not in (int, float) or not 0 <= run[k] < 10**12 for k in ("started", "elapsed")
    ):
        raise ValueError("Incompatible configuration or timestamp")
    rate = None
    for i, row in enumerate(run["history"], 1):
        rate = _training_rate(row, i, run["config"])
    if run["rate"] != rate or (rate is not None and not _rate(run["rate"])):
        raise ValueError("Incorrect summary")
    for result in (run["before"], run["after"]):
        if run["status"] == "completed":
            if (run["completed"] != run["target"] or not isinstance(result, dict)
                    or set(result) != {"opening", "joint"} or not all(map(_rate, result.values()))):
                raise ValueError("Incomplete evaluation")
        elif result is not None:
            raise ValueError("Premature evaluation")


class Runs:
    """Only the worker writes progress. Published generations are never mutated."""

    def __init__(self, directory):
        self.directory = directory
        self.lock = Lock()
        self.closed = False
        self.records = {}
        self.worker = None
        self.last_id = 0
        for path in directory.glob("*.json"):
            if not re.fullmatch(r"[1-9][0-9]{0,9}", path.stem):
                continue
            number = int(path.stem)
            self.last_id = max(number, self.last_id)
            if len(self.records) >= MAX_RUNS:
                raise ValueError("Too many dashboard snapshots")
            try:
                run = json.loads(_read(path, MAX_SNAPSHOT), object_pairs_hook=unique_fields)
                if (not isinstance(run, dict)
                        or set(run) != {*SUMMARY, "config", "history", "before", "after"}
                        or type(run["id"]) is not int or run["id"] != number
                        or not _valid(run["seed"], run["target"])
                        or run["status"] not in ("running", "failed", "completed", "interrupted")
                        or not isinstance(run["history"], list)
                        or type(run["completed"]) is not int
                        or not len(run["history"]) == run["completed"] <= run["target"]):
                    raise ValueError("Invalid snapshot")
                _validate_metrics(run)
                _encode(run)  # Reject non-finite JSON numbers.
            except (ValueError, RecursionError, FileNotFoundError):
                LOG.warning("Ignoring invalid dashboard snapshot %s", path.name)
                continue
            if run["status"] == "running":
                run["status"] = "interrupted"
                self._save(run)
            self.records[number] = run

    def _save(self, run):
        data = _encode(run)
        if len(data) > MAX_SNAPSHOT:
            raise ValueError("Run exceeds snapshot limit")
        with atomic_output(self.directory / f"{run['id']}.json") as temp:
            temp.write(data)

    def _view(self, run, keys):
        view = {key: run[key] for key in keys}
        if run["status"] == "running":
            view["elapsed"] = time.monotonic() - self.started
        return view

    def list(self):
        with self.lock:
            return [self._view(self.records[i], SUMMARY) for i in sorted(self.records, reverse=True)]

    def detail(self, number):
        with self.lock:
            run = self.records.get(number)
            return self._view(run, run) if run else None

    def start(self, seed, generations):
        if not _valid(seed, generations):
            raise ValueError("Invalid seed or generation count")
        with self.lock:
            if self.closed:
                raise RuntimeError("Dashboard closed")
            if self.worker and self.worker.is_alive():
                return None
            if len(self.records) >= MAX_RUNS or self.last_id >= 9_999_999_999:
                raise OSError("Dashboard history full")
            number = self.last_id + 1
            self.started = time.monotonic()
            run = dict(id=number, seed=seed, target=generations, started=time.time(),
                       status="running", elapsed=0.0, completed=0, rate=None,
                       config=model_config(), history=[], before=None, after=None)
            self._save(run)
            self.last_id = number
            self.records[number] = run
            self.worker = Thread(target=self._train, args=(run,), daemon=True)
            try:
                self.worker.start()
            except RuntimeError:
                run["status"] = "failed"
                self._save(run)
                raise
            return number

    def _train(self, run):
        def publish(**changes):
            nonlocal run
            updated = run | changes | {"elapsed": time.monotonic() - self.started}
            with self.lock:
                if self.closed:
                    raise InterruptedError
                self._save(updated)
                self.records[run["id"]] = updated
                run = updated

        def report(row):
            if not row["generation"] == run["completed"] + 1 <= run["target"]:
                raise ValueError("Unexpected generation")
            rate = _training_rate(row, run["completed"] + 1, run["config"])
            publish(history=[*run["history"], row], completed=row["generation"], rate=rate)

        try:
            before, after = run_experiment(seed=run["seed"], generations=run["target"], report=report)
            if run["completed"] != run["target"]:
                raise ValueError("Incomplete training history")
            publish(status="completed", before=before._asdict(), after=after._asdict())
        except Exception:
            if self.closed:
                return
            LOG.exception("Dashboard run %s failed", run["id"])
            try:
                publish(status="failed")
            except OSError:
                LOG.exception("Cannot persist failure")
                with self.lock:
                    self.records[run["id"]] = run | {"status": "failed"}


class Handler(BaseHTTPRequestHandler):
    timeout = 5

    def log_request(self, code="-", size="-"):
        LOG.debug("%s %s", self.command, code)

    def _send(self, status, data, mime="application/json"):
        compressed = False
        if mime == "application/json":
            data = _encode(data)
            encodings = self.headers.get("Accept-Encoding", "").lower().split(",")
            if len(data) >= 8192 and any(item.strip() == "gzip" for item in encodings):
                data = gzip.compress(data, compresslevel=1)
                compressed = True
        self.send_response(status)
        if compressed:
            self.send_header("Content-Encoding", "gzip")
        if mime == "application/json":
            self.send_header("Vary", "Accept-Encoding")
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy", "default-src 'self'; img-src 'self' data:; "
                         "style-src 'self' 'unsafe-inline'; frame-ancestors 'none'; base-uri 'none'")
        self.end_headers()
        self.wfile.write(data)

    def _error(self, status):
        self._send(status, {"error": self.responses[status][0]})

    def _trusted(self):
        port = self.server.server_port
        suffix = f":{port}" if port != 80 else ""
        host = self.headers.get("Host")
        if self.headers.get_all("Host") != [host]:
            return False
        # Only loopback is bound. Serve strips client-supplied identity and
        # supplies its own; never treat a forwarded request as desktop traffic.
        if host in ("127.0.0.1" + suffix, "localhost" + suffix):
            if any(h in self.headers for h in ("Tailscale-User-Login", "X-Forwarded-Host",
                                               "X-Forwarded-For", "X-Forwarded-Proto")):
                return False
        elif self.server.phone:
            name, login = self.server.phone
            if (host != name + suffix or self.headers.get_all("X-Forwarded-Host") != [host]
                    or self.headers.get_all("Tailscale-User-Login") != [login]):
                return False
        else:
            return False
        return self.command == "GET" or self.headers.get_all("Origin") == ["http://" + host]

    def do_GET(self):
        if not self._trusted():
            return self._error(403)
        path = self.path.partition("?")[0]
        if path == "/api/runs":
            data = {"runs": self.server.runs.list(), "config": model_config()}
            if self.server.benchmarks:
                data["simulator"] = True
            return self._send(200, data)
        stats = re.fullmatch(r"/api/ppo-stats/(25|100|all|evaluation)", self.path)
        if stats and self.server.benchmarks:
            report = self.server.benchmarks.ppo.stats(stats[1])
            return self._send(200, report) if report is not None else self._error(404)
        bench = re.fullmatch(r"/api/benchmarks(?:/([1-9][0-9]{0,9}))?", path)
        if bench and self.server.benchmarks:
            from .act_training import LIMIT as act_limit

            params = parse_qsl(self.path.partition("?")[2], keep_blank_values=True)
            query = dict(params)
            selection, act = query.get("generation"), query.get("act_generation")
            if (len(params) != len(query) or query.keys() - {"generation", "act_generation"}
                    or selection is not None and not re.fullmatch(r"baseline|validation|[1-9][0-9]?|100", selection)
                    or act is not None and (len(act) > len(str(act_limit))
                                            or not re.fullmatch(r"[1-9][0-9]*", act) or int(act) > act_limit)):
                return self._error(400)
            data = self.server.benchmarks.view(int(bench[1]) if bench[1] else None,
                                               generation=selection, act_generation=int(act) if act else None)
            if data and "live_play" in data["act"]:
                data["act"]["live_play"]["local"] = "X-Forwarded-Host" not in self.headers
            return self._send(200, data) if data else self._error(404)
        match = re.fullmatch(r"/api/runs/([1-9][0-9]{0,9})", path)
        if match:
            run = self.server.runs.detail(int(match[1]))
            if run:
                return self._send(200, run)
        if path in ASSETS:
            name, mime = ASSETS[path]
            try:
                data = _read(self.server.web / name, 4 * 1024 * 1024)
            except FileNotFoundError:
                return self._error(404)
            except (OSError, ValueError):
                return self._error(500)
            return self._send(200, data, mime)
        self._error(404)

    def _reject_post(self, status):
        # Windows can reset the socket on close if the body arrived after
        # the headers. Send the rejection first, then discard at most one
        # bounded read without ever decoding an untrusted command.
        self.close_connection = True
        self._error(status)
        try:
            # End the response before draining. Even a malformed length or
            # chunked body can still be in flight. Never trust its framing.
            self.connection.shutdown(socket.SHUT_WR)
            self.connection.settimeout(0.25)
            self.rfile.read1(8192)
        except OSError:
            pass  # The client already left or did not send the body.

    def do_POST(self):
        if not self._trusted():
            return self._reject_post(403)
        bench = re.fullmatch(r"/api/benchmarks(?:/([1-9][0-9]{0,9})/cancel)?", self.path)
        training = self.path in ("/api/training", "/api/training/cancel")
        act = self.path in ("/api/act-training", "/api/act-training/cancel")
        ppo = self.path in ("/api/ppo-training", "/api/ppo-training/cancel")
        evaluation = self.path == "/api/campaign"
        play = self.path == "/api/live/play"
        if play and "X-Forwarded-Host" in self.headers:
            return self._reject_post(403)
        if self.path != "/api/runs" and not ((bench or training or act or ppo or evaluation or play)
                                             and self.server.benchmarks):
            return self._reject_post(404)
        if (len(self.headers.get_all("Content-Type", [])) != 1
                or self.headers.get_content_type() != "application/json"):
            return self._reject_post(415)
        length = self.headers.get("Content-Length", "")
        if ("Transfer-Encoding" in self.headers or self.headers.get_all("Content-Length") != [length]
                or not re.fullmatch("[0-9]+", length)):
            return self._reject_post(400)
        if len(length) > 4 or int(length) > MAX_REQUEST:
            return self._reject_post(413)
        try:
            body = self.rfile.read(int(length))
            if len(body) != int(length):
                return self._error(400)
            args = json.loads(body.decode("utf-8"), object_pairs_hook=unique_fields)
            if play:
                if (not isinstance(args, dict)
                        or set(args) not in ({"run_id", "generation", "network"}, {"run_id", "update"})
                        or any(type(v) is not int or v < (0 if k == "network" else 1)
                               for k, v in args.items())):
                    return self._error(400)
                if not self.server.benchmarks.launch_champion(**args):
                    return self._error(409)
                return self._send(202, {"started": True})
            if evaluation:
                if not isinstance(args, dict) or set(args) != {"run_id", "generation", "fresh_draw"}:
                    return self._error(400)
                number = self.server.benchmarks.test_champion(**args)
            elif ppo:
                stop = self.path.endswith("/cancel")
                expected = {"update", "run_id"} if stop else {"update", "run_id", "fresh", "updates"}
                if not stop and isinstance(args, dict) and args.get("fresh") is True and "attention" in args:
                    if type(args["attention"]) is not bool:
                        return self._error(400)
                    expected.add("attention")
                if not stop and isinstance(args, dict):
                    for model in ("context", "combat", "action", "mixed", "warm"):
                        if model in args:
                            if args[model] is not True:
                                return self._error(400)
                            expected.add(model)
                    objectives = args.keys() & {"v9", "slow", "v10", "weighted", "focused", "tactical",
                                                "coverage", "forecast", "boss_replay", "balanced_replay"}
                    if objectives & {"boss_replay", "balanced_replay"} and args.get("warm") is not True:
                        return self._error(400)
                    if objectives:
                        if len(objectives) != 1 or args.get("fresh") is not True or args.get("mixed") is not True:
                            return self._error(400)
                        objective, = objectives
                        # An explicit v9=false selects standard V8 on a warm start.
                        control = objective == "v9" and args[objective] is False and args.get("warm") is True
                        if args[objective] is not True and not control:
                            return self._error(400)
                        expected.add(objective)
                    if "from_parent" in args:
                        if (args["from_parent"] is not True or not objectives.intersection(("coverage", "forecast"))
                                or args.get("warm") is not True or "from_update" in args):
                            return self._error(400)
                        expected.add("from_parent")
                    if "from_update" in args:
                        if (args.get("warm") is not True or not objectives
                                or type(args["from_update"]) is not int or args["from_update"] < 1):
                            return self._error(400)
                        expected.add("from_update")
                if not stop and isinstance(args, dict) and "extended" in args:
                    expected |= {"extended", "relic_bonus"}
                    if type(args.get("extended")) is not bool or type(args.get("relic_bonus")) is not bool:
                        return self._error(400)
                if not isinstance(args, dict) or set(args) != expected:
                    return self._error(400)
                number = self.server.benchmarks.ppo.request(**args, stop=stop)
            elif act:
                stop = self.path.endswith("/cancel")
                expected = {"generation", "run_id"} if stop else {"generation", "run_id", "fresh", "generations"}
                if not isinstance(args, dict):
                    return self._error(400)
                options = ({"adaptive", "embeddings", "population_size", "reward_curriculum", "hybrid"}
                           if not stop and args.get("fresh") is True else set())
                if "population_size" in args and type(args["population_size"]) is not int:
                    return self._error(400)
                if set(args) - options != expected:
                    return self._error(400)
                number = self.server.benchmarks.act.request(**args, stop=stop)
            elif training:
                stop = self.path.endswith("/cancel")
                if not isinstance(args, dict):
                    return self._error(400)
                if set(args) == {"generation", "run_id", "fresh", "generations"}:
                    if stop or type(args["generations"]) is not int:
                        return self._error(400)
                elif set(args) not in ({"generation"}, {"generation", "run_id"}):
                    return self._error(400)
                number = self.server.benchmarks.training.request(**args, stop=stop)
            elif bench:
                if args != {}:
                    return self._error(400)
                number = (self.server.benchmarks.cancel(int(bench[1])) if bench[1]
                          else self.server.benchmarks.start())
            elif not isinstance(args, dict) or set(args) != {"seed", "generations"}:
                return self._error(400)
            else:
                number = self.server.runs.start(**args)
        except (ValueError, RecursionError):
            return self._error(400)
        except TimeoutError:
            return self._error(408)
        except OSError:
            return self._error(507)
        except RuntimeError:
            return self._error(503)
        if number is None:
            return self._error(409)
        self._send(201, {"id": number})


class DashboardServer(ThreadingHTTPServer):
    owner = None
    runs = None
    benchmarks = None

    def __init__(self, port=8765, *, directory=DIRECTORY, web=WEB, simulator=None, phone=None, ppo_cuda=False):
        super().__init__(("127.0.0.1", port), Handler)
        try:
            self.phone = phone
            self.web = web
            directory.mkdir(parents=True, exist_ok=True)
            self.owner = (directory / ".lock").open("a+b")
            _lock_history(self.owner)
            self.runs = Runs(directory)
            if simulator is not None:
                from .benchmark import Benchmarks
                self.benchmarks = Benchmarks(self.runs, simulator, _read, ppo_cuda=ppo_cuda)
        except BaseException:
            self.server_close()
            raise

    def server_close(self):
        super().server_close()
        if self.runs:
            with self.runs.lock:
                self.runs.closed = True
                if self.benchmarks:
                    self.benchmarks.cancelled.set()
                    self.benchmarks.training.cancelled.set()
                    self.benchmarks.act.cancelled.set()
                    self.benchmarks.ppo.cancelled.set()
            if self.benchmarks and self.runs.worker:
                self.runs.worker.join()
        if self.owner:
            self.owner.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--tailscale", action="store_true",
                        help="accepted for compatibility, owner access via Tailscale Serve is always enabled")
    parser.add_argument("--isolated-simulator", type=Path, metavar="GAME_ROOT",
                        help="enable simulator jobs only under OS isolation protecting game and saves")
    parser.add_argument("--ppo-cuda", action="store_true",
                        help="use experimental PyTorch CUDA learning for V8, V9 and V10")
    args = parser.parse_args(argv)
    if not 1 <= args.port <= 65535:
        parser.error("Port must be in 1..65535")
    if args.ppo_cuda:
        if not args.isolated_simulator:
            parser.error("--ppo-cuda requires --isolated-simulator")
        try:
            import torch
            if not torch.cuda.is_available():
                parser.error("--ppo-cuda requires an available CUDA device")
        except (ImportError, OSError, RuntimeError) as exc:
            parser.error(f"--ppo-cuda could not load CUDA PyTorch ({exc})")
    try:
        phone = _phone_access()
        runtime = nullcontext()
        if args.isolated_simulator:
            from .benchmark_worker import prepared
            runtime = prepared(args.isolated_simulator)
        history = DIRECTORY.with_name("simulator-dashboard") if args.isolated_simulator else DIRECTORY
        with runtime as simulator, DashboardServer(args.port, directory=history, simulator=simulator,
                                                  phone=phone, ppo_cuda=args.ppo_cuda) as server:
            print(f"http://127.0.0.1:{server.server_port}", flush=True)
            print(f"Tailscale Serve: http://{phone[0]}:{server.server_port}", flush=True)
            server.serve_forever()
    except KeyboardInterrupt:
        pass
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
