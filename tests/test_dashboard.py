import gzip
import json
import unittest
from http.client import HTTPConnection, HTTPMessage
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Thread
from unittest.mock import Mock, patch

from src import dashboard
from src.training.evolution_smoke import Rates, model_config


class DashboardTests(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.directory = root / "history"
        self.web = root / "web"
        self.web.mkdir()
        self.start_server()

    def start_server(self, simulator=None):
        self.server = dashboard.DashboardServer(0, directory=self.directory, web=self.web,
                                                simulator=simulator)
        thread = Thread(target=self.server.serve_forever, args=(0.01,), daemon=True)
        thread.start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(thread.join, 5)
        self.addCleanup(self.server.shutdown)
        self.origin = f"http://127.0.0.1:{self.server.server_port}"

    def restart(self, simulator=None):
        self.server.shutdown()
        self.server.server_close()
        self.start_server(simulator)

    def test_cuda_switch_requires_local_simulator_and_working_dependency(self):
        with patch("sys.stderr"), patch.dict("sys.modules", torch=None):
            for args in (["--ppo-cuda"], ["--ppo-cuda", "--isolated-simulator", "unused"]):
                with self.subTest(args=args), self.assertRaises(SystemExit) as stop:
                    dashboard.main(args)
                self.assertEqual(stop.exception.code, 2)
        with dashboard.DashboardServer(0, directory=self.directory.parent / "other", web=self.web,
                                       simulator=(None,), ppo_cuda=True) as server:
            self.assertEqual(server.benchmarks.ppo.view()["v8_backend"], "cuda")

    def request(self, path="/api/runs", method="GET", body=None, **headers):
        conn = HTTPConnection(*self.server.server_address, timeout=5)
        try:
            conn.request(method, path, body, headers)
            response = conn.getresponse()
            self.assertIsNone(response.getheader("Access-Control-Allow-Origin"))
            data = response.read()
            if response.getheader("Content-Type", "").startswith("application/json"):
                data = json.loads(data)
            return response.status, data
        finally:
            conn.close()

    def post(self, body, path="/api/runs", **headers):
        defaults = {"Origin": self.origin, "Content-Type": "application/json; charset=utf-8"}
        return self.request(path, method="POST", body=body, **(defaults | headers))

    def wait_for_worker(self):
        worker = self.server.runs.worker
        worker.join(10)
        self.assertFalse(worker.is_alive())

    def test_mixed_ppo_objectives_are_exclusive_and_only_for_new_learners(self):
        self.restart((Path("fake"),))
        path = "/api/ppo-training"
        position = dict(update=2500, run_id=47)
        params = dict(position, fresh=True, updates=1, attention=True, action=True,
                      extended=True, relic_bonus=False, mixed=True)
        with patch.object(self.server.benchmarks.ppo, "request", return_value=9) as request:
            for mode in ("v10", "slow", "weighted", "focused", "tactical", "coverage"):
                new = params | {mode: True}
                for payload in (new, dict(new, warm=True), dict(new, warm=True, from_update=500)):
                    with self.subTest(payload=payload):
                        self.assertEqual(self.post(json.dumps(payload), path)[0], 201)
                        request.assert_called_once_with(**payload, stop=False)
                        request.reset_mock()
                for change in ({mode: 1}, {mode: False}, {mode: None}, {"v9": True}, {"v9": False, "warm": True},
                               {"slow": True, "v10": True}, {"weighted": True, "v10": True},
                               {"weighted": True, "slow": True}, {"focused": True, "weighted": True},
                               {"tactical": True, "focused": True}, {"tactical": False},
                               {"coverage": True, "tactical": True}, {"from_parent": True},
                               {"focused": True, "v10": True}, {"learning_rate": 0.00003}, {"fresh": False},
                               {"from_update": 500}, {"from_update": True, "warm": True},
                               {"from_update": 0, "warm": True}):
                    with self.subTest(mode=mode, change=change):
                        self.assertEqual(self.post(json.dumps(new | change), path)[0], 400)
                original = {key: value for key, value in new.items() if key != "mixed"}
                self.assertEqual(self.post(json.dumps(original), path)[0], 400)
                self.assertEqual(self.post(json.dumps(position | {mode: True}), path + "/cancel")[0], 400)
                request.assert_not_called()

    def test_static_allowlist_and_host(self):
        for name in ("index.html", "app.js", "benchmark.js", "style.css", "benchmark.css",
                     "icons.svg", "inter.woff2"):
            (self.web / name).write_bytes(name.encode())
            path = "/" if name == "index.html" else "/" + name
            self.assertEqual(self.request(path), (200, name.encode()))
        (self.web / "other").write_bytes(b"private")
        for path in ("/other", "/index.html", "/../other", "/%2e%2e/other", "/api/runs/0",
                     "/api/runs/1", "/api/runs/1/extra", "/api/runs/" + "9" * 5000):
            with self.subTest(path=path[:40]):
                self.assertEqual(self.request(path)[0], 404)
        for host in ("example.com", "127.0.0.1:1", "127.0.0.1.example.org"):
            self.assertEqual(self.request(Host=host)[0], 403)

    def test_live_play_local_only_exact_top_ten_and_single_launch(self):
        from live import play
        path = "/api/live/play"
        args = dict(run_id=47, generation=11, network=35)
        valid = json.dumps(args)
        self.assertEqual(self.post(valid, path)[0], 404)
        self.directory = self.directory.parent / "runs/simulator-dashboard"
        self.restart(Path("fake"))
        b = self.server.benchmarks
        b.act.run_id = 47
        b.act.history = [dict(generation=i, network=35, clears=0, fitness=i, _model_hash=str(i))
                         for i in range(1, 12)]
        self.enterContext(patch.object(play, "ROOT", self.directory.parent.parent))
        opened = self.enterContext(patch.object(play, "game_open", return_value=False))
        launch = self.enterContext(patch.object(play, "launch_selected", return_value=("folder", "model", "game")))
        release = Event()
        monitor = self.enterContext(patch.object(play, "monitor", side_effect=lambda *a, **kw: release.wait(5)))
        self.addCleanup(release.set)
        host = f"pc.example.ts.net:{self.server.server_port}"
        self.server.phone = ("pc.example.ts.net", "owner")
        remote = {"Host": host, "X-Forwarded-Host": host, "Tailscale-User-Login": "owner"}
        self.assertEqual(self.post(valid, path, Origin="http://" + host, **remote)[0], 403)
        state = self.request("/api/benchmarks", **remote)[1]["act"]["live_play"]
        self.assertFalse(state["local"])
        self.assertEqual(state["top_generations"], list(range(11, 1, -1)))
        self.assertEqual(state["best_generation"], 11)
        for change in (dict(network=True), dict(path="bad"), dict(generation=-1), dict(run_id="47")):
            self.assertEqual(self.post(json.dumps(args | change), path)[0], 400)
        for change in (dict(run_id=1), dict(network=34), dict(generation=1)):
            self.assertEqual(self.post(json.dumps(args | change), path)[0], 409)
        opened.return_value = True
        self.assertEqual(self.post(valid, path)[0], 409)
        launch.assert_not_called()
        opened.return_value = False
        self.assertEqual(self.post(valid, path), (202, {"started": True}))
        self.assertEqual(self.post(valid, path)[0], 409)
        release.set()
        b.pilot.join(5)
        launch.assert_called_once_with(47, 11, 35)
        monitor.assert_called_once_with("folder", "model", "game", plan_route=True)

    def test_live_play_ppo_requires_current_or_assessed_update_and_local_idle_dashboard(self):
        from live import play
        path = "/api/live/play"
        args = dict(run_id=57, update=27)
        valid = json.dumps(args)
        self.directory = self.directory.parent / "runs/simulator-dashboard"
        self.restart(Path("fake"))
        b = self.server.benchmarks
        self.assertFalse(b.act.history)
        self.enterContext(patch.object(play, "ROOT", self.directory.parent.parent))
        opened = self.enterContext(patch.object(play, "game_open", return_value=False))
        launch = self.enterContext(patch.object(play, "launch_ppo", return_value=("folder", "actor", "game")))
        campaign = self.enterContext(patch.object(play, "launch_selected"))
        release = Event()
        monitor = self.enterContext(patch.object(play, "monitor", side_effect=lambda *a, **kw: release.wait(5)))
        self.addCleanup(release.set)
        self.assertEqual(self.post(valid, path)[0], 409)
        b.ppo.run_id, b.ppo.state = 57, object()
        b.ppo.history = [dict(update=i) for i in range(1, 28)]
        b.ppo.assessments = [dict(update=25)]
        host = f"pc.example.ts.net:{self.server.server_port}"
        self.server.phone = ("pc.example.ts.net", "owner")
        remote = {"Host": host, "X-Forwarded-Host": host, "Tailscale-User-Login": "owner"}
        self.assertEqual(self.post(valid, path, Origin="http://" + host, **remote)[0], 403)
        for change in (dict(update=0), dict(update=True), dict(update=25.0), dict(run_id="57"),
                       dict(path="bad"), dict(network=0, generation=7)):
            self.assertEqual(self.post(json.dumps(args | change), path)[0], 400)
        for change in (dict(run_id=56), dict(update=26), dict(update=28)):
            self.assertEqual(self.post(json.dumps(args | change), path)[0], 409)
        opened.return_value = True
        self.assertEqual(self.post(valid, path)[0], 409)
        opened.return_value = False
        with patch.object(b.runs, "worker") as worker:
            worker.is_alive.return_value = True
            self.assertEqual(self.post(valid, path)[0], 409)
        with patch.object(b.ppo, "blocked", True):
            self.assertEqual(self.post(valid, path)[0], 409)
        launch.assert_not_called()
        self.assertEqual(self.post(valid, path), (202, {"started": True}))
        older = json.dumps(args | {"update": 25})
        self.assertEqual(self.post(older, path)[0], 409)
        release.set()
        b.pilot.join(5)
        launch.assert_called_once_with(57, 27)
        monitor.assert_called_once_with("folder", "actor", "game", plan_route=True)
        self.assertEqual(self.post(older, path), (202, {"started": True}))
        b.pilot.join(5)
        launch.assert_called_with(57, 25)
        campaign.assert_not_called()

    def test_dashboard_launch_always_enables_owner_phone_access(self):
        phone = ("pc.example.ts.net", "owner")
        for args in ([], ["--port", "8766", "--isolated-simulator", "unused"], ["--tailscale"]):
            with (self.subTest(args=args), patch.object(dashboard, "_phone_access", return_value=phone) as lookup,
                  patch("src.benchmark_worker.prepared"), patch.object(dashboard, "DashboardServer") as server,
                  patch("builtins.print")):
                dashboard.main(args)
                lookup.assert_called_once_with()
                self.assertEqual(server.call_args.kwargs["phone"], phone)

    def test_missing_phone_identity_stops_before_dashboard_startup(self):
        with (patch.object(dashboard, "_phone_access", side_effect=ValueError("Missing owner")),
              patch.object(dashboard, "DashboardServer") as server, patch("sys.stderr"),
              self.assertRaises(SystemExit) as stop):
            dashboard.main([])
        self.assertEqual(stop.exception.code, 2)
        server.assert_not_called()

    def test_phone_config_uses_local_owner_and_requires_magicdns(self):
        status = {"BackendState": "Running", "CurrentTailnet": {"MagicDNSEnabled": True},
                  "Self": {"DNSName": "PC.example.ts.net.", "UserID": 2},
                  "User": {"1": {"LoginName": "other"}, "2": {"LoginName": "owner"}}}
        with patch.object(dashboard.subprocess, "check_output", side_effect=lambda *a, **k: json.dumps(status)):
            self.assertEqual(dashboard._phone_access(), ("pc.example.ts.net", "owner"))
            status["CurrentTailnet"]["MagicDNSEnabled"] = False
            with self.assertRaises(ValueError):
                dashboard._phone_access()
            status["CurrentTailnet"]["MagicDNSEnabled"] = True
            del status["User"]["2"]
            with self.assertRaises(ValueError):
                dashboard._phone_access()

    def test_early_rejection_sends_forbidden_before_discarding_bounded_body(self):
        handler = object.__new__(dashboard.Handler)
        handler.server = self.server
        handler.command = "POST"
        handler.path = "/api/ppo-training"
        handler.connection = Mock()
        with patch.object(self.server.runs, "start") as start:
            for lengths, transfer in ((["3"], False), (["3", "3"], False), (["3"], True),
                                      (["999999999"], False), ([], False)):
                handler.rfile = BytesIO(b"x" * 9000)
                handler.headers = HTTPMessage()
                for value in lengths:
                    handler.headers.add_header("Content-Length", value)
                if transfer:
                    handler.headers.add_header("Transfer-Encoding", "chunked")
                handler.connection.reset_mock()
                def before_read(_):
                    self.assertEqual(handler.rfile.tell(), 0)
                    handler.connection.shutdown.assert_not_called()
                with patch.object(handler, "_error", side_effect=before_read) as error:
                    handler.do_POST()
                    error.assert_called_once_with(403)
                handler.connection.shutdown.assert_called_once_with(dashboard.socket.SHUT_WR)
                handler.connection.settimeout.assert_called_once_with(0.25)
                self.assertTrue(handler.close_connection)
                self.assertEqual(handler.rfile.tell(), 8192)
            start.assert_not_called()

    def test_private_phone_access_requires_owner_host_and_same_origin(self):
        host = f"my-pc.example.ts.net:{self.server.server_port}"
        login = "owner@example.org"
        headers = {"Host": host, "Tailscale-User-Login": login, "X-Forwarded-Host": host}
        self.assertEqual(self.request(**headers)[0], 403)
        self.server.phone = ("my-pc.example.ts.net", login)
        self.assertEqual(self.request(**headers)[0], 200)
        self.assertEqual(self.request()[0], 200)
        self.assertEqual(self.request(Host=host)[0], 403)
        self.assertEqual(self.request(**{"X-Forwarded-Host": host})[0], 403)
        valid = '{"seed":0,"generations":1}'
        with patch.object(self.server.runs, "start", return_value=1) as start:
            for change in ({"Host": host + ".bad"}, {"Tailscale-User-Login": "other"},
                           {"Tailscale-User-Login": ""}, {"Host": self.origin[7:]}):
                self.assertEqual(self.request(**(headers | change))[0], 403)
                self.assertEqual(self.post(valid, Origin="http://" + host, **(headers | change))[0], 403)
            self.assertEqual(self.post(valid, **headers)[0], 403)
            start.assert_not_called()
            self.assertEqual(self.post(valid, Origin="http://" + host, **headers)[0], 201)
            start.assert_called_once_with(seed=0, generations=1)

    def test_refuse_untrusted_or_invalid_posts_without_launching(self):
        valid = '{"seed":0,"generations":1}'
        with patch.object(dashboard, "run_experiment") as train:
            self.assertEqual(self.request(method="POST", body=valid,
                                          **{"Content-Type": "application/json"})[0], 403)
            for origin in ("null", self.origin + "/", self.origin + ".example.org", "http://localhost"):
                self.assertEqual(self.post(valid, Origin=origin)[0], 403)
            self.assertEqual(self.post(valid, Host="example.com")[0], 403)
            for mime in ("text/plain", "application/jsonp", "application/x-www-form-urlencoded"):
                self.assertEqual(self.post(valid, **{"Content-Type": mime})[0], 415)
            self.assertEqual(self.post(valid + " " * 4096)[0], 413)
            self.assertEqual(self.post(valid, **{"Transfer-Encoding": "chunked"})[0], 400)
            for body in ("{", "null", "[]", "{}", b"\xff", '{"seed":1,"seed":2,"generations":1}',
                         '{"seed":1,"generations":1,"checkpoint":"file"}'):
                self.assertEqual(self.post(body)[0], 400)
            for key, values in (("seed", [-1, 2**32, True, 1.0, "42"]),
                                ("generations", [False, 0, 101, 2.5, None])):
                for value in values:
                    body = json.loads(valid)
                    body[key] = value
                    self.assertEqual(self.post(json.dumps(body))[0], 400)
            train.assert_not_called()
        self.assertEqual(self.request(), (200, {"runs": [], "config": model_config()}))

    def test_real_synthetic_run_and_restart(self):
        self.assertEqual(self.post('{"seed":0,"generations":1}'), (201, {"id": 1}))
        self.wait_for_worker()
        status, run = self.request("/api/runs/1")
        self.assertEqual(status, 200)
        self.assertEqual((run["status"], run["completed"], run["target"]), ("completed", 1, 1))
        self.assertEqual(run["config"], model_config())
        self.assertEqual(run["seed"], 0)
        self.assertGreater(run["elapsed"], 0)
        self.assertGreater(run["started"], 0)
        self.assertEqual(set(run["before"]), {"joint", "opening"})
        self.assertEqual(set(run["after"]), {"joint", "opening"})
        row, = run["history"]
        self.assertEqual(run["rate"], sum(row["hits"]) / (len(row["hits"]) * row["trials"]))
        summary = {key: run[key] for key in (
            "id", "seed", "target", "started", "status", "elapsed", "completed", "rate"
        )}
        self.assertEqual(self.request()[1]["runs"], [summary])
        self.restart()
        self.assertEqual(self.request("/api/runs/1"), (200, run))

    def test_busy_partial_failure_and_retry(self):
        ready, release = Event(), Event()
        config = model_config()
        row = dict(generation=1, trials=config["trials"], opening=0.5,
                   hits=[1] * config["population"],
                   outcomes=["1" + "0" * (config["trials"] - 1)] * config["population"])

        def train(*, seed, generations, report):
            report(row)
            ready.set()
            if not release.wait(5):
                raise TimeoutError
            if generations == 100:
                raise RuntimeError("private details")
            return Rates(0.4, 0.1), Rates(0.6, 0.3)

        with patch.object(dashboard, "run_experiment", side_effect=train) as runner:
            try:
                self.assertEqual(self.post('{"seed":4294967295,"generations":100}'), (201, {"id": 1}))
                self.assertTrue(ready.wait(5))
                self.assertEqual(self.post('{"seed":2,"generations":1}')[0], 409)
                self.assertEqual(runner.call_count, 1)
                self.assertEqual(runner.call_args.kwargs["seed"], 2**32 - 1)
                run = self.request("/api/runs/1")[1]
                self.assertEqual(run["status"], "running")
                self.assertEqual(run["history"], [row])
                self.assertIsNone(run["before"])
                self.assertIsNone(run["after"])
                self.assertEqual(run["rate"], 1 / config["trials"])
            finally:
                with self.assertLogs(dashboard.__name__, level="ERROR"):
                    release.set()
                    self.wait_for_worker()
            self.assertEqual(self.post('{"seed":2,"generations":1}'), (201, {"id": 2}))
            self.wait_for_worker()
        runs = self.request()[1]["runs"]
        self.assertEqual([(r["id"], r["status"]) for r in runs], [(2, "completed"), (1, "failed")])
        self.assertNotIn("private details", str(self.request("/api/runs/1")))
        self.assertEqual(self.request("/api/runs/2")[1]["after"], {"opening": 0.6, "joint": 0.3})

    def test_stale_snapshot_becomes_interrupted_without_training(self):
        with patch.object(dashboard, "run_experiment") as train:
            with patch.object(self.server.runs, "_train"):
                self.assertEqual(self.post('{"seed":1,"generations":2}'), (201, {"id": 1}))
                self.wait_for_worker()
            self.restart()
            run = self.request("/api/runs/1")[1]
            self.assertEqual((run["status"], run["completed"], run["rate"]), ("interrupted", 0, None))
            self.assertEqual(run["history"], [])
            snapshot, = self.directory.glob("*.json")
            self.assertEqual(json.loads(snapshot.read_bytes()), run)
            train.assert_not_called()

    def test_corrupt_history_and_storage_errors_do_not_overwrite_runs(self):
        corrupt = self.directory / "1.json"
        corrupt.write_bytes(b"{")
        with self.assertLogs(dashboard.__name__, level="WARNING"):
            self.restart()
        body = '{"seed":1,"generations":2}'
        with patch.object(self.server.runs, "_train") as train:
            with patch("src.training.storage.os.replace", side_effect=OSError):
                self.assertEqual(self.post(body)[0], 507)
            self.assertEqual(self.request()[1]["runs"], [])
            self.assertEqual(list(self.directory.glob("*.json")), [corrupt])
            self.assertEqual(self.post(body), (201, {"id": 2}))
            self.wait_for_worker()
            with patch.object(dashboard, "MAX_RUNS", 1):
                self.assertEqual(self.post(body)[0], 507)
            self.assertEqual(train.call_count, 1)
        self.assertEqual(corrupt.read_bytes(), b"{")

    def test_thread_start_failure_does_not_leave_a_running_record(self):
        with patch.object(dashboard.Thread, "start", side_effect=RuntimeError):
            with self.assertRaises(RuntimeError):
                self.server.runs.start(seed=1, generations=1)
        self.assertEqual(self.request()[1]["runs"][0]["status"], "failed")

    def test_corrupt_trial_and_forged_summary_are_not_served(self):
        self.assertEqual(self.post('{"seed":9,"generations":1}')[0], 201)
        self.wait_for_worker()
        snapshot = self.directory / "1.json"
        original = snapshot.read_bytes()
        for field in ("hits", "outcomes", "generation", "rate", "after"):
            run = json.loads(original)
            if field in ("hits", "outcomes"):
                run["history"][0][field].pop()
            elif field == "generation":
                run["history"][0][field] = "<script>"
            else:
                run[field] = None
            snapshot.write_text(json.dumps(run), encoding="utf-8")
            with self.subTest(field=field), self.assertLogs(dashboard.__name__, level="WARNING"):
                self.restart()
                self.assertEqual(self.request()[1]["runs"], [])

    def test_large_history_is_compressed_only_for_clients_accepting_gzip(self):
        self.restart(Path("fake"))
        history = {"act": {"history": [{"generation": n} for n in range(1, 1001)]}}
        with patch.object(self.server.benchmarks, "view", return_value=history):
            for encoding, compress in (("gzip, deflate, br", True), ("br,GZip", True),
                                       ("gzip;q=0", False), ("identity", False)):
                with self.subTest(encoding=encoding):
                    conn = HTTPConnection(*self.server.server_address, timeout=5)
                    self.addCleanup(conn.close)
                    conn.request("GET", "/api/benchmarks", headers={"Accept-Encoding": encoding})
                    response = conn.getresponse()
                    data = response.read()
                    self.assertEqual(response.getheader("Content-Encoding"), "gzip" if compress else None)
                    self.assertEqual(int(response.getheader("Content-Length")), len(data))
                    if compress:
                        self.assertLess(len(data), len(gzip.decompress(data)))
                        data = gzip.decompress(data)
                    self.assertEqual(json.loads(data), history)

    def test_other_port_cannot_claim_live_history(self):
        with self.assertRaises(OSError):
            with dashboard.DashboardServer(0, directory=self.directory):
                pass

    def test_simulator_is_opt_in_and_remote_requests_cannot_configure_workers(self):
        path = "/api/benchmarks"
        self.assertEqual(self.post("{}", path)[0], 404)
        self.assertEqual(self.request(path)[0], 404)
        self.restart(Path("fake"))
        with patch("src.benchmark.run_isolated") as runner:
            self.assertEqual(self.post("{}", path, Origin="null")[0], 403)
            self.assertEqual(self.post("{}", path, **{"Content-Type": "text/plain"})[0], 415)
            for body in ('{"root":"other"}', '{"workers":1}', '{"network":1}', "[]", "null"):
                self.assertEqual(self.post(body, path)[0], 400)
            self.assertEqual(self.request(path + "/1")[0], 404)
            self.assertEqual(self.request(path)[1]["config"]["target"], 200)
            self.assertEqual(self.request(path)[1]["ids"], [])
            runner.assert_not_called()

    def test_native_training_explicit_start_cancel_and_exclusion(self):
        path = "/api/training"
        body = '{"generation":0}'
        self.assertEqual(self.post(body, path)[0], 404)
        self.restart(Path("fake"))
        ready = Event()

        def waiting(runtime, population, draws, progress, cancelled):
            ready.set()
            cancelled.wait(5)
            raise InterruptedError

        with patch("src.benchmark_worker.run_population", side_effect=waiting) as worker:
            self.assertEqual(self.request("/api/benchmarks")[1]["training"]["status"], "ready")
            for bad in ('{}', '{"generation":false}', '{"generation":0,"workers":2}', 'null'):
                self.assertEqual(self.post(bad, path)[0], 400)
            self.assertEqual(self.post(body, path, Origin="null")[0], 403)
            self.assertEqual(self.post('{"generation":1}', path)[0], 409)
            worker.assert_not_called()
            self.assertEqual(self.post(body, path)[0], 201)
            self.assertTrue(ready.wait(5))
            self.assertEqual(self.request("/api/benchmarks")[1]["training"]["phase"], "baseline")
            self.assertEqual(self.post(body, path)[0], 409)
            self.assertEqual(self.post("{}", "/api/benchmarks")[0], 409)
            self.assertEqual(self.post('{"seed":1,"generations":1}')[0], 409)
            self.assertEqual(self.post(body, path + "/cancel")[0], 201)
            self.wait_for_worker()
            self.assertEqual(self.request("/api/benchmarks")[1]["training"]["status"], "cancelled")
            self.assertFalse((self.directory / "linked-training.bin").exists())

    def test_new_population_and_custom_generations_across_restart(self):
        from tests.test_linked_training import batch

        self.restart(Path("fake"))
        path = "/api/training"
        start = dict(generation=0, run_id=0, fresh=True, generations=2)

        def current():
            return self.request("/api/benchmarks")[1]["training"]

        with patch("src.benchmark_worker.run_population", side_effect=batch) as worker:
            for invalid in (dict(generations=g) for g in (None, True, 1.5, "2", 0, -1, 101)):
                self.assertEqual(self.post(json.dumps(start | invalid), path)[0], 400)
            for invalid in (dict(run_id=False), dict(fresh=1), dict(seed=10)):
                self.assertEqual(self.post(json.dumps(start | invalid), path)[0], 400)
            self.assertEqual(self.post(json.dumps(start), path + "/cancel")[0], 400)
            worker.assert_not_called()
            self.assertEqual(self.post(json.dumps(start), path)[0], 201)
            self.wait_for_worker()
            first = current()
            self.assertEqual(first["validated_generation"], 2)
            self.assertEqual(worker.call_count, 4)
            self.assertNotEqual(first["run_id"], 0)
            self.restart(Path("fake"))
            self.assertEqual(first, current())
            more = dict(generation=2, run_id=first["run_id"], fresh=False, generations=1)
            self.assertEqual(self.post(json.dumps(more | {"generations": 99}), path)[0], 400)
            self.assertEqual(self.post(json.dumps(more), path)[0], 201)
            self.wait_for_worker()
            self.assertEqual(current()["validated_generation"], 3)
            self.assertEqual(worker.call_count, 6)
            self.assertEqual(self.post(json.dumps(start | {"generation": 3}), path)[0], 409)
            self.assertEqual(self.post('{"generation":3}', path)[0], 409)
            self.assertEqual(worker.call_count, 6)

    def training_view(self, suffix=""):
        status, data = self.request("/api/benchmarks" + suffix)
        self.assertEqual(status, 200)
        return data["training"]

    def test_training_detail_selection_and_restart(self):
        from src import linked_training as lt
        from src.linked_cases import compact
        from tests.test_linked_training import batch

        self.restart(Path("fake"))
        initial = self.training_view()
        self.assertEqual(initial["available"], [])
        self.assertIsNone(initial["detail"])
        batches = []

        def run(runtime, population, draws, progress, cancelled):
            # Distinguish baseline and validation even though both use the same draws.
            cases = []
            batches.append(cases)

            def report(i, total, case):
                case = case | {"steps": case["steps"] + len(batches)}
                cases.append(compact(case))
                progress(i, total, case)

            return batch(runtime, population, draws, report, cancelled)

        start = dict(generation=0, run_id=0, fresh=False, generations=2)
        with patch("src.benchmark_worker.run_population", side_effect=run):
            self.assertEqual(self.post(json.dumps(start), "/api/training")[0], 201)
            self.wait_for_worker()
        baseline, first, second, validation = batches
        current = self.training_view()
        self.assertEqual(current["available"], [1, 2])
        for summary in [current["before"], *current["history"], current["after"]]:
            self.assertNotIn("cases", summary)
        earlier = self.training_view("?generation=1")["detail"]
        for detail, phase, generation, draws, cases in (
            (current["detail"], "training", 2, lt.training_draws(2), second),
            (earlier, "training", 1, lt.training_draws(1), first),
            (self.training_view("?generation=baseline")["detail"], "baseline", 0, lt.HOLDOUT, baseline),
            (self.training_view("?generation=validation")["detail"], "validation", 2, lt.HOLDOUT, validation),
        ):
            with self.subTest(phase=phase, generation=generation):
                self.assertIs(detail["complete"], True)
                self.assertEqual((detail["phase"], detail["generation"]), (phase, generation))
                self.assertEqual(detail["draws"], draws)
                self.assertEqual(len(detail["cases"]), lt.TOTAL)
                self.assertCountEqual(detail["cases"], cases)
        self.assertIsNone(self.training_view("?generation=3")["detail"])

        def cancel_benchmark(root, config, progress, cancelled):
            cancelled.set()
            raise InterruptedError

        with patch("src.benchmark.run_isolated", side_effect=cancel_benchmark):
            self.assertEqual(self.post("{}", "/api/benchmarks"), (201, {"id": 1}))
            self.wait_for_worker()
        self.restart(Path("fake"))
        self.assertEqual(self.training_view(), current)
        self.assertEqual(self.training_view("?generation=1")["detail"], earlier)
        self.assertEqual(self.training_view("/1?generation=1")["detail"], earlier)

    def test_live_training_detail_is_partial_and_isolated_from_previous_run(self):
        from src import linked_training as lt
        from tests.test_linked_training import batch

        self.restart(Path("fake"))
        start = dict(generation=0, run_id=0, fresh=False, generations=2)
        with patch("src.benchmark_worker.run_population", side_effect=batch):
            self.assertEqual(self.post(json.dumps(start), "/api/training")[0], 201)
            self.wait_for_worker()
        self.assertEqual(self.training_view()["validated_generation"], 2)
        ready, release = Event(), Event()

        def run(runtime, population, draws, progress, cancelled):
            def report(i, total, case):
                progress(i, total, case | {"steps": 42})
                if draws == lt.training_draws(1) and i == 1:
                    ready.set()
                    if not release.wait(5):
                        raise TimeoutError

            return batch(runtime, population, draws, report, cancelled)

        fresh = dict(generation=2, run_id=0, fresh=True, generations=1)
        with patch("src.benchmark_worker.run_population", side_effect=run):
            self.assertEqual(self.post(json.dumps(fresh), "/api/training")[0], 201)
            try:
                self.assertTrue(ready.wait(5))
                live = self.training_view()
                self.assertEqual(live["available"], [])
                self.assertEqual(live["done"], 1)
                detail = live["detail"]
                self.assertEqual((detail["phase"], detail["generation"]), ("training", 1))
                self.assertEqual(detail["draws"], lt.training_draws(1))
                self.assertIs(detail["complete"], False)
                case, = detail["cases"]
                self.assertEqual(case["steps"], 42)
                self.assertNotIn("fights", case)
                self.assertIsNone(self.training_view("?generation=2")["detail"])
                self.assertIsNone(self.training_view("?generation=validation")["detail"])
            finally:
                release.set()
                self.wait_for_worker()
        self.restart(Path("fake"))
        saved = self.training_view()
        self.assertEqual(saved["available"], [1])
        self.assertIs(saved["detail"]["complete"], True)
        self.assertEqual([c["steps"] for c in saved["detail"]["cases"]], [42] * lt.TOTAL)
        self.assertIsNone(self.training_view("?generation=2")["detail"])

    def test_benchmark_progress_cancel_exclusion_and_history(self):
        path = "/api/benchmarks"
        self.restart(Path("fake"))
        ready = Event()

        def run(root, config, progress, cancelled):
            progress(1, 200, dict(network=4, seed="SPIRETEST1", draw_seed=1, steps=6,
                                  targeted_plays=2, card_taken=None, enemy_points=1, first_won=False,
                                  second_won=None, fights=[dict(hp=0)]))
            ready.set()
            cancelled.wait(5)
            raise InterruptedError

        with patch("src.benchmark.run_isolated", side_effect=run):
            self.assertEqual(self.post("{}", path), (201, {"id": 1}))
            self.assertTrue(ready.wait(5))
            self.assertEqual(self.request(path)[1]["active"], 1)
            self.assertEqual(self.post("{}", path)[0], 409)
            self.assertEqual(self.post('{"seed":1,"generations":1}')[0], 409)
            self.assertEqual(self.post("{}", path + "/2/cancel")[0], 409)
            self.assertEqual(self.post("{}", path + "/1/cancel")[0], 201)
            self.wait_for_worker()
        self.restart(Path("fake"))
        run = self.request(path + "/1")[1]["run"]
        self.assertEqual(run["status"], "cancelled")
        self.assertEqual(run["cases"][0]["enemy_points"], 1)
        self.assertIsNone(run["cases"][0]["second_won"])
        self.assertEqual(self.request()[1]["runs"], [])
        self.assertEqual(self.post("{}", path + "/1/cancel")[0], 409)

    def test_benchmark_full_fixture_and_reject_duplicate_and_incomplete_history(self):
        path = "/api/benchmarks"
        self.restart(Path("fake"))

        def run(root, config, progress, cancelled):
            i = 0
            for seed in config["seeds"]:
                for draw in config["draws"]:
                    for network in config["networks"]:
                        i += 1
                        progress(i, 200, dict(network=network, seed=seed, draw_seed=draw, steps=50,
                                              targeted_plays=10, card_taken="TREMBLE", enemy_points=4,
                                              first_won=True, second_won=True, fights=[dict(hp=60), dict(hp=20)]))
            return {key: "a" * 64 for key in config["seeds"]}

        with patch("src.benchmark.run_isolated", side_effect=run) as worker:
            self.assertEqual(self.post("{}", path)[0], 201)
            self.wait_for_worker()
            self.restart(Path("fake"))
            worker.assert_called_once()
        run = self.request(path)[1]["run"]
        self.assertEqual(run["status"], "completed")
        self.assertEqual(len(run["cases"]), 200)
        file = self.directory / "benchmark-1.json"
        for cases in (run["cases"][:-1], [run["cases"][0]] * 200):
            file.write_text(json.dumps(run | {"cases": cases}), encoding="utf8")
            with self.assertLogs("src.benchmark", level="WARNING"):
                self.restart(Path("fake"))
            self.assertIsNone(self.request(path)[1]["run"])

    def test_benchmark_crash_and_stale_snapshot_never_restart(self):
        path = "/api/benchmarks"
        self.restart(Path("fake"))
        with patch("src.benchmark.run_isolated", side_effect=RuntimeError("secret")):
            with self.assertLogs("src.benchmark", level="ERROR"):
                self.assertEqual(self.post("{}", path)[0], 201)
                self.wait_for_worker()
        run = self.request(path)[1]["run"]
        self.assertNotIn("secret", str(run))
        self.assertEqual(run["status"], "failed")
        file = self.directory / "benchmark-1.json"
        file.write_text(json.dumps(run | {"status": "running"}), encoding="utf8")
        with patch("src.benchmark.run_isolated") as worker:
            self.restart(Path("fake"))
            self.assertEqual(self.request(path)[1]["run"]["status"], "interrupted")
            worker.assert_not_called()
