import json
import unittest
from http.client import HTTPConnection
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Thread
from unittest.mock import patch

from src import dashboard
from src.training.evolution_smoke import Rates, model_config


class DashboardTests(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.directory = root / "history"
        self.web = root / "web"
        self.web.mkdir()
        self.start_server()

    def start_server(self):
        self.server = dashboard.DashboardServer(0, directory=self.directory, web=self.web)
        thread = Thread(target=self.server.serve_forever, args=(0.01,), daemon=True)
        thread.start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(thread.join, 5)
        self.addCleanup(self.server.shutdown)
        self.origin = f"http://127.0.0.1:{self.server.server_port}"

    def restart(self):
        self.server.shutdown()
        self.server.server_close()
        self.start_server()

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

    def post(self, body, **headers):
        defaults = {"Origin": self.origin, "Content-Type": "application/json; charset=utf-8"}
        return self.request(method="POST", body=body, **(defaults | headers))

    def wait_for_worker(self):
        worker = self.server.runs.worker
        worker.join(10)
        self.assertFalse(worker.is_alive())

    def test_static_allowlist_and_host(self):
        for name in ("index.html", "app.js", "style.css", "icons.svg", "inter.woff2"):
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

    def test_other_port_cannot_claim_live_history(self):
        with self.assertRaises(OSError):
            with dashboard.DashboardServer(0, directory=self.directory):
                pass
