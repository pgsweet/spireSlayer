"""Windows dashboard bridge: build normally, run native simulations at low integrity only."""

import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Event, Thread

from tests.check_divine_catalog import RUNS
from tests.check_linked import linked_executor
from tests.check_linked_build import build
from tests.check_linked_population import evaluate


def _restrict(root, scratch):
    import pywintypes
    import win32api
    import win32con
    import win32file
    import win32security as security

    token = security.OpenProcessToken(win32api.GetCurrentProcess(),
                                      win32con.TOKEN_QUERY | win32con.TOKEN_ADJUST_DEFAULT)
    low = "S-1-16-4096"
    security.SetTokenInformation(token, security.TokenIntegrityLevel,
                                 (security.ConvertStringSidToSid(low), 32))
    sid, _ = security.GetTokenInformation(token, security.TokenIntegrityLevel)
    if security.ConvertSidToStringSid(sid) != low:
        raise RuntimeError("Low integrity required")

    # Request FILE_ADD_FILE on existing directories only. Never write a probe to a save.
    def can_create(directory):
        try:
            handle = win32file.CreateFile(str(directory), 0x0002, 7, None,
                                          win32con.OPEN_EXISTING, win32con.FILE_FLAG_BACKUP_SEMANTICS, None)
        except pywintypes.error as exc:
            if exc.winerror == 5:
                return False
            raise
        handle.Close()
        return True

    saves = Path(os.environ["APPDATA"]) / "SlayTheSpire2"
    if not can_create(scratch) or any(can_create(p) for p in (root, saves, RUNS)):
        raise RuntimeError("Unexpected simulator directory permissions")


def _child(root, directory, scratch, config):
    _restrict(root, scratch)
    execute = linked_executor(root, directory, scratch=scratch)
    stopped = Event()

    def monitor():
        # EOF covers an unexpected dashboard shutdown as well as explicit cancellation.
        os.read(0, 1)
        stopped.set()

    Thread(target=monitor, daemon=True).start()

    def progress(index, total, case):
        print(json.dumps([index, total, case], allow_nan=False), flush=True)

    try:
        report = evaluate(execute, networks=config["networks"], draws=config["draws"],
                          workers=config["workers"], progress=progress, cancelled=stopped.is_set)
    except InterruptedError:
        if stopped.is_set():
            return
        raise
    print(json.dumps(report["opening_sha256"]), flush=True)


def run_isolated(root, config, progress, cancelled):
    if os.name != "nt":
        raise RuntimeError("Benchmark requires Windows")
    with TemporaryDirectory(dir=RUNS, prefix="linked-") as build_dir, \
            TemporaryDirectory(dir=RUNS, prefix="profiles-") as scratch:
        build(Path(build_dir))
        if cancelled.is_set():
            raise InterruptedError
        # Only the empty, per-batch profile directory inherits a low write label.
        subprocess.run([str(Path(os.environ["SystemRoot"]) / "System32/icacls.exe"),
                        scratch, "/setintegritylevel", "(OI)(CI)L"], check=True,
                       stdout=subprocess.DEVNULL, timeout=10)
        command = [sys.executable, "-B", "-m", "src.benchmark_worker", str(root.resolve()),
                   build_dir, scratch, json.dumps(config)]
        with subprocess.Popen(command, cwd=RUNS.parent, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                              creationflags=subprocess.CREATE_NO_WINDOW) as child:
            hashes = None
            try:
                for line in child.stdout:
                    if cancelled.is_set():
                        raise InterruptedError
                    message = json.loads(line)
                    if isinstance(message, list):
                        progress(*message)
                    else:
                        hashes = message
            finally:
                child.stdin.close()
                try:
                    child.wait(timeout=45)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait()
                    raise
            if child.returncode or not hashes:
                raise RuntimeError("Restricted benchmark process did not complete")
            return hashes


if __name__ == "__main__":
    _child(*(Path(arg) for arg in sys.argv[1:4]), json.loads(sys.argv[4]))
