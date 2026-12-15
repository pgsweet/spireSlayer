"""Opt-in parity check for the reviewed upstream Python projection, no native host."""

import ast
import hashlib
from pathlib import Path
import runpy

from src.training.divine import REVISION, SUPPORTED_BUILD, read_turn
from tests.test_divine import example


SOURCE = Path("runs/vendor/divine-sts2/python/sts2_native_sim")
PROJECTION_SHA256 = "1d5e73a5ed3ba081371172ea272d95dc09cacd2cde557dc80d21d062f209126b"


def main():
    projection = SOURCE / "observations.py"
    if not projection.is_file():
        raise SystemExit(f"Missing optional divine-sts2 checkout at {SOURCE}, expected {REVISION}")
    content = projection.read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(content).hexdigest() != PROJECTION_SHA256:
        raise SystemExit("Unreviewed observations.py; refusing to run it")

    # Read the pin as a literal; importing the package would also load worker code.
    tree = ast.parse((SOURCE / "cli.py").read_text(encoding="utf-8"))
    builds = [ast.literal_eval(node.value) for node in tree.body
              if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)
              and node.targets[0].id == "SUPPORTED_BUILD"]
    if builds != [SUPPORTED_BUILD]:
        raise SystemExit("Upstream build pins differ")

    project = runpy.run_path(str(projection))["extract_agent_observation"]
    native = example()
    expected = read_turn(native)
    projected = project({"observation": native})
    if projected["run"]["seed"] != "MASKED" or read_turn(projected) != expected:
        raise AssertionError("Synthetic turn changed during projection")
    print("OK: upstream pins and synthetic turn projection. No game or worker tested.")


if __name__ == "__main__":
    main()
