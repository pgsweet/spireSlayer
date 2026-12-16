"""Opt-in native equivalence check. Requires OS isolation just like check_linked."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

from tests.check_divine_battle import run_worker
from tests.check_divine_catalog import RUNS, verified_runtime
from tests.check_linked import diagnostic
from tests.check_linked_build import build, verify_sources
from tests.linked_diagnostic import SEEDS


def check(root):
    engine, dll = verified_runtime(root)
    # Exercise both seeds, both losses, a skip and a take. No second rewards.
    cases = [
        dict(seed=SEEDS[0], network=0, draw_seed=42, phased=True),
        dict(seed=SEEDS[1], network=0, draw_seed=0, phased=True),
        dict(seed=SEEDS[0], network=4, draw_seed=42, phased=True),
        dict(seed=SEEDS[1], network=0, draw_seed=42, phased=False),
    ]
    with TemporaryDirectory(dir=RUNS, prefix="reuse-") as temp:
        directory = Path(temp)
        build(directory)

        def worker(fn, *, batch=False):
            verify_sources(directory)
            return run_worker(engine, dll, directory / "src/Sts2.NativeSim.GodotHost", fn, batch=batch)

        refs = [worker(lambda call: diagnostic(call, **opts)) for opts in cases]

        def compare(call):
            for i in (0, 1, 2, 3, 3, 2, 1, 0):
                diagnostic(call, reference=refs[i], **cases[i])

        worker(compare, batch=True)

        def interrupt(call):
            def reset_again(method, params=None):
                result = call(method, params)
                if method == "run_reset":
                    call(method, params)
                    raise AssertionError("Active trial reset was accepted")
                return result
            diagnostic(reset_again, **cases[0])

        try:
            worker(interrupt, batch=True)
        except RuntimeError as exc:
            if "Expected a fresh or completed linked trial" not in str(exc):
                raise
        else:
            raise AssertionError("Missing reset refusal")
        print("Eight reused trials matched fresh traces; mid-trial reset rejected.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--isolated-simulator", type=Path, required=True)
    check(parser.parse_args().isolated_simulator)
