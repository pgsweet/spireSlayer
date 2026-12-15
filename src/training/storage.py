"""Keep the last complete offline artifact if a write is interrupted."""

import os
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile


def unique_fields(pairs):
    """Reject ambiguous observations rather than letting the last key win."""
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("Duplicate JSON field")
    return obj


@contextmanager
def atomic_output(path: Path):
    temp = NamedTemporaryFile(dir=path.parent, delete=False)
    try:
        with temp:
            yield temp
            temp.flush()
            os.fsync(temp.fileno())
        os.replace(temp.name, path)
    except BaseException:
        Path(temp.name).unlink(missing_ok=True)
        raise
