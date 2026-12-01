"""Durable JSON/CSV projections shared by execution and runtime telemetry."""
import csv
import json
import os
from pathlib import Path


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w") as stream:
        json.dump(value, stream, allow_nan=False, sort_keys=True)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def atomic_csv(path, fields, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def portfolio_lock(folder):
    """Single-writer session lock. Hold while constructing/mutating a Portfolio."""
    from contextlib import contextmanager
    import fcntl

    @contextmanager
    def acquire():
        path = Path(folder)
        path.mkdir(parents=True, exist_ok=True)
        with (path / ".portfolio.lock").open("a") as stream:
            try:
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise RuntimeError("Another portfolio writer holds this directory") from exc
            try:
                yield
            finally:
                fcntl.flock(stream, fcntl.LOCK_UN)
    return acquire()
