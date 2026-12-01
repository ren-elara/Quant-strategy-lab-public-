"""Persistent cache for deterministic strategy indicator frames."""
from __future__ import annotations

import hashlib
import inspect
import json
import os
import pickle
from functools import partial
from pathlib import Path

import pandas as pd


def _canonical(value):
    if isinstance(value, dict):
        return {str(key): _canonical(item) for key, item in sorted(value.items(), key=lambda pair: str(pair[0]))}
    if isinstance(value, (tuple, list)):
        return [_canonical(item) for item in value]
    if hasattr(value, "item"):
        try:
            return _canonical(value.item())
        except (TypeError, ValueError):
            pass
    if isinstance(value, Path):
        return str(value)
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return repr(value)


def _file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _frames_hash(frames):
    digest = hashlib.sha256()
    for name, frame in sorted(frames.items()):
        digest.update(name.encode())
        digest.update(json.dumps({"columns": list(frame.columns),
                                  "dtypes": [str(dtype) for dtype in frame.dtypes],
                                  "shape": frame.shape}, sort_keys=True).encode())
        values = pd.util.hash_pandas_object(frame, index=True).to_numpy(copy=False)
        digest.update(values.tobytes())
    return digest.hexdigest()


def cached_signal(module, frames, *, parameters, options, compute, cache_dir):
    """Cache a plugin's completed-bar indicator/signal frame by all its inputs."""
    module_path = getattr(module, "__file__", None)
    if module_path is None or not Path(module_path).is_file():
        return compute()

    builder = module.build_signal
    function = builder.func if isinstance(builder, partial) else builder
    source_path = inspect.getsourcefile(function) or module_path
    module_directory = Path(module_path).resolve().parent
    dependencies = [Path(source_path), Path(__file__).with_name("causal.py"),
                    Path(__file__).with_name("regime.py"),
                    module_directory / "common.py", module_directory / "multitimeframe.py"]
    identity = {
        "version": 1,
        "module": module.__name__,
        "sources": {str(path.resolve()): _file_hash(path) for path in dependencies
                    if path.is_file()},
        "builder": f"{getattr(function, '__module__', '')}.{getattr(function, '__qualname__', type(function).__name__)}",
        "partial_args": _canonical(builder.args) if isinstance(builder, partial) else [],
        "partial_keywords": _canonical(builder.keywords) if isinstance(builder, partial) else {},
        "parameters": _canonical(parameters),
        "options": _canonical(options),
        "data": _frames_hash(frames),
        "pandas": pd.__version__,
    }
    cache_key = hashlib.sha256(json.dumps(identity, sort_keys=True, default=str).encode()).hexdigest()
    cache_path = Path(cache_dir) / "indicators" / f"{cache_key}.pkl"
    if cache_path.exists():
        try:
            result = pd.read_pickle(cache_path)
            if isinstance(result, pd.DataFrame):
                return result
        except (OSError, EOFError, ImportError, AttributeError, ValueError,
                pickle.UnpicklingError):
            pass

    result = compute()
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = cache_path.with_name(f"{cache_path.name}.{os.getpid()}.tmp")
    try:
        result.to_pickle(temporary)
        os.replace(temporary, cache_path)
    finally:
        temporary.unlink(missing_ok=True)
    return result
