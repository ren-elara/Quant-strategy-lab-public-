"""Structured decision-cycle telemetry; snapshots are replace-atomic JSON."""
import json
import logging
import os
from pathlib import Path

from config.schema import RuntimeConfig
from portfolio.accounting import timestamp
from portfolio.io import atomic_json

LOG = logging.getLogger(__name__)


def write_snapshot(folder, at, cycle_id, *, equity, exposure, gate_states,
                   data_freshness_seconds, state, config=None, **extra):
    config = config or RuntimeConfig()
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    snapshot = {"timestamp": timestamp(at), "cycle_id": cycle_id, "state": state,
                "equity": equity, "exposure": exposure, "gate_states": gate_states,
                "data_freshness_seconds": data_freshness_seconds, **extra}
    # Validate before replacing either file or appending the structured log.
    encoded = json.dumps(snapshot, allow_nan=False, sort_keys=True)
    atomic_json(folder / config.metrics_filename, snapshot)
    atomic_json(folder / config.heartbeat_filename,
                {k: snapshot[k] for k in ("timestamp", "cycle_id", "state")})
    with (folder / config.log_filename).open("a") as stream:
        stream.write(encoded + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    LOG.info(encoded)
    return snapshot
