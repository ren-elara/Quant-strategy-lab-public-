#!/usr/bin/env bash
# Reproducible research pipeline; never enables live trading or clears a latch.
set -euo pipefail

lab_root="${QUANT_LAB_ROOT:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)}"
cd -- "$lab_root"
setup_only=false
if [[ "${1:-}" == "--setup-only" ]]; then
  setup_only=true
  shift
fi
if [[ ! -f research/PLAN.md || ! -f requirements.lock ]]; then
  printf '%s\n' 'Set QUANT_LAB_ROOT to the quant-strategy-lab repository.' >&2
  exit 1
fi

# Public data needs no credentials. Disable tracing before optional sourcing.
set +x
if [[ -r "$HOME/.secrets/env.sh" ]]; then
  set -a
  source "$HOME/.secrets/env.sh"
  set +a
fi
if [[ ! -x .venv/bin/python ]]; then
  python3 -m venv .venv
fi
# Avoid network/pip on a repeated run with the exact lock already installed.
if ! .venv/bin/python - <<'PY'
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
for line in Path("requirements.lock").read_text().splitlines():
    line = line.strip()
    if not line or line.startswith("#"):
        continue
    name, wanted = line.split("==", 1)
    try:
        installed = version(name)
    except PackageNotFoundError:
        raise SystemExit(1)
    if installed != wanted:
        raise SystemExit(1)
PY
then
  .venv/bin/python -m pip install -r requirements.lock
fi

if [[ "$setup_only" == true ]]; then
  printf '%s\n' 'Environment ready; research workflow not run.'
  exit 0
fi

.venv/bin/python -m data.ingest_archive "$@"
# The full runner also needs the legacy BTC/ETH caches. Preserve existing
# evaluation windows; fetch only if a required input cache is absent.
for market in BTC ETH; do
  for interval in 1m 15m; do
    if [[ ! -f "data/${market}-USDT_${interval}.csv.gz" ]]; then
      .venv/bin/python -m data.fetch_data
      break 2
    fi
  done
done
.venv/bin/python -m pytest -q
.venv/bin/python -m backtest.runner
.venv/bin/python -m dashboard.generate
