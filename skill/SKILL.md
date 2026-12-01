---
name: quant-strategy-lab
description: Use when running or verifying this crypto strategy lab.
---

# Quant Strategy Lab

Work from the repository root containing `research/PLAN.md`. Read that plan
before changing strategy or promotion rules. Plugins 01–05 and ETH are legacy
research baselines; 06–08 are BTC revenue hypotheses. Plugin 09 is specified
as a portfolio controller, not an additional alpha stream. Independent
benchmark accounts must never be presented as a combined portfolio.

## Environment

Use Python 3.12+ and the repository virtual environment. For deployment-local
secrets, follow the optional `~/.secrets/env.sh` convention: source it only if
readable, export its assignments, and never print it, enable shell tracing,
copy credentials into reports, or commit secrets. Public data commands need
no exchange credentials. Loading credentials does not enable live trading.

```bash
if [ -r "$HOME/.secrets/env.sh" ]; then
  set -a
  . "$HOME/.secrets/env.sh"
  set +a
fi
python3 -m venv .venv  # first setup only; retain an existing environment
.venv/bin/python -m pip install -r requirements.lock
source .venv/bin/activate
```

## Fetch and ingest

Fetch validated public daily archives/caches with an explicitly frozen
exclusive UTC end date when reproducing an evaluation:

```bash
python -m data.fetch_data --end YYYY-MM-DD
# Or use the downloader's default complete historical window:
python -m data.fetch_data
```

For long BTC history, place genuine monthly Binance spot ZIPs named
`BTCUSDT-1m-YYYY-MM.zip` in `data/archive/`, then run:

```bash
python -m data.ingest_archive
# Optional preregistered UTC day boundary (choose before evaluation):
python -m data.ingest_archive --archive-dir /path/to/monthly-zips --split YYYY-MM-DDT00:00:00+00:00
```

Ingestion writes `data/history/` and `data/manifest.json`; it does not replace
legacy daily caches. Reject missing/overlapping months, minute gaps,
duplicates, invalid OHLCV and incomplete aggregates. Check source checksums,
venue, instrument, intervals, coverage and split in the manifest. Preserve
the 15m/1h/4h complete-bar availability convention; do not repair gaps with
fabricated prices. A USD proxy cannot qualify BTC-USDT for promotion.

## Backtest and benchmark

```bash
python -m pytest -q
python -m backtest.runner
# BTC-only updates preserve existing ETH benchmark rows:
python -m backtest.runner --symbol BTC
python -m dashboard.generate
```

The runner overwrites `benchmark_results.csv`, `LEADERBOARD.md` and, when BTC
is run, `shadow_trades.csv` and `health_gates.csv`. Preserve preregistered
evidence separately before rerunning. Legacy and long-history revenue
windows differ; read the leaderboard/manifest rather than pooling them as a
single study. The implemented long-history evaluation is one final
three-calendar-month holdout, not the plan's rolling-fold validation.

The repeatable helper (from this repository) sets up dependencies if needed,
ingests the monthly archives, prepares any missing legacy caches, requires
tests to pass, benchmarks, then regenerates the dashboard:

```bash
bash skill/scripts/run_all.sh
# Optional ingestion arguments are forwarded unchanged:
bash skill/scripts/run_all.sh --archive-dir /path/to/monthly-zips
# Create/check the environment only:
bash skill/scripts/run_all.sh --setup-only
```

Set `QUANT_LAB_ROOT` if invoking a relocated skill. The helper stops on the
first failure and does not fetch monthly archives or start live execution.

## Verification checklist

- Run the full suite, including `tests/test_causality.py`, timeframe boundary
  tests, execution tests, funding tests and `tests/test_health.py`. Future
  candles/trades must not change earlier decisions. Use completed candles,
  backward joins on availability, next-open fills and stop-first collisions.
- Verify independent OOS shadow evidence continues while benched. Daily
  midnight gates may use only trades available strictly before evaluation;
  no IS seeding, future leakage or retrospective deletion of losses. Current
  child gates use 90-day frequency and net PF >=1; unknown PF is off. The
  more demanding PLAN 09 hysteresis, matched-stress, drawdown and re-entry
  rules are promotion requirements, not implemented capabilities.
- Keep base/stress separate: per-side fee/slippage are 10/5 bps at base and
  20/10 bps at stress (30/60 bps round trip). Check net PF, expectancy,
  drawdown, turnover, counts and regime slices after costs. Never substitute
  spot/synthetic shorts for perpetual funding/margin evidence; 08 remains
  benched until actual data, venue access and accounting exist.
- Require the plan's rolling 12-month train / 3-month untouched OOS folds,
  final untouched holdout and uncertainty analysis before promotion. Changing
  evaluated rules requires fresh untouched evidence; dashboard color is not
  a promotion decision.

## Dashboard and recorded state

```bash
python -m dashboard.generate
python -m dashboard.server --port 8765
# Open http://127.0.0.1:8765
```

`dashboard/index.html` is self-contained and can be opened offline for
inspection. Controls require the localhost server. Regeneration rereads
existing outputs; it does not fetch data or rerun a benchmark. Gate dates and
coverage are historical and must not be mistaken for a fresh market feed.
The current source files do not export current regime or live state; show
these gaps explicitly instead of inventing values. The default chart uses
separate closed-trade shadow accounts, with starting capital sourced from
the leaderboard, because summary benchmarks cannot reconstruct portfolio
equity. It excludes intratrade mark-to-market.

Optional real exports can enrich the report: `portfolio_equity.csv` must have
timezone-aware `timestamp` and finite `equity` columns; `executed_trades.csv`
must have `Symbol,Interval,Scenario,Strategy,exit,available_at,pnl,reason` like
the shadow ledger. The latter is a simulated execution ledger, not proof of
exchange fills. Do not create either file with invented observations.

## Paper/live rules and kill switch

Default to PAPER / RESEARCH. There is no live executor or live-mode toggle in
this repository; do not imply a benchmark run is paper observation in real
time. Live requires explicit authorization and **all plan evidence and risk
gates passing for at least 60 days of actual paper operation**, followed by
a small-capital canary. Also require reconciliation, idempotent orders,
restart recovery, exchange-native protective stops, funding/margin ledgers,
stale-data handling and kill-switch consumption. Missing prerequisites mean
remain paper/benched; credentials and successful tests alone are insufficient.

The dashboard's POST `/kill-switch` writes the repository-root `kill_switch`
file and refreshes the report. Presence is a persistent latch, independent
of file content, surviving regeneration/restarts; repeated clicks retain the
first incident record. POST `/regenerate` never resets it. Never clear it
automatically. A future executor must check it before every submission and
on each loop, block new entries, cancel pending entries, and flatten safely
under the incident procedure while preserving protective stops until flat.
The current marker alone does **not** cancel orders or flatten positions.
Review/reconcile an incident and obtain explicit reset authorization before
manually removing it. The helper never clears the marker or arms live mode.

## Operating manual

Task 16 adds an opt-in shared-capital `portfolio` / `backtest.margin` execution
path and hardens `bot.paper`. Legacy `backtest.runner.simulate()` remains the
same independent research simulator. The existing paper lanes remain independent
accounts. New margin code does not automatically route plugins, enable 08, or
provide an exchange order adapter. Keep PAPER / RESEARCH status.

### Startup

1. Run `.venv/bin/python -m pytest -q`. Confirm the intended state/output
   directory, kill-switch location, source data coverage and UTC clock. Preserve
   existing journals. Use one writer per directory; the paper CLI locks its
   directory. Incremental portfolio callers must hold `portfolio_lock(folder)`.
2. Validate settings through `config.schema.Config`; every new knob, default,
   unit and accepted range is documented in `config/README.md`. Workstream A's
   `assets.yaml` registry remains distinct from execution settings; use
   `Config.from_asset_catalog(data.assets.load_assets(), ...)` for the adapter.
   Perpetuals require an explicit selection and actual perpetual/funding inputs.
3. Validate the paper CLI and optional runtime config with
   `.venv/bin/python -m bot.paper --config config/paper.example.yaml --dry-run`.
   `--dry-run` validates settings and exits without network calls or state
   writes. `--version` prints the installed product version, and `--help`
   lists all options. Config files can be JSON, TOML, YAML, or YML and are
   validated through `config/schema.py`. `--poll-seconds` overrides the config
   value and must be at least one second. Use `--root PATH` to select the
   directory containing `paper/` state and the kill-switch latch. For
   public-data observation run `.venv/bin/python -m bot.paper --once`, then
   `.venv/bin/python -m bot.paper` for continuous operation.
   Inspect `paper/lifecycle.json`: INIT -> WARMUP -> RUNNING requires fresh,
   successful cycles. PAUSED blocks new entries while existing risk remains
   managed on subsequent valid bars. A kill latch enters persistent HALTED.
4. For shared-capital replay call `backtest.margin.simulate_portfolio` with
   aligned validated 1m frames, explicit completed-decision intents, a validated
   Config, and genuine settlement rates. Supply the repository-root
   `kill_switch_path` if outputs live in a separate run directory. No historical
   prices or portfolio outputs are fabricated by this runbook.

### Accounting and dashboard outputs

One portfolio balance owns all cash, concurrent positions and orders; reserves
cannot be spent twice. Equity includes marked unrealized P&L. Spot is fully
funded and cannot be shorted; perpetuals reserve isolated initial margin and
settle signed funding at UTC 00/08/16. Missing rates while held fail closed.
Voluntary partial fills share each asset's volume budget; protective liquidation,
stop and kill exits bypass that budget. Correlation caps use conservative absolute
correlation components and underlying risk groups. They do not net hedged legs.

The portfolio output directory contains:

- `orders.jsonl`: versioned, sequenced, hash-chained, fsynced order, fill,
  funding, protection, gate/cap decision and minute-phase events. Stable order
  IDs and committed phase checkpoints make interrupted-minute replay idempotent.
- `portfolio_equity.csv`: exactly `timestamp,equity`, recorded at completed
  minute availability; `position_equity.csv`: timestamp, position_id, equity.
  Position equity is cumulative allocated initial margin plus that position's
  realized/unrealized P&L, fees and funding; it is attribution, not extra cash
  and must not be summed as independent starting accounts.
- `executed_trades.csv`: exactly
  `Symbol,Interval,Scenario,Strategy,exit,available_at,pnl,reason`.
  Partial closes have separate realized slices. Detailed prices, quantities
  and position IDs remain in the order journal. Intrabar outcomes are available
  only at the next minute boundary.
- `reconcile.json`: per-position quantity and P&L residuals plus total portfolio
  equity residual. `ok` requires all residuals within 1e-7 quote/base units.
- `metrics.json`, `heartbeat.json`, `telemetry.jsonl`: each cycle has one
  correlation ID and timestamp, equity, gross exposure, gate states, data age
  and lifecycle state. The legacy paper equivalents live under `paper/` and
  explicitly identify independent accounts. Metrics are available for dashboard
  consumption; the existing dashboard renderer still reads its documented CSVs.

To display a portfolio, write its exports in the dashboard's input root (or
publish those recorded files there under your deployment procedure), then run
`.venv/bin/python -m dashboard.generate`. Never relabel independent paper or
benchmark lanes as the shared portfolio.

### Shutdown and restart recovery

Send SIGINT/Ctrl-C or SIGTERM. The CLI finishes its bounded data call/cycle,
records PAUSED/shutdown state plus heartbeat/metrics, saves paper accounts under
the writer lock, restores signal handlers, closes the client and releases the
lock. A shutdown preserves positions; it does not assert exchange flattening.
Restart with the same command and directory. Paper accounts recover their
cash, positions, gates, execution cursor and projections, then warm up again.
No bootstrap-history trades are inserted.

For portfolio recovery reopen `Portfolio(folder, same_config, ...)` under its
lock. The journal is authoritative; CSVs and reconciliation projections rebuild
without duplicating fills. If a minute was interrupted, replay that exact
minute's bars/funding/gates before advancing; changed recovery inputs and skipped
minutes are rejected. Matching order IDs return committed progress. Corrupt,
truncated or reordered journals and changed frozen config/correlations fail
closed. Archive the incident and restore a verified journal copy under operator
review; do not silently truncate a tail, reset starting capital, or overwrite
the original. An uncertain write requires reopening before any further write.

### Incident handling

Watch heartbeat age against configured poll/retry/request latency. Inspect
metrics data age and lifecycle together; a fresh heartbeat can report stale data.
A feed error preserves the last committed cursor and accounts, enters PAUSED,
and retries with bounded exponential backoff (1,2,4,...,60 seconds by default).
Fresh successful warmup cycles restore RUNNING. A manual PAUSED state requires
explicit `lifecycle.resume(aware_timestamp)`. Protective risk is managed only
when genuine valid prices are available; a stale feed is never replaced with
invented fills. Reconciliation failures, unexplained position drift, missing
funding or journal corruption require stopping new activity and investigating
source/journal evidence. These checks do not replace exchange reconciliation.

### Kill-switch drill

In an isolated PAPER/replay directory, open small simulated positions and leave
an entry partially pending. Create the configured `kill_switch` file, or use
the dashboard latch for the repository root. On the next valid minute/cycle,
verify HALTED, cancellation of pending entries, and kill-switch closes for
remaining portfolio positions at executable prices. Check orders.jsonl,
executed_trades.csv, reconcile.json, metrics and heartbeat; the latch file must
remain present. Repeat the cycle and restart to verify no duplicate fills and
continued entry blocking. The legacy paper path also consumes the latch and
closes its observed simulated positions.

HALTED is persisted independently of the marker; removing the file alone never
rearms execution. After incident reconciliation and explicit reset authorization,
stop the process, archive the journal/state, and start a separately reviewed new
session with the reconciled opening account. No HALTED -> RUNNING transition or
automatic reset is provided. This drill exercises simulated execution only; it
cannot cancel or flatten real exchange orders.

The paper CLI uses exit status 0 for a successful run, 2 for argparse/config
validation errors, 3 when another process owns the paper state lock, 4 when a
one-shot data/evaluation cycle fails, and 5 when persisted state cannot be
recovered. Continuous mode logs a failed cycle, preserves the last cursor, and
continues with bounded reconnect backoff.
