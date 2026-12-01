# Quant Strategy Lab 1.0.0

A Python 3.12+ research and paper-observation product for causal crypto
strategies. It includes a versioned Python package, a public-data-only BTCUSDT
paper bot, a reproducible research workflow, a local evidence dashboard, and a
Hermes-compatible agent skill. The bot does not place exchange orders.

## Quick start

From a clean repository checkout:

```bash
python3 -m venv .venv && .venv/bin/python -m pip install -r requirements.lock
.venv/bin/python -m pytest -q
.venv/bin/python -m bot.paper --config config/paper.example.yaml --dry-run
.venv/bin/python -m dashboard.generate
```

See [INSTALL.md](INSTALL.md) for the one-command setup, package installation,
optional `~/.secrets/env.sh` convention, and verification steps. The same
distribution installs a `quant-paper` command. Run `bash scripts/e2e_check.sh`
for the full local validation path, including a real public-data paper cycle;
DNS failures are explicitly reported as a network-check skip.

```text
                         ┌───────────────────────────┐
 market archives ──────▶ │ validation and ingestion  │
                         └─────────────┬─────────────┘
                                       ▼
┌─────────────────┐    ┌───────────────────────────┐    ┌───────────────────┐
│ frozen strategy │───▶│ causal backtest + health  │───▶│ CSV / JSON evidence│
│ plugins         │    │ gates + fold evaluations  │    │ and research log   │
└─────────────────┘    └───────────────────────────┘    └─────────┬─────────┘
                                                                  ▼
                                                    ┌────────────────────────┐
 public BTCUSDT REST ───▶ paper bot (isolated state) │ local dashboard + skill │
                                                    └────────────────────────┘
```

## Research verdict and product limits

The research path now covers validated historical ingestion, causal indicator
and prefix checks, next-open execution with costs, shadow health gates, rolling
fold diagnostics, shared-capital replay tooling, and small-account feasibility
screens. The latest Task 22 screen recorded **0 numeric passes among 24
strategy/account/tier verdicts**: 12 were blocked from empirical assessment by
missing genuine minute perpetual trade/mark history, and 12 spot feasibility
screens failed their fixed quantitative gates. Some spot rows repeat the same
market evidence across account tiers, so the verdict count is not a count of
independent strategies. **No strategy has graduated.** See
[LEADERBOARD.md](LEADERBOARD.md) and the append-only
[research log](research/RESEARCH_LOG.md) for the full evidence and protocols.

The paper bot observes Binance BTCUSDT spot public data and writes independent
shadow/paper research accounts. It has no live executor, private API client,
perpetual accounting, or verified exchange credentials path. Synthetic short
results omit borrow and funding costs. Historical runs are retrospective and
do not replace untouched prospective validation. See [CHANGELOG.md](CHANGELOG.md)
for the 1.0.0 research summary and known limits.

## Data and chronological evaluation

The downloader defaults to the 30 complete UTC days ending yesterday at 00:00
UTC, allowing time for archive publication. To reproduce a specific run:

```bash
nohup .venv/bin/python -m data.fetch_data --end 2026-11-14 > logs/download.log 2>&1 &
```

The exclusive end date and the 21-day IS / 9-day OOS boundary are recorded in
`data/manifest.json`. Candles are stamped at their opening times. All 15-minute
candles aggregate exactly 15 validated one-minute candles; no missing bars are
filled. Cache reuse requires matching dates and complete valid data. Raw data
is gzip-compressed and ignored by Git at every size, including files >25 MB.

Providers are tried in this order: Binance daily archives (monthly archive
fallback), Coinbase Exchange, OKX history candles, Kraken. HTTP requests have
timeouts and transient-error retries. Coinbase uses a USD proxy only if the
USDT product is unavailable, and records that substitution prominently in the
manifest and leaderboard. Kraken's public endpoint normally cannot supply
30 days of minute bars; coverage validation rejects that incomplete response.
No public service can guarantee availability, and the downloader fails with
provider errors rather than silently using partial or synthetic data.

For a separate long BTC research series, place complete Binance spot monthly
`BTCUSDT-1m-YYYY-MM.zip` archives in `data/archive/`, then run:

```bash
.venv/bin/python -m data.ingest_archive
.venv/bin/python -m pytest -q
.venv/bin/python -m backtest.runner
```

Ingestion streams each CSV from its ZIP and rejects missing months, missing or
duplicate minutes (including overlapping month seams), unordered/off-grid
timestamps, and invalid OHLCV. It handles Binance's millisecond/microsecond
timestamp transition. The validated concatenation and 15m/1h/4h aggregates are
saved in `data/history/`. Aggregates use UTC midnight origin, left-closed
open-time labels, and first/max/min/last/sum over exactly 15/60/240 source bars.
`manifest.json` records `history.BTC` coverage, rows, output paths, and each
source archive's coverage and SHA-256 checksum. Source ZIPs remain unchanged.

The runner uses this history for BTC revenue plugins 06–08, defaulting to the
final three calendar months as OOS and earlier bars as indicator warm-up.
For archives 2024-11 through 2026-10, that is 2024-11-01 through 2026-11-01
exclusive, split at 2026-08-01 UTC. An explicit timezone-aware `--split` can
preregister another day boundary before evaluation. This is one holdout, not
the rolling-fold study in `research/PLAN.md`. The existing 30-day caches,
legacy 01–05 evaluation, and ETH results retain their original behavior;
daily downloads preserve history metadata. Health gates still require only
OOS shadow evidence, so warmed-up indicators do not guarantee active trades.

Each asset/timeframe has its own $100,000 account. IS and OOS start flat;
OOS indicators can use preceding IS bars for warm-up, but OOS never carries
IS positions or equity. Parameters are fixed before evaluation. This is a
single walk-forward holdout fold, not an optimized multi-fold study. The ADX
router encounters local trend/chop regimes, but a 30-day sample does not prove
robustness over multiple historical bull/bear markets. Repeat with different
`--end` dates and preserve reports separately for that research.

## Execution, sizing, and metrics

Signals use completed candles and execute at the next bar's open. ATR values
and trailing-stop updates also use completed candles only. Every entry risks
at most 1% of current equity at its nominal ATR stop, subject to a 100% notional
cap; gaps and costs can make realized losses larger. Long and synthetic short
trades are supported, with one position per run. Shorts omit borrowing/funding
costs and therefore are research approximations rather than spot execution.

Base costs are 10 bps fee plus 5 bps adverse slippage per side. Stress costs
double both to 20 and 10 bps. Stop gaps fill at the open; target gaps fill at
the target conservatively. If both stop and target are touched in one bar,
the stop wins. All exit prices include adverse slippage and fees. Positions
are liquidated at the final window close for comparable closed-trade metrics.
Plugin 02 tightens its stop using the prior close ± ATR distance; other plugins
keep their initial ATR stops and targets and can exit on opposite signals.

`benchmark_results.csv` contains 80 rows: 5 plugins × 2 assets × 2 timeframes ×
2 windows × 2 cost scenarios. It reports win rate, net return, profit factor,
daily-return annualized Sharpe (√365), maximum marked-to-market drawdown,
net-dollar expectancy per trade, and trade count. No-trade PF/Sharpe are
undefined; profitable zero-loss samples have infinite PF. Ranking pools gross
trade profit/loss across OOS runs, then uses trade-weighted win rate. The runs
overlap in time and are not an investable portfolio. A nine-day Sharpe or a
ranking with very few trades should not be treated as reliable evidence.

## Add a strategy

Create `strategies/06_your_strategy.py` with a module docstring, a `PARAMETERS`
dictionary, and `build_signal(df)`. The runner discovers numbered modules
automatically. Return a timestamp-aligned DataFrame containing:

- `signal`: −1, 0, or +1 at the completed candle.
- `atr`, `stop_distance`, and `target_distance`: causal positive price distances.
- `position_size`: volatility-adjusted exposure diagnostic from `common.size`.
  The engine calculates actual units using its risk cap and next-open price.

Use `strategies.common.result` and `size`, and the indicators in
`indicators/causal.py`. Set `PARAMETERS['trailing'] = True` for an ATR trailing
stop. Threshold values are explicit in each module; update the signal logic
and parameter dictionary together when researching a variant. Prefix tests
automatically discover new plugins. Never use centered rolling windows,
negative shifts, backfills, or full-sample normalizations.

Run `python -m pytest -q`, then `python -m backtest.runner` using the virtual
environment to regenerate the CSV and Markdown leaderboard. For sweeps, launch
the runner in the background as shown above. Keep external strategy ideas and
pre-registered hypotheses in `research/` before evaluating their OOS results.

## Tests and research limits

Tests compare every indicator and plugin against many truncated prefixes and
perturbed future candles. Execution tests cover next-open fills, prior ATR
stops, gap exits, same-candle collision policy, costs, and flat OOS starts.
These checks establish causality for the tested paths; they do not establish
profitability or eliminate every possible implementation defect. Formulas
and warm-up conventions are documented in `indicators/FORMULAS.md`.

## Dashboard and agent skill

Regenerate the self-contained report from the recorded CSVs, leaderboard and
manifest, then serve it locally for operator controls:

```bash
source .venv/bin/activate
python -m dashboard.generate
python -m dashboard.server --port 8765
# Open http://127.0.0.1:8765
```

`dashboard/index.html` also works offline for inspection. The dark report
includes market/cost filters, per-account OOS metrics, daily health-gate
evidence, recent trades and inline SVG equity with linear/log scales. The
current runner does not export a portfolio equity series, executed-trade
ledger, current regime or live runtime state. The report labels these gaps
and charts individual shadow accounts using recorded closed-trade net P&L;
it never sums overlapping benchmarks into an invented portfolio. Optional
real `portfolio_equity.csv` and `executed_trades.csv` exports are documented
in [the agent skill](skill/SKILL.md).

The stdlib server binds only to `127.0.0.1`. Its buttons POST `/regenerate`
to reread outputs and `/kill-switch` to latch the root `kill_switch` file.
The marker persists across regeneration and restarts and has no browser
reset. This research lab has no live executor consuming it; creating the
marker alone does not cancel exchange orders or flatten positions.

The Hermes-compatible [skill](skill/SKILL.md) covers environment conventions,
data ingestion, causal validation, costs, paper/live promotion requirements
and incident handling. With monthly archives present, run its complete
research workflow (stopping immediately if tests fail):

```bash
bash skill/scripts/run_all.sh
```

## Paper observation (Task 8)

From the repository root, with dependencies installed:

```bash
source .venv/bin/activate
python -m bot.paper --config config/paper.example.yaml --dry-run
python -m bot.paper --once  # one evaluation cycle, then exit
python -m bot.paper        # continuous public REST polling
```

`--config` accepts JSON, TOML, YAML, or YML and validates through
`config/schema.py`; `--poll-seconds` overrides the configured interval.
`--dry-run` validates settings without networking or writing state. `--root`
selects the state and kill-switch directory, and `--version` prints the product
version. `--help` lists all flags. Exit statuses are 0 for success, 2 for
command/config errors, 3 for an occupied state lock, 4 for a failed one-shot
data/evaluation cycle, and 5 for unrecoverable saved state.

This is PAPER only: no exchange keys, private endpoints, live orders, or live
toggle. Binance BTCUSDT spot public REST uses the data-only host with a Binance
API host fallback; other venues and USD proxies are never substituted. Closed
1h/15m candles drive 06/07, with completed 4h confirmation for 06 and completed
1m bars for next-open execution replay. Warm-up fetches 1,000 hourly bars,
1,000 quarter-hour bars and 250 four-hour bars; it starts flat and never adds
bootstrap trades to the evidence. New higher-timeframe candles are requested
only after their close. `--poll-seconds` changes the REST polling interval.

All child gates start BENCHED. Frozen shadow signals bypass only health/count
gates, keeping regime, cost-room and data restrictions. Daily gates reuse
`backtest.health.daily_health`: trailing 90-day closed shadow evidence strictly
available before 00:00 UTC, counts 6/24/6 and net PF >=1; unknown PF is off.
Only ACTIVE children enter the separate gated paper lane. Each child/lane is
an independent $100,000 account, not a combined portfolio or PLAN 09. Base
fees/slippage are 10/5 bps per side, with stop-first collisions and next-open
rule/time/health exits. 06/07 shorts remain synthetic research without borrow
or funding costs. 08's signal evaluator runs fail-closed on spot inputs and
stays BENCHED until genuine perpetual data, access and accounting exist.

Outputs are isolated from historical benchmark reports in the ignored `paper/`:

- `summary.log`: a human-readable snapshot on the first observation of each
  UTC day (as-of time, per-account equity, open positions, gates and cumulative
  closed trade counts). These are daily observation snapshots, not EOD reports.
- `shadow_trades.csv`: closed hypothetical trades, including net costs and
  availability timestamps; only this lane contributes health evidence.
- `paper_trades.csv`: closed trades from ACTIVE-gated paper accounts.
- `health_gates.csv`: daily ACTIVE/BENCHED decisions, counts, PF and reasons.
- `state.json`: atomic restart journal with open positions, cash/equity,
  completed indicator history, last replayed minute and output events. Restart
  resumes this state and recovers missing output rows without duplicating fills.

Only one CLI process can hold the state directory lock. Failed/incomplete data
blocks entries and preserves the last successful replay cursor. Recovery replays
existing stops/exits, but minutes older than two minutes cannot open positions.
The repository-root `kill_switch` latch is checked each cycle and immediately
before each simulated entry. Its presence logs a warning, blocks both shadow
and paper entries and closes existing simulated positions at the next replayed
open, with protective stop gaps taking priority. The runner never clears it.
Network outages cannot execute or flatten anything without market data; no
exchange orders exist in this runner. Stop with Ctrl-C and restart with the
same command to recover the last saved cycle.

## Rolling research loop (Task 9)

With the two-year BTC archive ingested, run frozen plugins through calendar
12-month indicator-context / 3-month OOS folds, stepping by three months:

```bash
source .venv/bin/activate
python -m research.rolling_folds --strategies 06 07
python -m pytest -q tests/test_rolling_folds.py
```

Plugin prefixes or exact module stems are accepted, including legacy baselines
on the common 1m engine. Required perpetual accounting remains benched when
unavailable. The runner preserves existing base/stress costs, risk rules and
per-fold OOS shadow-health gates. It does not fit or tune strategy parameters.

`research/fold_results.csv` has one executable result per strategy/fold/cost
scenario, explicit UTC train/OOS boundaries, net return/PF/win rate/count/
drawdown/expectancy, supplemental shadow diagnostics and rule/data hashes.
Each completed run also retains a unique snapshot in `research/runs/`.
`research/RESEARCH_LOG.md` is append-only: the protocol freeze precedes each
evaluation and the summary follows completion. It also registers exact 09–12
hypotheses. Task 10 implements 10–12 as frozen research prototypes; 09 remains
unimplemented. Replay the new variants with:

```bash
.venv/bin/python -m research.rolling_folds --strategies 10 11 12
.venv/bin/python -m pytest -q
```

10 uses hourly trend pullback reclaims with completed 4h EMA confirmation;
11 uses hourly prior-range escapes in high-volatility chop; 12 uses 4h extreme
reversals in low-volatility chop. Each retains the preregistered daily independent
shadow health gate (net PF >=1 and >=6 closes/90d). Variant 12 also supplies a
minute execution eligibility overlay, so hourly regime loss/missing data closes
positions at the next open between 4h decisions. The overlay only restricts
eligibility and cannot generate an entry. Interpretations of timing/freshness
are recorded in module docstrings and appended to the research log before replay.
Progress is recorded in `/tmp/codex_progress.md` during the task.

The last three calendar months are excluded from this loop, leaving three
rolling OOS quarters in the current history. The existing leaderboard has
already evaluated the final quarter, so it cannot serve as genuinely untouched
confirmation. These historical results are retrospective diagnostics. A change
to evaluated rules requires a new preregistration and fresh untouched evidence.
The necessary graduation gate is median base executable fold PF >1.0 and stress
executable PF >1.0 on at least 60% of all folds; unknown/no-trade PF never passes.
Synthetic shorts still omit funding/borrow; further PLAN validation applies.
