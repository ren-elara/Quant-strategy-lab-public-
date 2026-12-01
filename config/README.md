# Execution and runtime configuration

`config.schema` is dependency-free. `Config.from_mapping(mapping)` rejects unknown
fields and invalid types/ranges before execution. Constructors validate too.
`Config.to_mapping()` returns a serializable snapshot. Portfolio journals freeze
this snapshot and the correlation map; recovery rejects changed settings.
There is no implicit environment-variable override or live-trading toggle.
Legacy strategy/backtest constants remain frozen in their original modules.

## Asset registry interoperability

Workstream A owns `config/assets.yaml`: its version-1 registry uses an `assets`
**mapping**, plus source/provenance/validation metadata. Do not replace it with
the execution schema's asset list. Load it with `data.assets.load_assets()` and
pass the result to `Config.from_asset_catalog(...)` when registry integration is
wanted. The adapter preserves the registry, enables spot only by default, and
requires an explicit instrument selection to enable a configured perpetual:

```python
from config import Config
from data.assets import load_assets

config = Config.from_asset_catalog(
    load_assets(), instruments={"BTC": ("spot", "perpetual")}
)
# Execution aliases BTC:spot and BTC:perpetual share risk_asset="BTC".
# Supply separate validated bars for each alias; do not reuse spot as perp data.
```

For execution-specific settings, `Config.from_mapping` takes optional `risk`,
`execution`, `runtime` mappings and an `assets` list. Each asset is explicitly
configured; the default empty list cannot execute orders. Use separate symbols
for spot and perpetual contracts sharing an underlying. `risk_asset` groups both
under the same asset exposure cap. To override adapter defaults, construct a
`Config` with explicitly validated `AssetConfig` objects (or `dataclasses.replace`
on those frozen objects). Registry source names never silently set leverage.

## Every additive configuration knob

Ratios are fractions, bps are 1/10,000, timestamps are timezone-aware UTC, and
notional/margin/equity use the same quote currency. No FX conversion is inferred.

| RiskConfig field | Default | Meaning / validation |
| --- | --- | --- |
| initial_equity | 100000 | Positive finite shared starting collateral |
| max_gross_exposure | 1 | Positive gross notional / portfolio equity cap |
| max_asset_exposure | 1 | Positive gross notional / equity cap per risk_asset |
| max_strategy_exposure | 1 | Positive gross notional / equity cap per strategy |
| max_correlated_exposure | 1 | Positive combined notional / equity cap per correlation component |
| correlation_threshold | 0.8 | Absolute correlation edge threshold, inclusive, in [0,1] |
| unknown_correlation | 1 | Missing pair fallback in [-1,1]; default treats unknown assets as correlated |

| AssetConfig field | Default | Meaning / validation |
| --- | --- | --- |
| symbol | required | Nonempty execution market key; unique within Config |
| instrument | spot | `spot` or `perpetual`; spot cannot be shorted |
| leverage | 1 | Finite >=1; spot must equal 1 |
| maintenance_margin_rate | 0.005 | Fraction in (0,1]; maintenance plus liquidation fee must be below initial margin fraction |
| liquidation_fee_bps | 50 | Finite [0,10000]; charged in addition to execution fee on liquidation |
| quantity_step | 0.000001 | Positive base-quantity lot increment; fills round down |
| min_quantity | 0.000001 | Positive minimum base quantity for a fill |
| risk_asset | null | Optional nonempty underlying group; null uses symbol |

| ExecutionConfig field | Default | Meaning / validation |
| --- | --- | --- |
| fee_bps | 10 | Finite [0,9999] fee per side |
| slippage_bps | 5 | Finite [0,9999] adverse market slippage per side |
| participation_rate | 0.1 | Fraction in (0,1] of base-asset bar volume shared by all voluntary fills in that market |
| funding_interval_hours | 8 | Fixed integer 8; UTC 00:00/08:00/16:00 schedule |
| interval | 1m | Nonempty dashboard ledger identity; execution bars are always 1 minute |
| scenario | base | Nonempty dashboard ledger scenario identity |

| RuntimeConfig field | Default | Meaning / validation |
| --- | --- | --- |
| poll_seconds | 30 | Positive finite polling delay; paper CLI requires >=1 |
| stale_after_seconds | 120 | Positive maximum age since newest execution bar became available |
| reconnect_initial_seconds | 1 | Positive first failed-cycle retry delay |
| reconnect_max_seconds | 60 | Positive exponential retry ceiling, >=initial |
| warmup_cycles | 1 | Integer >=1 successful fresh cycles before RUNNING |
| signal_balance_usd | 100000 | Positive quote-currency balance used for signal-size suggestions; it does not fund or authorize orders |
| heartbeat_filename | heartbeat.json | Basename for atomic liveness snapshot |
| metrics_filename | metrics.json | Basename for atomic dashboard metrics snapshot |
| log_filename | telemetry.jsonl | Basename for append-only JSON decision-cycle records |

Runtime filenames must be distinct and cannot overwrite state.json,
lifecycle.json or orders.jsonl. `PaperRunner(..., runtime_config=RuntimeConfig(...))`
uses runtime settings; `bot.paper --poll-seconds N` controls the command's delay.

## Explicit call-level controls

`Portfolio(folder, config, kill_switch_path=..., correlations=...)` defaults to
`folder/kill_switch`. When exports are in a separate run directory and the
dashboard writes the repository latch, explicitly pass `ROOT / "kill_switch"`.
Correlation keys are unordered `(risk_asset_a, risk_asset_b)` pairs (or `a|b`);
values must be finite [-1,1]. Supply correlations estimated only from observations
available before the run/decision; the engine never estimates from future bars.
The map is fixed for a journal. Connected components of edges above the absolute
threshold share a cap. Opposing legs and negative correlations do not net gross
risk or manufacture capacity.

## Signal and exchange boundary configuration

RuntimeConfig.signal_balance_usd sets the balance used only for suggested
signal sizing. It does not fund an account or enable routing. The paper runner
evaluates the 06/07/08 plugin outputs and writes deduplicated entry alerts to
paper/signals.jsonl; capability checks fail when a strategy has no reviewed
card.

config/exchange.yaml is a version-1 connection design with separate
credentials.read_only and credentials.trade environment-variable references.
It defaults to auto_trading_enabled: false and dry_run: true. Never put key
material in YAML or logs. When local secrets are used, export them from
~/.secrets/env.sh; the application never reads or prints that file itself.
The auto executor is currently an authorization/dry-run stub and cannot submit
orders, even if the configuration is changed. It fails closed on missing
graduation evidence, capability cards, current daily P&L, or a present
kill-switch latch.

config/notifications.example.yaml enables the console alert transport and
provides environment-variable names for optional webhook and Telegram
placeholders. Only console delivery is implemented; enabling a stub raises an
explicit not-implemented error.

`MarginEngine.submit(order_id, symbol, strategy, quantity, at, position_id=None,
reduce_only=False, stop=None, target=None)` uses caller-stable unique IDs, signed
entry quantities, and absolute positive reduce-only quantities. The default
position ID is the order ID. Only slices of the same entry order add to a
position. Stops/targets are optional positive absolute prices. New orders first
become eligible one minute after `at`. Reduce-only orders reference a matching
open position and cannot reverse it. Identical repeated IDs are idempotent;
changed intent under an existing ID is rejected.

`MarginEngine.step(at, bars, funding=None, gates=None, cycle_id=None)` consumes
one completed contiguous minute. `bars` maps execution symbols to finite positive
OHLC and nonnegative base-asset Volume. All open/pending markets need bars.
`funding` maps perpetual symbols to actual settlement rates in [-1,1]; required
at boundaries while already held. New boundary-open entries pay next settlement.
`gates=None` adds no strategy gate; a mapping enables only explicitly true
strategies and cancels other entry remainders. It never disables protective exits.
`cycle_id` optionally supplies the JSON correlation ID, otherwise a UUID is used.

`simulate_portfolio(frames, intents, folder, config=..., funding=...,
correlations=..., kill_switch_path=...)` provides aligned replay; funding is a
mapping of execution symbol to aware-indexed settlement-rate Series. Intents
are `submit` keyword dictionaries. It holds the portfolio single-writer lock.
For incremental use, hold `portfolio.portfolio_lock(folder)` across construction
and every mutation. Do not run two portfolio writers in one directory.

The fill model is linear quote-settled isolated margin, not exchange-tier,
inverse-contract, cross-margin, order-book, insurance-fund or ADL emulation.
Funding debits/credits cash and isolated margin. The liquidation trigger solves
`margin + q*(mark-entry) = abs(q)*mark*(maintenance + liquidation_fee)`.
Liquidation gaps execute at the adverse opening price; losses may exceed the
isolated initial margin. Protective fills bypass participation limits, which
models urgent execution without asserting real liquidity. Stops encountered
before the liquidation threshold win; adverse stop/liquidation paths precede
ambiguous targets. Unfilled entries remain pending until filled, cancelled,
benched, killed, or closed by protection; margin/risk-blocked decisions are logged.

Entry caps are checked against prospective equity after fees and adverse entry
slippage, using market marks rather than fill prices for other positions. An
entry whose absolute stop/target is already crossed at its executable open is
cancelled (`protective-level-crossed`); it cannot generate an impossible stop
fill. New orders cannot be backdated behind the execution cursor or inserted
into an interrupted minute before recovery completes.
