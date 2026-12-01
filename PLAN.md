# BTC-USDT multi-strategy revenue plan

## Objective and evidence

Build on this lab toward positive **net live P&L**, with BTC-USDT as the only
market; profitability is a hypothesis, not an established property. Keep
plugins 01–05 as research baselines. Implement 06–09 below only after their
interfaces and preregistered evaluations are ready. This task implements the
regime indicator, not these plugins, timeframe downloads, or live execution.

The existing `LEADERBOARD.md` records fee-dominated 1m backtests: BTC 1m OOS
RSI/z-score has PF 0.026 and −74.717% return at base costs; its stress result
falls to PF 0.002. Base round-trip fees alone cost 20 bps; adding modeled
slippage makes 30 bps, versus 60 bps under stress. Frequent small reversals
cannot clear that hurdle. These results do not establish a universal absence
of 1m edge. Use 15m/1h/4h decisions to reduce turnover and target larger moves;
retain 1m data for fills, stop collisions and execution replay. Higher
timeframes still need positive net expectancy under realistic costs.

## Engineering sequence

1. **Data:** extend `data/fetch_data.py`'s validated 1m aggregation loop to
   output 15m, 1h and 4h OHLCV with rules first/max/min/last/sum. Explicitly use
   UTC midnight origin, left-closed, open-time labels, intervals 15/60/240
   minutes. Require exactly that many contiguous source bars per bucket;
   reject gaps, duplicates and partial live buckets. Validate/cache each output
   and record rows, interval, venue, instrument and coverage in the manifest.
   A bar stamped 00:00 is available at 01:00 on 1h, or 04:00 on 4h. Join
   timeframes backward on **availability time**, never their opening labels.
   Test boundary OHLCV/counts, missing minutes and unfinished-bucket exclusion.
   Scope the new revenue runner to BTC; preserve legacy ETH baseline outputs.
2. **Regimes:** use `indicators/regime.py:classify_regime(H,L,C)` on completed
   1h candles: ADX(14) >=25 means trend; direction is Wilder(14) +DM > −DM
   for `trend_up`, otherwise `trend_down`. Non-trend bars are `chop_highvol`
   if RV percentile >=0.75, otherwise `chop_lowvol`. RV is population std of
   the last 24 log returns. Percentile is the fraction of the preceding 720
   RV estimates strictly below current RV; ties do not count. Trend takes
   precedence over RV. All diagnostics must be ready; warm-up/zero-range ADX
   histories have no regime and allow no entries. No centered windows,
   negative shifts, backfills or full-sample normalization. Use 4h EMA(50)
   as a separate slow direction filter for 06. All strategies share the last
   available 1h regime, including 07 on 15m; do not infer a regime from an
   unfinished 1h candle. If classifying other timeframes independently, map
   RV/reference lengths to 96/2880 bars on 15m and 6/180 on 4h.
3. **Interfaces and replay:** add plugin metadata for required timeframe/data,
   explicit close intents, time exits and eligibility masks to `build_signal`.
   A zero signal currently only prevents entries; it does not close a position.
   Extend `backtest/runner.py` before relying on regime/health exits. Give 09
   a portfolio interface rather than forcing multiple sleeves into the current
   single-position simulator. Replay child orders on common 1m timestamps,
   with next-open fills, stop-first ambiguous bars, gaps and all costs.
   Long spot and short/perpetual trading require distinct real execution and
   accounting; current synthetic shorts omit funding and are insufficient.
4. **Validation to live:** fetch at least two years plus indicator warm-up;
   use rolling 12-month training / 3-month untouched OOS folds and a final
   untouched 3-month holdout. Freeze these rules before evaluating each fold;
   any revision starts a new untouched fold. Report net PF, expectancy,
   drawdown, turnover, counts and results by regime, with base/stress costs
   and realized funding. Bootstrap trade sequences for uncertainty; do not
   optimize on OOS. Then paper trade >=60 days and meet the evidence gates
   below before a small-capital canary. Add exchange reconciliation,
   idempotent order IDs, restart recovery, exchange-native protective stops,
   funding ledger, stale-data checks and a manual kill switch before live use.

## Common trade rules and constraints

All parameters below are fixed research defaults. Decisions use completed
bars; entries and discretionary exits fill at the next execution bar's open.
Use UTC and venue-specific BTC-USDT data; reject USD proxies for promotion.
RSI/ATR/ADX use the existing Wilder convention, z-score uses population std.
Allow one position per child, no pyramiding, no immediate same-bar reversal.
ATR at the signal close sets initial stop/target distances from actual entry.
Only tighten stops using completed bars; hard stops remain active during data
or allocator failures. Cancel unfilled entries if their eligibility disappears.
At entry, require target distance / price >2 × estimated round-trip costs;
bench rather than assuming maker fills. Model actual order type, spread,
slippage, fees and funding; retain the lab's 30/60 bps round-trip scenarios as
base/stress references, not claims about an account's actual fee tier.

Minimum frequency is an **evidence threshold**, never an instruction to force
trades. Use the latest 90 calendar days of completed OOS/shadow trades at
00:00 UTC daily; low counts leave the strategy benched and collecting shadow
evidence. Regime, health or operational ineligibility sets target exposure to
zero and closes at the next executable open; hard stops may execute earlier.

## 06 — `06_hourly_donchian_atr_breakout.py`

- **Indicators:** 1h prior-only Donchian(55) entry and Donchian(20) exit,
  ATR(14), shared 1h regime; last available 4h EMA(50).
- **Entry:** flat; long if 1h close > prior 55-bar high, regime `trend_up`,
  and completed 4h close > its EMA(50). Short if close < prior 55-bar low,
  regime `trend_down`, and 4h close < EMA(50). Strict inequalities.
- **Exit:** long closes below prior 20-bar low; short closes above prior
  20-bar high; also exit after 72 completed 1h bars or loss of the required
  directional regime. Hard stop 2 × entry ATR, fixed target 4 × entry ATR;
  tighten long stop to max(old stop, completed 1h close −2 × current ATR),
  short stop symmetrically to min(old stop, close +2 × ATR).
- **CONSTRAINTS:** trends only; >=6 closed trades per trailing 90 days.
  Bench in chop, absent/stale 4h confirmation, insufficient count, or failed
  common health gate. Exit rules remain active after benching.

## 07 — `07_lowvol_rsi_zscore_reversion.py`

- **Indicators:** 15m RSI(14), close z-score(20), SMA(20), ATR(14);
  shared completed 1h regime.
- **Entry:** only `chop_lowvol`; long if RSI <30 and z <−2; short if RSI >70
  and z >2. No averaging down. Entry also requires abs(signal close −SMA20)
  / signal close >2 × estimated round-trip costs.
- **Exit:** long when z >=0 or RSI >=50; short when z <=0 or RSI <=50;
  or after 8 completed 15m bars, or any departure from `chop_lowvol`.
  Hard stop 1.5 × entry ATR, fixed target 2 × entry ATR, no trailing stop.
- **CONSTRAINTS:** low-vol chop only; >=24 closed trades /90 days.
  Bench in either trend or high-vol chop, on insufficient fee-adjusted target
  room, inadequate count, or failed health gate. Low volatility alone does
  not imply a tradable spread after costs.

## 08 — `08_perpetual_funding_signal.py`

- **Data provenance:** Binance USDⓈ-M perpetual **BTCUSDT**, not spot candles.
  Historical public REST `GET https://fapi.binance.com/fapi/v1/fundingRate`
  supplies `symbol`, `fundingTime`, `fundingRate` and mark price. Paginate
  `startTime`/`endTime`, deduplicate `(symbol,fundingTime)`, preserve raw
  responses and record retrieval/availability timestamps. Source docs:
  <https://developers.binance.com/docs/derivatives/usds-margined-futures/market-data/rest-api/Get-Funding-Rate-History>.
  Live public mark-price stream `btcusdt@markPrice` supplies indicative rate
  `r` and next funding time `T`; archive event and receive timestamps. Source:
  <https://developers.binance.com/docs/derivatives/usds-margined-futures/websocket-market-streams/Mark-Price-Stream>.
  Indicative rates are not final settled history. Use only the last settled
  rate published/received before the decision; do not backfill a final rate
  into earlier candles. Conservatively delay historical availability to the
  first 1h decision strictly after settlement; paper validation measures any
  additional publication delay. Do not assume a fixed settlement interval.
- **Indicators/entry:** 1h perpetual OHLCV and ATR(14). Last settled rate
  >=+0.0003 (+3 bps per settlement) plus close < previous 1h low triggers a
  contrarian short, allowed in `trend_down` or either chop regime. Rate
  <=−0.0003 and close > previous 1h high triggers a long, allowed in
  `trend_up` or either chop regime. Rate must be no older than 12 hours.
- **Exit:** short when newly available settled rate <+0.0001; long when
  rate >−0.0001; also exit after 24 completed 1h bars, stale funding, or
  incompatible regime. Hard stop 2 × entry ATR, target 3 × entry ATR;
  no trailing stop. This is a directional crowding hypothesis, not a
  delta-neutral carry trade and not guaranteed funding capture.
- **CONSTRAINTS:** never fade the opposite directional trend; >=6 closed
  trades /90 days. Bench on stale/missing funding, missing perpetual bars,
  unavailable legal/venue access, or failed health/count gates. Account for
  actual signed position notional × settled rate at every settlement while
  held (positive rate: longs pay, shorts receive), with mark-price accounting,
  margin/liquidation rules and both-leg fees. Skip rather than substitute
  spot prices or synthetic short P&L. Keep gross exposure <=1× equity.

## 09 — `09_regime_router_portfolio.py`

- **Inputs/parameters:** latest completed 1h regime; child entry/exit intents;
  daily trailing OOS health; per-child risk 0.25% equity at nominal stop,
  combined open-stop risk <=0.75%, gross allocated notional <=100% equity.
  No recursive allocation to 09 itself.
- **Entry/allocation:** rebalance caps at each completed 1h bar; child entries
  still occur on their own completed timeframe. Trend: 60% to matching 06,
  20% to direction-compatible 08, 20% cash. Low-vol chop: 40% to 07, 20%
  to 08, 40% cash. High-vol chop: 10% to 08, 90% cash. Unready regime:
  100% cash. Healthy but signal-free allocations stay cash. Disabled child
  weight stays cash, without renormalizing. Never increase an open position
  just because its cap increases; trim next open when a cap falls. Keep
  separate sleeve ledgers, reconcile net exchange exposure, and charge costs
  to actual net orders without hiding opposing sleeve risk.
- **Health on/off:** at each 00:00 UTC evaluate only closed trades available
  strictly before then: most recent 30 OOS trades within 365 days, >=20
  trades and >=5 losing trades, plus each child's 90-day frequency floor.
  PF = sum(positive **net** trade P&L) / abs(sum(negative net P&L)); include
  fees, slippage and funding. Initial/re-entry gate: base PF >=1.20 and stress
  PF >=1.05 on matched shadow fills. Switch off if base PF <1.00, stress
  PF <1.00, evidence/counts expire, or sleeve drawdown reaches 5% from its
  running live high-water mark. Values between off/on thresholds preserve
  existing state; unknown PF is off, never a pass. Continue frozen shadow
  execution while off; re-entry additionally requires >=20 new closed
  shadow trades since benching. Drawdown benching requires a reviewed reset;
  never reset high-water marks automatically to evade the limit. OOS health
  decisions apply prospectively; never retroactively remove losing trades.
- **Exit/stops/targets:** child rules supply price stops and targets; the
  router cannot widen them. Zero weight/health-off closes that sleeve next
  open. Cancel entries and flatten the portfolio on 2% UTC daily equity loss
  or 8% drawdown from portfolio high-water mark; latch off for review. Stale
  market data (>2 minutes past a required 1m close) or failed reconciliation
  blocks entries immediately and invokes the execution incident procedure.
- **CONSTRAINTS:** route only into regime-eligible healthy children; no forced
  minimum router turnover. Require >=20 portfolio closed child trades /90
  days for promotion, plus child evidence gates; otherwise remain paper/cash.
  Bench the entire router on risk trips, missing regime/account state, or
  inadequate combined OOS/stress evidence. 09 is a portfolio controller, not
  an independent alpha stream; do not double-count child and router P&L.
