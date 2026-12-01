# Basis paper integration

`python -m bot.paper --once` observes strategy 21 in its own shadow portfolio.
`python -m bot.paper --basis-paper` also enables its paper portfolio, subject
to its independent daily gate: at least six closed shadow hedges in the prior
90 days, net PF >=1, available strictly before UTC midnight. The six-trade
floor follows the bot's existing child health convention; Task 17 supplied
no alternative paper frequency floor. Unknown health is benched. No research
trades seed this gate. Neither command sends orders or needs credentials.

Task 17 rules are fixed: >=29 bps premium base (57 stress), <=1 bp exit,
30-day time exit, equal BTC long spot/short perp, <=3% gross including entry
costs, base maker fees 10/2 bps spot/perp and adverse 1 bp slippage on every
leg fill. Negative basis entries are excluded. Funding uses actual public
settlements and marks: positive rates pay the short, negative rates debit it.
No future rate filters entries. Full maker fills remain a paper assumption;
there is no order book queue or live execution claim.

Public REST uses Binance spot `/api/v3/klines` and USD-M
`https://fapi.binance.com/fapi/v1/klines`, plus `/fapi/v1/fundingRate`.
Only completed synchronized hourly closes can signal. Execution uses the
following hourly open from an independently completed 1m candle, usually
observed one minute later. The bootstrap starts flat; a missed hourly entry
is skipped, never filled at a later guessed price. Gaps, stale candles and
invalid settlements fail closed. Historical plugin `load_cache_signals`
reads the preregistered spot/perpetual caches without writing them; its
signals require a two-leg consumer, not the directional single-price engine.
Task 17 owns fold replay and results.

**Degraded mode:** fapi DNS failures (including NameResolutionError), HTTP
failure, missing synchronized candles or invalid data skip basis evaluation
and fills. Existing legs stay on the ledger; their health is reported unknown,
with no proxy prices, forecast funding or invented liquidation. A kill switch
cannot fabricate an exit while venue prices are unavailable. On recovery,
actual settlements since entry are deduplicated and applied before exits.

`paper/basis_shadow/` and `paper/basis_paper/` each hold a separate portfolio
journal and reconciliation/export files. Both legs are a single atomic journal
bundle, share BTC risk exposure, and count gross for correlation caps without
netting. Kill switch and lifecycle block entries; kill switch or paper health
loss closes both legs on the next available paired open. Journals recover
fills independently of the legacy bot state, so restart cannot repeat a
bundle. The legacy 06/07/08 independent research accounts are not collateral.
A caller can inject a shared Portfolio into BasisRunner to enforce limits
against additional portfolio sleeves. Telemetry reports spread, leg health,
gate, conditional execution model, portfolio equity and gross exposure.
