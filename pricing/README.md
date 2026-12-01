# BTC-USDT fair-value research

Run from this repository with `.venv/bin/python -m pricing.eval`. The command
appends a protocol to `research/RESEARCH_LOG.md` **before** generating historical
signals. It writes uniquely named results, fills and metadata to `research/runs/`.
No thresholds are fitted. Existing strategy, engine and operational code is not
modified. The package depends only on the repository's numpy/pandas dependencies.

```python
from pricing import VolatilityModel, scan

# candles: timezone-aware, consecutive one-minute rows, capitalized Close;
# labels are candle OPENS. as_of excludes bars that have not CLOSED yet.
candidates = scan(candles, as_of=current_utc_time, min_edge=0.03)
model = VolatilityModel.warm_start(candles, as_of=current_utc_time)
state = model.state_dict()  # JSON serializable
restored = VolatilityModel.from_state(state)
# restored.update(next_completed_close, next_candle_open_time)
```

`volatility_frame` has a one-row-per-close batch interface and supports an
existing state via `model=` for exact continuation. Warm-starting a recent
subset approximates older state; replaying a saved state is exact. Sixty returns
(61 candles) are needed for a volatility estimate. Candle gaps and invalid data
fail closed; the caller must repair gaps and enforce instrument/feed freshness.
Minute data cannot reconstruct true second returns or intraminute bursts.

## What is being estimated

`conservative_probability(spot, sigma, anchor=..., horizon="1h",
direction=1, strike_sigma=.5)` estimates the probability that the **terminal**
log price move in that direction exceeds `.5 * sigma`. `sigma` is the log-return
standard deviation over the named horizon, not annualized or per-minute vol.
The log terminal price is assumed normal with median `anchor`. The strike is
fixed as volatility is varied by +/-15%. The exact minimum of that continuous
band is attained at an endpoint; it is capped at .95. The cap is a model-risk
limit, not a claim of statistical confidence. Normal increments, square-root
variance scaling, no jumps and fixed conditional parameters are assumptions.

Volatility alone does not predict direction. With `anchor=spot`, the two
symmetrical strike probabilities are equal and below 50%. The scanner adds a
separate **untested mean-reversion hypothesis**: the terminal log median is the
prior-only 60-minute-half-life EWMA of log closes. It assumes full convergence
by expiry for each horizon; no historical fitting or claim of calibration is
made. It is intentionally simple and can be badly wrong during trends.

## Price edge and sizing units

There are no binary-contract quotes in the BTC spot data. The explicit price
analogue is a directional haircut to the assumed median:
`fair_price = anchor * exp(-direction * .15 * sigma)`. This is a median-based
price proxy, **not** an expected price or a confidence bound. Normalize both
spot quote and fair price by the anchor. Require directional discount
`direction * (fair/anchor - spot/anchor) >= max(.03, .05 * fair/anchor)`.
Thus .03 is 3% of anchor, .05 is 5% of normalized fair value. Neither denotes
$0.03 per BTC or a binary probability spread. This demanding normalization
is frozen before replay; rare/no trades must not lead to relaxed thresholds.

Each horizon (15m, 1h, 4h) is an independent experiment. Candidates include
conservative terminal probability, normalized edge, stop/target distances,
maximum hold time, and `equity_fraction`. Quarter Kelly uses
`max(0, p-(1-p)/b)/4`, with reward/loss ratio `b=1`, capped at **3% gross
notional of entry equity**. It does not risk 3% at the stop or use leverage.
The equal stop/target distances are `.5 * sigma * decision_close`, frozen at
the decision and placed around the actual adverse entry fill. A gap can still
exceed a stop. Expiry is measured from actual entry, not the decision timestamp.

Terminal strike probability is **not** first-passage stop/target probability;
stops, targets, transaction costs and expiry change the payoff. Quarter Kelly
is therefore a conservative-probability sizing **heuristic**, not optimal Kelly
for these spot trades. Barrier probability calibration is an integration gap.

## Engine integration and research evaluation

`build_signal` emits the engine's `signal`, `stop_distance`, `target_distance`,
`eligible_long/short`, `close_long/short`, and `max_hold_minutes` columns. Row t
is known at t+1m and executes at that next open. The engine ignores the extra
probability and size columns and hardcodes different sizing; passing these
signals to it will **not** evaluate the intended sizing. `pricing.eval.replay`
is a separate explicit adapter, tested against the engine at equivalent sizes.
It has no child health gate. It uses taker next-open fills, adverse slippage at
entry/exit, both fees, stop-first collisions, stop gaps at open, target gaps at
target, no same-bar reentry, expiry exits and final window liquidation. The
strict engine target/cost-room check is retained. Synthetic shorts omit borrow
and funding. This is research, not an operational trading sleeve.

The source covers 24 months. Like the existing variants, evaluation uses three
12-month-context / 3-month-OOS rolling folds: nine OOS months scored, with the
last three-month source quarter reserved. Context only warms indicators; each
fold/cost/horizon account starts flat at $100,000. Repeated candidate bars are
reported separately from actual trades after occupancy and cost checks. Base
per-side fee/slippage is 10/5 bps; stress is 20/10 bps. Reported P&L includes
both. No observed-data replay makes consumed history prospectively untouched.

The registered necessary screen is median base fold PF >1, stress fold PF >1
on >=60% of all folds, and >=20 executable trades total in **each** cost
scenario. Unknown base folds invalidate the median; unknown stress folds fail.
Missing/duplicate folds fail. Results never pool horizons into a portfolio.

The existing `pyproject.toml` package-discovery allowlist excludes `pricing`.
Source-tree imports and `python -m pricing.eval` work. Adding `pricing*` to the
wheel allowlist is a follow-up outside this workstream's permitted paths.
