# Task 20: regime routing and minimum-order feasibility

Frozen protocol: `research/RESEARCH_LOG.md`, Task20 preregistration dated
2026-11-27. Reproduce the diagnostic with:

```bash
.venv/bin/python -m research.small_account_eval
.venv/bin/python -m pytest -q
```

`RegimeRouter()` preserves original PLAN09 weights for 06/07/08.
`RegimeRouter(extended=True)` enables the separately preregistered 11/16/21
weights. The controller accepts completed, timestamped intents, actual marked
sleeve positions, account/reconciliation state and matched shadow evidence;
it returns target sleeve units and **venue-qualified** net order deltas.
The caller executes these at the next open, reconciles actual fills and
maintains the existing `portfolio.accounting.Portfolio` journal. Stops remain
active during incidents. These are allocation intents, not exchange orders or
a full portfolio backtest. No standalone returns are added together.

Health uses stable matched trade IDs, both scenario availability times, daily
hysteresis, count/loser floors, and sleeve high-water latches. A caller must
provide current sleeve equity for existing positions. Router instances retain
risk/health latches in memory; they are research controllers, not a durable
live executor. Do not reconstruct one on restart to clear a latch. Existing
journal/restart recovery and reviewed resets require explicit integration
before deployment. `paper=True` permits unverified research inputs and bypasses
only the portfolio evidence-count requirement, not child health or risk caps.

Current Binance verification is **unavailable**: official hosts failed DNS on
2026-11-27. Source URLs and verification status are in `small_account.py`.
Pass genuine symbol `exchangeInfo` responses to `VenueRules.from_exchange_info`;
record original responses and real retrieval times. Filter and account-fee
verification expires after one day. Spot and perpetual symbols have independent
rules. A generic ~$5 futures minimum is not a verified BTCUSDT minimum. Missing
perpetual rules/accounting always block the standalone feasibility layer.

The historical replay uses an explicitly **conditional** spot scenario:
minimum 6 USDT, minQty/step 0.00001 BTC, tick 0.01 USDT. Base fees assume
10 bps less a 25% BNB discount = 7.5 bps per entry/exit, plus 5 bps adverse
exit slippage; stress removes the discount (10/10 fees, 10 exit slip). BNB
eligibility/price and historical fee/filter schedules have not been verified.
A 1% account reserve is retained. The 1.8 bps futures maker example is an
unverified illustration (2 bps less 10%), not a fee used in these spot folds.

Maker entries rest at the preceding completed minute close rounded to the
price tick. A marketable order is rejected. Strict trade-through within one
minute is necessary, a touch insufficient. Entry-bar favorable targets are
deferred; adverse stops are charged. Without queue data these are conditional
full fills. No claim of certain maker execution, queue priority or capacity.
Protective/rule/time/fold-end exits use taker fees and adverse slippage.

Every account is replayed independently at actual $10/$100/$1000 equity;
quantities are floored, never raised through a risk or allocation cap to meet
the exchange minimum. Short spot orders are rejected, not financed for free.
Per-order stop risk is 0.25% of equity. Friction must be <=15% of notional
**and** <=15% of nominal stop risk. At base 20 bps round trip this requires
stop distance >=1.3333% of entry price; stress 30 bps requires >=2%. Thus
notional can be at most 18.75%/12.5% of equity before lot rounding. A $10
account cannot meet the assumed $6 order minimum under this policy.

Minimum orders reduce diversification; they do not increase proportional fee
bps by themselves. A theoretical $10 account can place roughly one $6 order
before risk limits, fees and reserves. Holding longer reduces turnover only
if the strategy actually retains an after-cost edge. No artificial minimum
hold or successful strategy is inferred from this arithmetic.

Each unique run archives a pre-evaluation source/data/model freeze,
preregistration prefix, 72 fold/account/scenario rows, 30 fixed-price/stop
feasibility illustrations, graduation checks, rejection counters and report.
The old latest-fold CSV and leaderboard are preserved. Missing/no-trade PF
remains unknown and fails the numeric screen. Previously inspected history is
retrospective diagnostic evidence; none of this authorizes live promotion.
