# Capability cards

Retrospective cards derived from frozen run artifacts. They summarize conditional research evidence; they are not deployment approvals. “Cost-bound” means the summed raw price P&L is positive under both recorded cost lanes while net P&L is negative after recorded costs. “Signal-dead” means the aggregate raw price P&L is nonpositive in at least one recorded cost lane, or the registered active lane fails its event floor. A blocked result has no admissible market outcome and remains unknown.

## Card template

- **Strategy ID:**
- **Regime tested:**
- **Minimum balance at which economics turn positive:**
- **Expected trades/month:**
- **Capacity ceiling:**
- **Cost sensitivity (base vs stress PF gap):**
- **Evidence:**

## Triage of event-sufficient economic failures

Trade totals are completed active closes (base / stress). Gross P&L is before fees and slippage, summed over the three score folds; a positive aggregate does not establish a positive edge in every fold. “Candidate” identifies the registered treatment or primary arm; other rows are controls.

| Run family | Strategy ID | Closes base/stress | Gross P&L base/stress (USD) | Classification | Role |
|---|---|---:|---:|---|---|
| W35 | `A_failed_bo_fade_confirmed` | 80 / 80 | +6,530 / +7,272 | Cost-bound | Candidate; carded |
| W35 | `B_failed_bo_continuation` | 75 / 75 | −8,001 / −9,492 | Signal-dead | Control |
| W35 | `C_failed_bo_noconfirm` | 271 / 277 | +10,634 / +8,150 | Cost-bound | Control |
| W36 | `A_nr_bo_breakout` | 164 / 167 | +10,419 / +7,235 | Cost-bound | Candidate; carded |
| W36 | `B_nr_bo_fade` | 183 / 186 | +8,451 / +10,230 | Cost-bound | Control |
| W36 | `C_nr_bo_loose` | 269 / 272 | +7,897 / +6,106 | Cost-bound | Control |
| W37 | `A_vdu_reversal` | 158 / 160 | +10,278 / +13,896 | Cost-bound | Candidate; carded |
| W37 | `B_vdu_continuation` | 161 / 165 | +4,552 / +1,381 | Cost-bound, mixed by fold | Control |
| W37 | `C_vdu_noliquidity` | 636 / 647 | +3,351 / +1,636 | Cost-bound, mixed by fold | Control |
| W38 | `A_gap_magnet_reversion` | 366 / 372 | −4,403 / −3,358 | Signal-dead | Candidate |
| W38 | `B_gap_continuation` | 332 / 333 | +8,800 / +4,129 | Cost-bound | Control |
| W38 | `C_gap_nowick` | 807 / 832 | −10,358 / −10,967 | Signal-dead | Control |
| C16-N3 | `A_IMMEDIATE` | 119 / 119 | +2,240 / +3,680 | Cost-bound | Control |
| C16-N3 | `B_ACCEPTANCE` | 26 / 26 | −2,366 / −4,123 | Signal-dead | Candidate |
| C16-N3 | `C_DELAY_ONLY` | 119 / 119 | −3,694 / −2,481 | Signal-dead | Control |
| C19-N1 | `A_IMPULSE` | 392 / 392 | −34 / −35 | Signal-dead | Control |
| C19-N1 | `B_SMALL_PRINT` | 181 / 181 | −18 / −19 | Signal-dead | Candidate |
| C19-N1 | `C_LARGE_PRINT` | 307 / 307 | +27 / +25 | Cost-bound | Control |
| CLASS28-N1 | `A_ORDER_BLIND_UP` | 2,192 / 2,192 | −15,078 / −13,607 | Signal-dead | Control |
| CLASS28-N1 | `B_LATE_UP_REVERSAL` | 727 / 727 | −9,141 / −7,087 | Signal-dead | Candidate |
| CLASS28-N1 | `C_EARLY_UP_RETRACEMENT` | 734 / 734 | −6,298 / −5,582 | Signal-dead | Control |
| CLASS20-N2 | `A_RANGE_BASELINE` | 1,544 / 1,450 | −11,114 / −6,762 | Signal-dead | Control |
| CLASS20-N2 | `B_HIGH_BODY` | 977 / 923 | −4,647 / −3,535 | Signal-dead | Candidate |
| CLASS20-N2 | `C_LOW_BODY` | 1,088 / 1,013 | −6,617 / −4,514 | Signal-dead | Control |

The “event-sufficient” label follows each run’s frozen count gate, not the presence of a populated summary row. W35–W38 have verified active counts above their per-cell floors. C16-N3 and C19-N1 meet their registered pooled/cell requirements. CLASS28-N1 and CLASS20-N2 exceed their respective active-close floors in every primary fold/cost cell. Control rows are retained for complete classification but do not become standalone promotion candidates.

Other runs that should not be called economics-only failures include event-starved active results (for example `D06A/B/C`, `09A/B/C`, `A_immediate/B_high_confirmation/C_one_day_delay` in CLASS29-N1, and `16_ny_open_range_breakout`, whose third-fold active rows are empty after the health gate). Source/calendar/implementation-blocked runs also have unknown counts and returns, not zero economics; examples include W21-N2, C17-N1, C18-N1/N2, C21-N1, C23-N1, C25-N1/N2, C28-N2, and CLASS24-C12-G5. None of these can be assigned a capability card from observed economics.

## Cost-bound candidate cards

### `A_failed_bo_fade_confirmed` (W35)

- **Strategy ID:** `A_failed_bo_fade_confirmed` — 48-hour failed-breakout fade with one-hour re-entry confirmation.
- **Regime tested:** No regime entry gate; descriptive attribution across `trend_up`, `trend_down`, `chop_lowvol`, `chop_highvol`, and `unknown`.
- **Minimum balance at which economics turn positive:** No finite threshold at which the full frozen gate turns positive under the proportional sizing model: scaling starting balance scales dollar P&L but does not change return or PF. Actual venue minimum size/lot effects are UNKNOWN.
- **Expected trades/month:** Historical observed cadence: 80 base and 80 stress closes over nine OOS months, or 8.9 closes/month in either lane. Forward cadence is UNKNOWN.
- **Capacity ceiling:** `<$100,000 AUM` per scope doctrine. Empirical capacity is UNKNOWN; the OHLC run has no executable depth or market-impact evidence.
- **Cost sensitivity (base vs stress PF gap):** Median fold net PF 0.820 base vs 0.454 stress; base-minus-stress gap 0.366 PF points.
- **Evidence:** `research/runs/wild_w35_failed_breakout_20261127T172026402341Z` (`primary_results.csv`, `verdicts.csv`, `measured_synthesis.md`). Raw gross P&L is +$6,530 base / +$7,272 stress, but net P&L is negative in both lanes.

### `A_nr_bo_breakout` (W36)

- **Strategy ID:** `A_nr_bo_breakout` — narrow-range hourly breakout.
- **Regime tested:** No regime entry gate; diagnostic coverage across the five standard trend/chop/unknown labels.
- **Minimum balance at which economics turn positive:** No finite threshold at which the full frozen gate turns positive under the proportional sizing model: scaling starting balance scales dollar P&L but does not change return or PF. Actual venue minimum size/lot effects are UNKNOWN.
- **Expected trades/month:** Historical observed cadence: 164 base / 167 stress closes over nine OOS months, or 18.2 / 18.6 closes/month. Forward cadence is UNKNOWN.
- **Capacity ceiling:** `<$100,000 AUM` per scope doctrine. Empirical capacity is UNKNOWN; quote depth and market impact were not measured.
- **Cost sensitivity (base vs stress PF gap):** Median fold net PF 0.615 base vs 0.235 stress; base-minus-stress gap 0.380 PF points.
- **Evidence:** `research/runs/wild_w36_narrow_range_20261127T170952882716Z` (`primary_results.csv`, `verdicts.csv`). Raw gross P&L is +$10,419 base / +$7,235 stress, but net P&L is negative in both lanes.

### `A_vdu_reversal` (W37)

- **Strategy ID:** `A_vdu_reversal` — volume-dry-up reversal.
- **Regime tested:** No regime entry gate; diagnostic coverage across `trend_up`, `trend_down`, `chop_lowvol`, `chop_highvol`, and `unknown`.
- **Minimum balance at which economics turn positive:** No finite threshold at which the full frozen gate turns positive under the proportional sizing model: scaling starting balance scales dollar P&L but does not change return or PF. Actual venue minimum size/lot effects are UNKNOWN.
- **Expected trades/month:** Historical observed cadence: 158 base / 160 stress closes over nine OOS months, or 17.6 / 17.8 closes/month. Forward cadence is UNKNOWN.
- **Capacity ceiling:** `<$100,000 AUM` per scope doctrine. Empirical capacity is UNKNOWN; quote depth and market impact were not measured.
- **Cost sensitivity (base vs stress PF gap):** Median fold net PF 0.541 base vs 0.304 stress; base-minus-stress gap 0.237 PF points.
- **Evidence:** `research/runs/wild_w37_volume_dryup_20261127T172727307085Z` (`primary_results.csv`, `verdicts.csv`). Raw gross P&L is +$10,278 base / +$13,896 stress, while net results remain negative in every fold/cost cell.

## Interpretation limits

Positive aggregate gross P&L makes the three candidate cards cost-sensitive within these historical spot replays, but it does not show that maker execution would pass. None of these runs measured passive fill probability, queue position, adverse selection, current fees, order-book depth, or actual account-level capacity. The recorded base/stress PF gap is descriptive of the frozen market-execution assumptions; it is not a maker-PF estimate. A lower fee assumption cannot be substituted for an observed maker fill model.

## Runtime YAML card template

The runtime loader uses a versioned strategy mapping. This schema is separate
from the retrospective evidence summaries above: a historical research card is
not automatically loadable or eligible for auto mode. Use an explicit id, one
or more supported regimes, positive minimum balance, nonnegative expected
monthly trades, and a capacity ceiling no greater than $100,000. Express
cost_sensitivity as the descriptive base-minus-stress PF gap in PF points, or
as low, moderate, high, or unknown when a numeric gap is unavailable.

    schema_version: 1
    strategies:
      "replace-with-reviewed-strategy-id":
        min_balance: 1000
        regime: [trend_up]
        expected_trades_per_month: 4
        capacity_ceiling: 10000
        cost_sensitivity: 0.366

The values are illustrative only. Store reviewed runtime cards in a separate
YAML file and load them through portfolio.capability.load_capability_cards.
The auto-mode gate also requires an explicit graduation adjudication in
research/RESEARCH_LOG.md; card presence alone does not authorize routing.
