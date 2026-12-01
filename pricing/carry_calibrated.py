"""Causal calibrated maker-fee funding carry replay.

This module is deliberately separate from the frozen Task 13 rule.  It uses
settled funding only after its conservative availability time, independent
spot/perpetual opens, and an expected-value fill-probability sensitivity.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from data.carry_history import funding_intervals, validate_coverage
from data.funding import normalize_funding, utc

HOUR = pd.Timedelta(hours=1)
RATE_BPS = 1e-4
MIN_SETTLEMENTS = 30
THIRTY_DAY_SETTLEMENTS = 90
GROSS_CAP = 0.03


@dataclass(frozen=True)
class CalibratedCosts:
    """Maker costs for both legs, plus the frozen expected fill probability."""

    spot_maker_fee_bps: float = 10.0
    perp_maker_fee_bps: float = 2.0
    fill_probability: float = 0.75

    def __post_init__(self):
        values = (self.spot_maker_fee_bps, self.perp_maker_fee_bps, self.fill_probability)
        if any(not np.isfinite(v) or v < 0 for v in values[:2]):
            raise ValueError("Maker fees must be finite and nonnegative")
        if not np.isfinite(self.fill_probability) or not 0 <= self.fill_probability <= 1:
            raise ValueError("Fill probability must be in [0, 1]")

    @property
    def per_side_bps(self):
        return self.spot_maker_fee_bps + self.perp_maker_fee_bps

    @property
    def round_trip_bps(self):
        return 2 * self.per_side_bps

    @property
    def round_trip_rate(self):
        return self.round_trip_bps / 10000.0


COSTS = {
    "base": CalibratedCosts(10.0, 2.0, 0.75),
    "stress": CalibratedCosts(20.0, 4.0, 0.50),
}
FILL_SENSITIVITY = (1.0, 0.75, 0.50, 0.25)


def _known(annotated, decision):
    decision = utc(decision)
    return annotated.loc[annotated.available_at <= decision]


def _window(annotated, decision, size):
    known = _known(annotated, decision)
    if len(known) < size:
        return None
    window = known.iloc[-size:]
    if not window.interval_valid.all() or not np.isfinite(window.fundingRate).all():
        return None
    return window


def trailing_means(annotated, decision):
    """Return causal trailing-3 and trailing-30 means, or NaNs if unavailable."""
    short = _window(annotated, decision, 3)
    long = _window(annotated, decision, 30)
    if short is None or long is None:
        return float("nan"), float("nan")
    return float(short.fundingRate.mean()), float(long.fundingRate.mean())


def calibrated_decision(annotated, decision, costs):
    """Return -1 for positive-funding carry, otherwise 0.

    The returned direction follows the existing carry convention: -1 is long
    spot/short perpetual and therefore receives positive funding.
    """
    short, long = trailing_means(annotated, decision)
    if not np.isfinite(short) or not np.isfinite(long):
        return 0
    if short <= RATE_BPS or long * MIN_SETTLEMENTS <= costs.round_trip_rate:
        return 0
    return -1


def deep_negative(annotated, decision):
    short, _ = trailing_means(annotated, decision)
    return bool(np.isfinite(short) and short < -RATE_BPS)


def _quotes(prices, start, end):
    start, end = utc(start), utc(end)
    if not isinstance(prices.index, pd.DatetimeIndex) or prices.index.tz is None:
        raise ValueError("UTC-aware hourly opens required")
    if prices.index.duplicated().any() or not prices.index.is_monotonic_increasing:
        raise ValueError("Duplicate/unordered prices")
    wanted = pd.date_range(start, end, freq="h", inclusive="left")
    out = prices.loc[(prices.index >= start) & (prices.index < end), ["spot", "perp"]].copy()
    if not out.index.equals(wanted) or not np.isfinite(out.to_numpy()).all() or (out <= 0).any().any():
        raise ValueError("Missing or invalid spot/perpetual hourly opens")
    return out


def _empty_trade_frame():
    return pd.DataFrame(columns=["entry", "exit", "direction", "units", "settlements", "net_pnl"])


def replay_calibrated(prices, funding, start, end, *, costs=CalibratedCosts(),
                      initial_equity=100000.0, require_coverage=True, liquidate=True):
    """Replay the full-fill causal candidate ledger for one fold.

    ``costs.fill_probability`` is intentionally not applied here: the returned
    ledger is the 100% candidate path.  Use :func:`apply_fill_probability` to
    obtain the frozen expected-value sensitivity without introducing random
    results or pretending resting orders always fill.
    """
    start, end = utc(start), utc(end)
    if end <= start or start != start.floor("h") or end != end.floor("h"):
        raise ValueError("Fold boundaries must be increasing whole UTC hours")
    if not np.isfinite(initial_equity) or initial_equity <= 0:
        raise ValueError("Positive initial equity required")
    quotes = _quotes(prices, start, end)
    annotated = funding_intervals(normalize_funding(funding.to_dict("records")))
    annotated = annotated.loc[annotated.fundingTime < end].copy()
    if require_coverage:
        validate_coverage(annotated, start, end)
    settlements = annotated.loc[(annotated.fundingTime >= start) & (annotated.fundingTime < end)]
    events = sorted(set(quotes.index) | set(settlements.fundingTime))
    by_time = {row.fundingTime: row for row in settlements.itertuples()}

    equity = float(initial_equity)
    position, pending, pending_reason = None, None, None
    trades, payments, curve = [], [], []
    totals = dict(funding_received=0.0, funding_paid=0.0, spot_fee=0.0,
                  perp_fee=0.0, spot_price_pnl=0.0, perp_price_pnl=0.0)
    last_hour = quotes.index[-1]
    max_gross = max_fraction = 0.0

    def transact(pos, t, spot, perp, entering):
        nonlocal equity
        if entering:
            spot_fee = pos["units"] * spot * costs.spot_maker_fee_bps / 10000
            perp_fee = pos["units"] * perp * costs.perp_maker_fee_bps / 10000
            equity -= spot_fee + perp_fee
            pos["spot_fee"] += spot_fee
            pos["perp_fee"] += perp_fee
            totals["spot_fee"] += spot_fee
            totals["perp_fee"] += perp_fee
            return
        spot_fee = pos["units"] * spot * costs.spot_maker_fee_bps / 10000
        perp_fee = pos["units"] * perp * costs.perp_maker_fee_bps / 10000
        equity -= spot_fee + perp_fee
        pos["spot_fee"] += spot_fee
        pos["perp_fee"] += perp_fee
        totals["spot_fee"] += spot_fee
        totals["perp_fee"] += perp_fee
        spot_pnl = -pos["direction"] * pos["units"] * (spot - pos["entry_spot"])
        perp_pnl = pos["direction"] * pos["units"] * (perp - pos["entry_perp"])
        equity += spot_pnl + perp_pnl
        totals["spot_price_pnl"] += spot_pnl
        totals["perp_price_pnl"] += perp_pnl
        fees = pos["spot_fee"] + pos["perp_fee"]
        trades.append(dict(pos, exit=t, exit_spot=spot, exit_perp=perp,
                           spot_price_pnl=spot_pnl, perp_price_pnl=perp_pnl,
                           basis_pnl=spot_pnl + perp_pnl,
                           maker_fees=fees,
                           net_pnl=spot_pnl + perp_pnl + pos["funding"] - fees))

    for t in events:
        # Settle before a same-timestamp hourly exit or entry, while entry < settlement
        # remains the strict causal ownership test.
        if t in by_time and position is not None and position["entry"] < t:
            row = by_time[t]
            if not np.isfinite(row.markPrice) or row.markPrice <= 0:
                raise ValueError("Missing settlement mark")
            amount = -position["direction"] * position["units"] * row.markPrice * row.fundingRate
            equity += amount
            position["funding"] += amount
            position["settlements"] += 1
            key = "funding_received" if amount >= 0 else "funding_paid"
            totals[key] += abs(amount)
            payments.append(dict(time=t, entry=position["entry"], direction=position["direction"],
                                 units=position["units"], mark=row.markPrice,
                                 rate=row.fundingRate, amount=amount))

        closed = False
        if t not in quotes.index:
            continue
        spot, perp = map(float, quotes.loc[t, ["spot", "perp"]])
        if position is not None and pending == 0:
            position["exit_reason"] = pending_reason or "rule_exit"
            transact(position, t, spot, perp, False)
            position = None
            pending_reason = None
            closed = True
        if position is None and pending == -1 and not closed and t != last_hour and equity > 0:
            # Equal BTC notional, with a conservative 3% gross cap inherited
            # as a sizing constraint from the existing carry accounting.
            units = GROSS_CAP * equity / (spot + perp)
            position = dict(entry=t, direction=-1, units=units, entry_equity=equity,
                            entry_spot=spot, entry_perp=perp, spot_fee=0.0,
                            perp_fee=0.0, funding=0.0, settlements=0)
            transact(position, t, spot, perp, True)
        pending = None
        pending_reason = None

        unrealized = 0.0
        gross = 0.0
        if position is not None:
            unrealized = position["direction"] * position["units"] * (
                (perp - position["entry_perp"]) - (spot - position["entry_spot"]))
            gross = position["units"] * (spot + perp)
        marked = equity + unrealized
        fraction = gross / marked if marked > 0 else (float("inf") if gross else 0.0)
        max_gross = max(max_gross, gross)
        max_fraction = max(max_fraction, gross / position["entry_equity"] if position is not None else fraction)
        curve.append(dict(time=t, equity=marked, gross=gross, gross_fraction=fraction,
                          net_btc_delta=0.0,
                          position_direction=0 if position is None else position["direction"]))

        if position is None:
            if not closed and t != last_hour and calibrated_decision(annotated, t, costs):
                pending = -1
        elif deep_negative(annotated, t):
            # This exit is allowed even before the 30-settlement minimum.
            pending = 0
            pending_reason = "deep_negative"

    # The fold's final hourly open is always a causal liquidation point.  With
    # monthly UTC boundaries, all settlements in the fold have already occurred.
    if position is not None:
        t = last_hour
        spot, perp = map(float, quotes.loc[t, ["spot", "perp"]])
        position["exit_reason"] = "fold_end"
        transact(position, t, spot, perp, False)
        position = None
        # Replace the final marked row with the post-liquidation equity.
        if curve and curve[-1]["time"] == t:
            curve[-1]["equity"] = equity
            curve[-1]["gross"] = 0.0
            curve[-1]["gross_fraction"] = 0.0
            curve[-1]["position_direction"] = 0

    trades_frame = pd.DataFrame(trades) if trades else _empty_trade_frame()
    payments_frame = pd.DataFrame(payments)
    curve_frame = pd.DataFrame(curve)
    fees = totals["spot_fee"] + totals["perp_fee"]
    funding_net = totals["funding_received"] - totals["funding_paid"]
    net_pnl = equity - initial_equity
    per_trade_30d = (trades_frame["net_pnl"] * THIRTY_DAY_SETTLEMENTS /
                      trades_frame["settlements"].clip(lower=1)) if not trades_frame.empty else pd.Series(dtype=float)
    peaks = curve_frame.equity.cummax().clip(lower=initial_equity) if not curve_frame.empty else pd.Series([initial_equity])
    drawdown = float(((peaks - curve_frame.equity) / peaks).max() * 100) if not curve_frame.empty else 0.0
    metrics = dict(
        entries=float(len(trades_frame)), closed_periods=len(trades_frame), settlements=len(payments_frame),
        funding_received=totals["funding_received"], funding_paid=totals["funding_paid"],
        funding_net=funding_net, spot_fee=totals["spot_fee"], perp_fee=totals["perp_fee"],
        leg_costs=fees, spot_price_pnl=totals["spot_price_pnl"],
        perp_price_pnl=totals["perp_price_pnl"], basis_pnl=totals["spot_price_pnl"] + totals["perp_price_pnl"],
        net_pnl=net_pnl, median_net_pnl_per_30d=float(per_trade_30d.median()) if len(per_trade_30d) else float("nan"),
        max_gross_usd=max_gross, max_gross_pct=max_fraction * 100,
        max_drawdown_pct=drawdown,
        pf_analog=(totals["funding_received"] / fees if fees > 0 and len(trades_frame) else float("nan")),
    )
    return metrics, trades_frame, payments_frame, curve_frame


def apply_fill_probability(metrics, trades, payments, curve, probability, *, initial_equity=100000.0):
    """Scale a full-fill candidate ledger into a deterministic expected ledger."""
    probability = float(probability)
    if not np.isfinite(probability) or not 0 <= probability <= 1:
        raise ValueError("Fill probability must be in [0, 1]")
    out = dict(metrics)
    for key in ("entries", "closed_periods", "settlements", "funding_received", "funding_paid",
                "funding_net", "spot_fee", "perp_fee", "leg_costs", "spot_price_pnl",
                "perp_price_pnl", "basis_pnl", "net_pnl", "max_gross_usd", "max_gross_pct",
                "max_drawdown_pct"):
        out[key] = float(metrics.get(key, 0.0)) * probability
    out["pf_analog"] = metrics.get("pf_analog", float("nan"))
    out["median_net_pnl_per_30d"] = (float(metrics["median_net_pnl_per_30d"]) * probability
                                      if np.isfinite(metrics.get("median_net_pnl_per_30d", np.nan)) else float("nan"))
    expected_trades = trades.copy()
    if not expected_trades.empty:
        expected_trades["fill_probability"] = probability
        expected_trades["expected_net_pnl"] = expected_trades["net_pnl"] * probability
        expected_trades["expected_net_pnl_per_30d"] = (
            expected_trades["net_pnl"] * THIRTY_DAY_SETTLEMENTS /
            expected_trades["settlements"].clip(lower=1) * probability)
    expected_payments = payments.copy()
    if not expected_payments.empty:
        expected_payments["fill_probability"] = probability
        expected_payments["expected_amount"] = expected_payments["amount"] * probability
    if not np.isfinite(initial_equity) or initial_equity <= 0:
        raise ValueError("Positive initial equity required")
    expected_curve = curve.copy()
    if not expected_curve.empty:
        expected_curve["equity"] = initial_equity + probability * (expected_curve["equity"] - initial_equity)
        expected_curve["gross"] *= probability
        expected_curve["gross_fraction"] *= probability
    return out, expected_trades, expected_payments, expected_curve


def graduation(rows):
    """Apply the frozen Task 14 screen; missing/unknown values fail."""
    expected = {(fold, scenario) for fold in (1, 2, 3) for scenario in COSTS}
    if len(rows) != 6 or {(r.get("fold"), r.get("scenario")) for r in rows} != expected:
        return False
    qualified_median, qualified_stress = 0, 0
    for fold in (1, 2, 3):
        pair = {r["scenario"]: r for r in rows if r.get("fold") == fold}
        if set(pair) != set(COSTS):
            return False
        if all(pair[s].get("status") == "complete" and
               float(pair[s].get("entries", np.nan)) >= 5 and
               np.isfinite(pair[s].get("median_net_pnl_per_30d", np.nan)) and
               pair[s]["median_net_pnl_per_30d"] > 0 for s in COSTS):
            qualified_median += 1
        if (pair["stress"].get("status") == "complete" and
                np.isfinite(pair["stress"].get("net_pnl", np.nan)) and
                pair["stress"]["net_pnl"] > 0 and
                pair["stress"].get("entries", 0) >= 5):
            qualified_stress += 1
    return qualified_median >= 2 and qualified_stress >= 2
