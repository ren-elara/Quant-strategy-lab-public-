"""Frozen Task 13 equal-BTC delta-hedged carry research, with real basis P&L.

Run via python -m research.funding_carry. Quotes are distinct spot/perpetual
hourly opens. This is not a live margin/borrow/liquidation implementation.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from data.carry_history import funding_intervals, validate_coverage
from data.funding import normalize_funding, utc

HOUR = pd.Timedelta(hours=1)
YEAR_HOURS = 365 * 24


@dataclass(frozen=True)
class CarryCosts:
    fee_bps: float = 10
    slippage_bps: float = 5
    short_spot_apr: float = .05

    def __post_init__(self):
        if any(not np.isfinite(v) or v < 0 for v in (self.fee_bps, self.slippage_bps, self.short_spot_apr)):
            raise ValueError('Costs must be finite and nonnegative')
        if self.slippage_bps >= 10000:
            raise ValueError('Slippage must be below 100%')

    @property
    def round_trip(self):
        return 4 * (self.fee_bps + self.slippage_bps) / 10000


COSTS = {'base': CarryCosts(), 'stress': CarryCosts(20, 10, .10)}


def carry_decision(known, decision, costs):
    """Last three KNOWN settlements only; caller must not supply future rows."""
    decision = utc(decision)
    known = known.loc[known.available_at <= decision]
    if len(known) < 3:
        return 0
    last = known.iloc[-3:]
    if (decision - last.fundingTime.iloc[-1] > pd.Timedelta(hours=12) or
            not last.interval_valid.all()):
        return 0
    mean, current = float(last.fundingRate.mean()), float(last.fundingRate.iloc[-1])
    if mean == 0 or mean * current <= 0:
        return 0
    # direction denotes the perpetual side: positive funding => short.
    direction = -1 if mean > 0 else 1
    interval = float(last.interval_hours.iloc[-1])
    horizon = min(21 * interval, 168.)
    borrow = costs.short_spot_apr * horizon / YEAR_HOURS if direction == 1 else 0.
    return direction if abs(mean) * horizon / interval > costs.round_trip + borrow else 0


def _quotes(prices, start, end):
    if not isinstance(prices.index, pd.DatetimeIndex) or prices.index.tz is None:
        raise ValueError('UTC-aware hourly opens required')
    if prices.index.duplicated().any() or not prices.index.is_monotonic_increasing:
        raise ValueError('Duplicate/unordered prices')
    wanted = pd.date_range(start, end, freq='h', inclusive='left')
    out = prices.loc[(prices.index >= start) & (prices.index < end), ['spot', 'perp']].copy()
    if not out.index.equals(wanted) or not np.isfinite(out.to_numpy()).all() or (out <= 0).any().any():
        raise ValueError('Missing or invalid spot/perpetual hourly opens')
    return out


def replay_carry(prices, funding, start, end, *, costs=CarryCosts(), initial_equity=100000.,
                 require_coverage=True, liquidate=True):
    """Return metrics and trade/settlement/equity ledgers; no full-sample signals.

    Funding is processed before same-time hourly fills. Only positions with
    entry < settlement receive/pay. A decision at t fills t+1h. Prefix tests
    may disable terminal liquidation; production folds always liquidate.
    """
    start, end = utc(start), utc(end)
    if end <= start or start != start.floor('h') or end != end.floor('h'):
        raise ValueError('Fold boundaries must be increasing whole UTC hours')
    if not np.isfinite(initial_equity) or initial_equity <= 0:
        raise ValueError('Positive initial equity required')
    quotes = _quotes(prices, start, end)
    history = normalize_funding(funding.to_dict('records'))
    history = history.loc[history.fundingTime < end]
    annotated = (validate_coverage(history, start, end) if require_coverage else funding_intervals(history))
    # Sorted event union preserves real milliseconds, not assumed 8h periods.
    settlements = annotated.loc[(annotated.fundingTime >= start) & (annotated.fundingTime < end)]
    events = sorted(set(quotes.index) | set(settlements.fundingTime))
    by_time = {r.fundingTime: r for r in settlements.itertuples()}
    equity = float(initial_equity)
    position, pending = None, None
    trades, payments, curve = [], [], []
    last_hour = quotes.index[-1]
    last_time, last_spot = start, float(quotes.spot.iloc[0])
    max_gross, max_fraction = 0., 0.
    totals = dict(funding_received=0., funding_paid=0., fees=0., slippage=0., borrow=0.,
                  spot_price_pnl=0., perp_price_pnl=0.)

    def transact(pos, t, spot, perp, entering):
        nonlocal equity
        sign = 1 if entering else -1
        spot_side, perp_side = -pos['direction'] * sign, pos['direction'] * sign
        fee, slip = 0., 0.
        for reference, side in [(spot, spot_side), (perp, perp_side)]:
            filled = reference * (1 + side * costs.slippage_bps / 10000)
            fee += pos['units'] * filled * costs.fee_bps / 10000
            slip += pos['units'] * abs(filled - reference)
        equity -= fee + slip
        totals['fees'] += fee
        totals['slippage'] += slip
        pos['fees'] += fee
        pos['slippage'] += slip
        if not entering:
            spot_pnl = -pos['direction'] * pos['units'] * (spot - pos['entry_spot'])
            perp_pnl = pos['direction'] * pos['units'] * (perp - pos['entry_perp'])
            equity += spot_pnl + perp_pnl
            totals['spot_price_pnl'] += spot_pnl
            totals['perp_price_pnl'] += perp_pnl
            trades.append(dict(pos, exit=t, exit_spot=spot, exit_perp=perp,
                               spot_price_pnl=spot_pnl, perp_price_pnl=perp_pnl,
                               net_pnl=spot_pnl + perp_pnl + pos['funding'] - pos['fees'] - pos['slippage'] - pos['borrow']))

    for t in events:
        if position is not None and position['direction'] == 1:
            interest = position['units'] * last_spot * costs.short_spot_apr * (t - last_time).total_seconds() / (365 * 86400)
            equity -= interest
            totals['borrow'] += interest
            position['borrow'] += interest
        last_time = t
        if t in by_time and position is not None and position['entry'] < t:
            row = by_time[t]
            if not np.isfinite(row.markPrice) or row.markPrice <= 0:
                raise ValueError('Missing settlement mark')
            amount = -position['direction'] * position['units'] * row.markPrice * row.fundingRate
            equity += amount
            position['funding'] += amount
            position['settlements'] += 1
            totals['funding_received' if amount >= 0 else 'funding_paid'] += abs(amount)
            payments.append(dict(time=t, entry=position['entry'], direction=position['direction'],
                                 units=position['units'], mark=row.markPrice, rate=row.fundingRate, amount=amount))
        if t not in quotes.index:
            continue
        spot, perp = map(float, quotes.loc[t, ['spot', 'perp']])
        last_spot = spot
        closed = False
        if position is not None and (pending == 0 or (liquidate and t == last_hour)):
            position['exit_reason'] = 'fold_end' if liquidate and t == last_hour else 'rule_or_risk'
            transact(position, t, spot, perp, False)
            position, closed = None, True
        if position is None and pending in (-1, 1) and not closed and equity > 0 and not (liquidate and t == last_hour):
            direction = pending
            # Entry gross uses actual adverse fills, cap includes both legs.
            gross_per_btc = spot * (1 - direction * costs.slippage_bps / 10000) + perp * (1 + direction * costs.slippage_bps / 10000)
            # Solve gross / (equity - entry transaction costs) <= 3%; the
            # entry fees themselves must not push exposure above the cap.
            slippage = costs.slippage_bps / 10000
            fee = costs.fee_bps / 10000
            entry_cost_per_btc = (spot * (1 - direction * slippage) * fee +
                                  perp * (1 + direction * slippage) * fee +
                                  abs(spot * direction * slippage) +
                                  abs(perp * direction * slippage))
            units = .03 * equity / (gross_per_btc + .03 * entry_cost_per_btc)
            position = dict(entry=t, direction=direction, units=units, entry_equity=equity,
                            entry_gross=units * gross_per_btc, entry_spot=spot, entry_perp=perp,
                            fees=0., slippage=0., funding=0., borrow=0., settlements=0)
            transact(position, t, spot, perp, True)
        pending = None
        unrealized, gross = 0., 0.
        if position is not None:
            unrealized = position['direction'] * position['units'] * ((perp - position['entry_perp']) - (spot - position['entry_spot']))
            gross = position['units'] * (spot + perp)
        marked = equity + unrealized
        fraction = gross / marked if marked > 0 else (float('inf') if gross else 0.)
        max_gross, max_fraction = max(max_gross, gross), max(max_fraction, fraction)
        # Include actual entry gross (can differ from reference gross).
        if position is not None:
            max_gross = max(max_gross, position['entry_gross'])
            max_fraction = max(max_fraction, position['entry_gross'] / position['entry_equity'])
        curve.append(dict(time=t, equity=marked, gross=gross, gross_fraction=fraction,
                          net_btc_delta=0., position_direction=0 if position is None else position['direction']))
        target = carry_decision(annotated, t, costs)
        if position is None:
            if not closed and t != last_hour:
                pending = target or None
        else:
            if (target != position['direction'] or position['settlements'] >= 21 or
                    t - position['entry'] >= pd.Timedelta(days=7) or marked <= 0 or fraction > .30):
                pending = 0
    curve = pd.DataFrame(curve)
    denominator = totals['fees'] + totals['slippage'] + totals['borrow'] + totals['funding_paid']
    nentries = len(trades) + int(position is not None)
    net_funding = totals['funding_received'] - totals['funding_paid']
    last_equity = float(curve.equity.iloc[-1])
    peaks = curve.equity.cummax().clip(lower=initial_equity)
    metrics = dict(entries=nentries, closed_periods=len(trades), settlements=len(payments), **totals,
                   funding_net=net_funding, leg_costs=totals['fees'] + totals['slippage'],
                   basis_pnl=totals['spot_price_pnl'] + totals['perp_price_pnl'],
                   net_pnl=last_equity - initial_equity,
                   pf_analog=totals['funding_received'] / denominator if denominator > 0 and nentries else float('nan'),
                   max_gross_usd=max_gross, max_gross_pct=max_fraction * 100,
                   max_drawdown_pct=float(((peaks - curve.equity) / peaks).max() * 100))
    return metrics, pd.DataFrame(trades), pd.DataFrame(payments), curve


def graduation(rows):
    """Validate complete six-row screen; unknown or missing is never a pass."""
    expected = {(i, c) for i in (1, 2, 3) for c in COSTS}
    if len(rows) != 6 or {(r['fold'], r['scenario']) for r in rows} != expected:
        return False
    passing = set()
    for fold in (1, 2, 3):
        pair = [r for r in rows if r['fold'] == fold]
        if all(r.get('status') == 'complete' and r.get('entries', 0) > 0 and
               np.isfinite(r.get('net_pnl', np.nan)) and r['net_pnl'] > 0 and
               r.get('funding_net', 0) > 0 and
               r['funding_net'] >= r.get('leg_costs', np.inf) + r.get('borrow', np.inf)
               for r in pair):
            passing.add(fold)
    return len(passing) >= 2
