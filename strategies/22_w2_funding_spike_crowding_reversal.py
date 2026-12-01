"""H22W2: frozen funding-spike reversal context, executed in fully paid spot.

Registered before evaluation in research/hypotheses/
w2_funding_spike_crowding_reversal.md. Funding proxies crowding, not measured
positions. Genuine perpetual candles supply confirmation only; shorts require
rejection by spot sizing. Missing context fails closed. No funding cash flow.
"""
from __future__ import annotations

from decimal import Decimal

import pandas as pd

from data.funding import normalize_funding, settled_at
from .common import result, size
from .multitimeframe import available, evidence_mask, shared_regime

REQUIRED_TIMEFRAMES = ("1m", "1h")
REQUIRED_DATA = ("settled_btcusdt_funding_context", "genuine_btcusdt_perpetual_1h_context")
DECISION_TIMEFRAME = "1h"
PARAMETERS = {
    "atr_period": 14, "funding_entry": .0003, "funding_change": .0002,
    "funding_exit": .0001, "max_funding_age_hours": 12,
    "stop_atr": 4, "target_atr": 8, "trailing": False,
    "max_hold_minutes": 1440, "min_trades_90d": 6,
    "first_reversal_per_settlement": True,
}


def funding_features(funding, decisions):
    """Causal latest-settlement stream; late old receipts cannot revise a spike."""
    records = normalize_funding([] if funding is None else funding.to_dict("records"))
    events = records.sort_values(["available_at", "fundingTime"])
    events = events.loc[events.fundingTime.eq(events.fundingTime.cummax())].copy()
    previous = events.fundingRate.shift(1)
    # Decimal subtraction preserves exact REST decimal threshold boundaries.
    events["rate_change"] = [
        float(Decimal(str(current)) - Decimal(str(prior))) if pd.notna(prior) else float("nan")
        for current, prior in zip(events.fundingRate, previous)
    ]
    elapsed = events.fundingTime.diff().dt.total_seconds() / 3600
    events["funding_interval_valid"] = (
        elapsed.round().isin([1, 2, 4, 8]) &
        ((elapsed - elapsed.round()).abs() * 3600).le(60)
    )
    known = settled_at(records, decisions)
    lookup = events.set_index("fundingTime")
    known["rate_change"] = known.fundingTime.map(lookup.rate_change)
    known["funding_interval_valid"] = (
        known.fundingTime.map(lookup.funding_interval_valid).astype("boolean").fillna(False)
    )
    return known


def build_signal(df, *, timeframes=None, regime=None, health=None, frequency=None,
                 round_trip_cost=.003, funding=None, perpetual=None):
    decisions = df.index + pd.Timedelta(hours=1)
    labels = shared_regime(df, 60, timeframes, regime)
    known = funding_features(funding, decisions)
    known.index = df.index
    out = result(df, pd.Series(0, index=df.index),
                 PARAMETERS["stop_atr"], PARAMETERS["target_atr"])
    context = pd.DataFrame(index=df.index, columns=["Close", "previous_high", "previous_low"], dtype=float)
    if perpetual is not None:
        values = perpetual[["Close"]].assign(previous_high=perpetual.High.shift(1),
                                               previous_low=perpetual.Low.shift(1))
        context = available(values, 60, decisions)
        context.index = df.index
    fresh = known.age_hours.between(0, PARAMETERS["max_funding_age_hours"])
    ready = out.atr.gt(0) & context.notna().all(axis=1) & fresh
    long_regime = labels.isin(["trend_up", "chop_lowvol", "chop_highvol"])
    short_regime = labels.isin(["trend_down", "chop_lowvol", "chop_highvol"])
    interval = known.funding_interval_valid
    negative = (known.fundingRate.le(-PARAMETERS["funding_entry"]) &
                known.rate_change.le(-PARAMETERS["funding_change"]) & interval)
    positive = (known.fundingRate.ge(PARAMETERS["funding_entry"]) &
                known.rate_change.ge(PARAMETERS["funding_change"]) & interval)
    reversal_long = (ready & negative & long_regime &
                     context.Close.gt(context.previous_high)).fillna(False)
    reversal_short = (ready & positive & short_regime &
                      context.Close.lt(context.previous_low)).fillna(False)
    raw = reversal_long | reversal_short
    first = raw & raw.groupby(known.fundingTime).cumsum().eq(1)
    evidence = evidence_mask(df, health, frequency)
    long = (evidence & ready & long_regime).fillna(False)
    short = (evidence & ready & short_regime).fillna(False)
    room = out.target_distance / df.Close > 2 * round_trip_cost
    out.loc[first & reversal_long & long & room, "signal"] = 1
    out.loc[first & reversal_short & short & room, "signal"] = -1
    return out.assign(
        position_size=size(df, risk_fraction=.0025), regime=labels,
        eligible_long=long, eligible_short=short,
        close_long=(known.fundingRate.gt(-PARAMETERS["funding_exit"]) | ~fresh),
        close_short=(known.fundingRate.lt(PARAMETERS["funding_exit"]) | ~fresh),
        max_hold_minutes=PARAMETERS["max_hold_minutes"],
        funding_rate=known.fundingRate, funding_time=known.fundingTime,
        funding_available_at=known.available_at, funding_age_hours=known.age_hours,
        funding_rate_change=known.rate_change,
        funding_interval_valid=known.funding_interval_valid,
        perpetual_close=context.Close, perpetual_previous_high=context.previous_high,
        perpetual_previous_low=context.previous_low,
        negative_spike=negative, positive_spike=positive,
        first_reversal=first, target_room=room,
    )
