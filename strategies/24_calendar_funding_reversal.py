"""Frozen Swarm1 hourly calendar/funding-context SPOT reversal hypotheses.

Exact rules and falsifiers were registered before implementation in
research/hypotheses/swarm1_session_time.md. H24A trades weekend Asian hours;
H24B uses genuine, causally available positive settled funding as context.
Funding is never fabricated or accrued as SPOT cash flow. All calendar
labels are UTC decision-availability times (hourly candle open plus one hour).
"""
from __future__ import annotations

import pandas as pd

from data.funding import settled_at
from indicators.causal import ema, rsi
from .common import result, size
from .multitimeframe import evidence_mask, shared_regime


REQUIRED_TIMEFRAMES = ("1m", "1h")
DECISION_TIMEFRAME = "1h"
VARIANTS = {
    "H24A": {
        "atr_period": 14,
        "stop_atr": 3,
        "target_atr": 5,
        "trailing": False,
        "min_trades_90d": 6,
        "max_hold_minutes": 480,
        "ema_period": 24,
        "rsi_period": 14,
        "rsi_entry_below": 40,
        "entry_hours_utc": tuple(range(8)),
        "entry_weekdays_utc": (5, 6),
    },
    "H24B": {
        "atr_period": 14,
        "stop_atr": 3,
        "target_atr": 5,
        "trailing": False,
        "min_trades_90d": 6,
        "max_hold_minutes": 240,
        "ema_period": 24,
        "funding_rate_above": 0,
        "entry_hours_utc": (1, 9, 17),
        "exit_hours_utc": (5, 13, 21),
        "availability": "floor(actual fundingTime,1h)+1h; later received_at wins",
    },
}
PARAMETERS = dict(VARIANTS["H24A"])


def build_signal(df, *, timeframes=None, regime=None, health=None, frequency=None,
                 round_trip_cost=.003, variant="H24A", funding=None):
    """Completed hourly observations only; missing evidence never enables entry.

    ``funding`` is a DataFrame of actual BTCUSDT settlement records. The
    existing settled_at helper validates records and rebuilds availability;
    caller-supplied availability can never move a final rate into the past.
    Full context/OOS funding-coverage validation belongs to the research
    driver. Invalid supplied records raise rather than become proxy events.
    """
    if variant not in VARIANTS:
        raise ValueError(f"Unknown frozen calendar/funding variant: {variant}")
    parameters = VARIANTS[variant]
    labels = shared_regime(df, 60, timeframes, regime)
    decisions = (df.index + pd.Timedelta(hours=1)).tz_convert("UTC")
    mean = ema(df.Close, parameters["ema_period"])
    out = result(df, pd.Series(0, index=df.index),
                 parameters["stop_atr"], parameters["target_atr"])
    ready = mean.notna() & out.atr.notna() & out.atr.gt(0)
    allowed = ["chop_lowvol", "chop_highvol"]
    diagnostics = {}

    if variant == "H24A":
        strength = rsi(df.Close, parameters["rsi_period"])
        ready &= strength.notna()
        calendar = (decisions.day_of_week.isin(parameters["entry_weekdays_utc"]) &
                    decisions.hour.isin(parameters["entry_hours_utc"]))
        enter_long = (calendar & (df.Close < mean - out.atr) &
                      (strength < parameters["rsi_entry_below"]))
        close_long = (df.Close >= mean) | ~calendar
    else:
        known = settled_at(funding, decisions)
        known.index = df.index
        allowed = ["trend_up", "chop_lowvol", "chop_highvol"]
        ready &= known.fundingTime.notna()
        decision_series = pd.Series(decisions, index=df.index)
        exact_event = (known.fundingTime.dt.floor("h").eq(
            decision_series - pd.Timedelta(hours=1)) &
            known.available_at.le(decision_series))
        calendar = decisions.hour.isin(parameters["entry_hours_utc"])
        enter_long = (calendar & exact_event &
                      known.fundingRate.gt(parameters["funding_rate_above"]) &
                      (df.Close < df.Open))
        close_long = ((df.Close >= mean) |
                      decisions.hour.isin(parameters["exit_hours_utc"]))
        diagnostics = {
            "funding_rate": known.fundingRate,
            "funding_time": known.fundingTime,
            "funding_available_at": known.available_at,
            "funding_age_hours": known.age_hours,
        }

    long = (evidence_mask(df, health, frequency) & ready &
            labels.isin(allowed)).fillna(False)
    room = out.target_distance / df.Close > 2 * round_trip_cost
    out.loc[long & room & enter_long.fillna(False), "signal"] = 1
    return out.assign(position_size=size(df, risk_fraction=.0025), regime=labels,
                      eligible_long=long, eligible_short=False,
                      close_long=close_long.fillna(False), close_short=False,
                      max_hold_minutes=parameters["max_hold_minutes"],
                      **diagnostics)
