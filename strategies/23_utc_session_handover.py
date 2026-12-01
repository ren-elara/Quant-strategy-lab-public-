"""Frozen hourly UTC handover hypotheses H23A and H23B.

Exact rules and falsifiers were registered before implementation in
``research/hypotheses/swarm1_session_time.md`` and RESEARCH_LOG.md.
Candle labels are opens; calendar conditions use close/availability time.
The variants trade fully paid long spot only. The research adapter evaluates
each variant separately through the existing minute execution/health engine.
"""
from __future__ import annotations

import pandas as pd

from indicators.causal import ema
from .common import result, size
from .multitimeframe import evidence_mask, shared_regime


REQUIRED_TIMEFRAMES = ("1m", "1h")
DECISION_TIMEFRAME = "1h"
_COMMON = {
    "atr_period": 14,
    "stop_atr": 3,
    "target_atr": 5,
    "trailing": False,
    "max_hold_minutes": 360,
    "min_trades_90d": 6,
    "fast_ema": 24,
    "slow_ema": 72,
    "timezone": "UTC",
    "long_only": True,
}
VARIANTS = {
    "H23A": {
        **_COMMON,
        "entry_hour_utc": 8,
        "exit_hour_utc": 14,
        "momentum_bars": 8,
    },
    "H23B": {
        **_COMMON,
        "entry_hour_utc": 14,
        "exit_hour_utc": 20,
        "prior_channel_bars": 6,
    },
}
PARAMETERS = dict(VARIANTS["H23A"])


def _parameters(variant):
    if variant not in VARIANTS:
        raise ValueError(f"Unknown frozen session variant: {variant!r}")
    return VARIANTS[variant]


def decision_times(index):
    """Return actual UTC close times, rejecting ambiguous candle labels."""
    if (not isinstance(index, pd.DatetimeIndex) or index.tz is None or
            not index.is_unique or not index.is_monotonic_increasing):
        raise ValueError("Require unique, ordered timezone-aware candle opens")
    return index.tz_convert("UTC") + pd.Timedelta(hours=1)


def entry_calendar(index, variant="H23A"):
    """Weekday-only entry at the frozen UTC availability hour."""
    parameters = _parameters(variant)
    closes = decision_times(index)
    return pd.Series(
        (closes.day_of_week < 5) &
        (closes.hour == parameters["entry_hour_utc"]) &
        (closes.minute == 0) & (closes.second == 0) &
        (closes.microsecond == 0) & (closes.nanosecond == 0),
        index=index,
    )


def build_signal(df, *, timeframes=None, regime=None, health=None,
                 frequency=None, round_trip_cost=.003, variant="H23A"):
    """Build the registered causal hourly state; never infer funding/shorts."""
    parameters = _parameters(variant)
    closes = decision_times(df.index)
    labels = shared_regime(df, 60, timeframes, regime)
    fast = ema(df.Close, parameters["fast_ema"])
    slow = ema(df.Close, parameters["slow_ema"])
    ready = fast.notna() & slow.notna()

    if variant == "H23A":
        comparison = df.Close.shift(parameters["momentum_bars"])
    else:
        comparison = df.High.shift(1).rolling(
            parameters["prior_channel_bars"],
            min_periods=parameters["prior_channel_bars"],
        ).max()
    ready &= comparison.notna()
    enter_long = (df.Close > comparison) & (fast > slow)
    calendar = entry_calendar(df.index, variant)
    outside_holding_hours = pd.Series(
        (closes.hour < parameters["entry_hour_utc"]) |
        (closes.hour >= parameters["exit_hour_utc"]),
        index=df.index,
    )
    close_long = (df.Close < fast) | outside_holding_hours

    out = result(df, pd.Series(0, index=df.index),
                 parameters["stop_atr"], parameters["target_atr"])
    eligible = (evidence_mask(df, health, frequency) & ready &
                out.atr.notna() &
                labels.isin(["trend_up", "chop_lowvol", "chop_highvol"]))
    room = out.target_distance / df.Close > 2 * round_trip_cost
    out.loc[eligible & room & calendar & enter_long, "signal"] = 1
    return out.assign(
        position_size=size(df, risk_fraction=.0025),
        regime=labels,
        eligible_long=eligible,
        eligible_short=False,
        close_long=close_long.fillna(False),
        close_short=False,
        max_hold_minutes=parameters["max_hold_minutes"],
    )
