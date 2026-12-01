"""H30A: causal UTC-daily RSI(2) pullback inside a long BTC-USDT trend.

Frozen rules: research/RESEARCH_LOG.md, Swarm4 registration. Daily candles
require 24 completed real 1h bars and are available only at next UTC midnight.
Execution uses the shared 1m engine; this is long-only spot research.
"""
import numpy as np
import pandas as pd

from .common import size

from indicators.causal import atr, ema, rsi

REQUIRED_TIMEFRAMES = ("1h", "1m")
DECISION_TIMEFRAME = "1h"
PARAMETERS = {
    "atr_period": 14, "rsi_period": 2, "long_rsi_entry": 10,
    "long_rsi_exit": 70, "trend_ema": 200, "exit_ema": 20,
    "stop_atr": 2.5, "target_atr": 4.0, "trailing": False,
    "max_hold_minutes": 10080, "min_trades_90d": 6,
}


def _complete_days(hourly):
    bars = hourly.resample("1D", label="left", closed="left").agg(
        {"Open": "first", "High": "max", "Low": "min", "Close": "last",
         "Volume": "sum"})
    counts = hourly["Close"].resample("1D", label="left", closed="left").count()
    bars = bars.loc[counts.eq(24)]
    if bars.empty:
        return bars
    expected = pd.date_range(bars.index[0], bars.index[-1], freq="1D")
    if not bars.index.equals(expected):
        gap = np.flatnonzero(
            bars.index.to_series().diff().ne(pd.Timedelta(days=1)).to_numpy())
        gap = gap[gap > 0]
        if len(gap):
            bars = bars.iloc[:gap[0]]
    return bars


def build_signal(df, *, timeframes=None, regime=None, health=None, frequency=None,
                 round_trip_cost=.003):
    daily = _complete_days(df)
    atr14 = atr(daily.High, daily.Low, daily.Close, 14)
    strength = rsi(daily.Close, 2)
    trend = ema(daily.Close, 200)
    exit_mean = ema(daily.Close, 20)
    enter = ((daily.Close > trend) & strength.shift(1).le(10) & strength.gt(10)).fillna(False)
    close_long = ((strength >= 70) | (daily.Close < exit_mean)).fillna(False)
    stop = 2.5 * atr14
    target = 4.0 * atr14
    room = target / daily.Close > 2 * round_trip_cost
    ready = atr14.notna() & strength.notna() & trend.notna() & exit_mean.notna()
    decisions = pd.DataFrame({
        "signal": (enter & room & ready).astype(int),
        "atr": atr14,
        "stop_distance": stop,
        "target_distance": target,
        "eligible_long": ((daily.Close > trend) & ready).fillna(False),
        "eligible_short": False,
        "close_long": close_long,
        "close_short": False,
        "max_hold_minutes": PARAMETERS["max_hold_minutes"],
    }, index=daily.index)
    carried = decisions.copy()
    carried.index = carried.index + pd.Timedelta(days=1)
    aligned = carried.reindex(df.index.normalize())
    close_aligned = decisions.reindex(df.index.normalize())
    close_rows = np.flatnonzero(df.index.hour == 23)
    aligned.iloc[close_rows] = close_aligned.iloc[close_rows].to_numpy()
    out = aligned.copy()
    out.index = df.index
    # The 23:00 candle closes at midnight; execution_signals publishes the
    # completed decision for the first 1m open at 00:00 UTC.
    out["signal"] = out.signal.where(df.index.hour == 23, 0).fillna(0).astype(int)
    for column in ("eligible_long", "eligible_short", "close_long", "close_short"):
        out[column] = out[column].fillna(False).astype(bool)
    return out.assign(position_size=size(df))
