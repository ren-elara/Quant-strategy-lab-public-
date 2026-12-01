"""H29A: causal UTC-daily Donchian trend breakout for BTC-USDT spot.

Frozen rules: research/RESEARCH_LOG.md, Swarm4 registration. A completed
calendar-day candle is formed only from 24 completed real 1h candles and its
decision becomes available at the next UTC midnight. Fills remain on the
existing 1m execution clock; synthetic shorts and leverage are not used.
"""
import numpy as np
import pandas as pd

from .common import size

from indicators.causal import atr, donchian, ema

REQUIRED_TIMEFRAMES = ("1h", "1m")
DECISION_TIMEFRAME = "1h"
PARAMETERS = {
    "atr_period": 14, "entry_channel": 20, "exit_channel": 10,
    "ema_period": 50, "ema_slope_days": 5, "stop_atr": 2.0,
    "target_atr": 4.0, "trailing": True, "max_hold_minutes": 43200,
    "min_trades_90d": 6,
}


def _complete_days(hourly):
    bars = hourly.resample("1D", label="left", closed="left").agg(
        {"Open": "first", "High": "max", "Low": "min", "Close": "last",
         "Volume": "sum"})
    counts = hourly["Close"].resample("1D", label="left", closed="left").count()
    valid = counts.eq(24)
    bars = bars.loc[valid]
    if bars.empty:
        return bars
    # A gap invalidates subsequent calendar-day windows; do not compress it.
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
    """Return only long entries; daily features are published after close."""
    daily = _complete_days(df)
    atr14 = atr(daily.High, daily.Low, daily.Close, 14)
    trend = ema(daily.Close, 50)
    entry_band = donchian(daily.High, daily.Low, 20)
    exit_band = donchian(daily.High, daily.Low, 10)
    trend_ok = (daily.Close > trend) & (trend > trend.shift(5))
    signal = (trend_ok & (daily.Close > entry_band.upper)).fillna(False)
    close_long = (daily.Close < exit_band.lower).fillna(False)
    stop = 2.0 * atr14
    target = 4.0 * atr14
    room = target / daily.Close > 2 * round_trip_cost
    ready = atr14.notna() & trend.notna() & entry_band.upper.notna() & exit_band.lower.notna()
    decisions = pd.DataFrame({
        "signal": (signal & room & ready).astype(int),
        "atr": atr14,
        "stop_distance": stop,
        "target_distance": target,
        "eligible_long": (trend_ok & ready).fillna(False),
        "eligible_short": False,
        "close_long": close_long,
        "close_short": False,
        "trail_stop_long": daily.Close - 2.0 * atr14,
        "trail_stop_short": np.nan,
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
    # The 23:00 candle closes at midnight. The engine's hourly availability
    # join then releases this impulse for the first 1m open at 00:00.
    out["signal"] = out.signal.where(df.index.hour == 23, 0).fillna(0).astype(int)
    for column in ("eligible_long", "eligible_short", "close_long", "close_short"):
        out[column] = out[column].fillna(False).astype(bool)
    return out.assign(position_size=size(df))
