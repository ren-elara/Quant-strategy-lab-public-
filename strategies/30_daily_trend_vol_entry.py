"""H30B: low-realized-volatility timing of a daily BTC-USDT trend breakout.

Frozen rules: research/RESEARCH_LOG.md, Swarm4 registration. UTC daily bars
are formed from 24 complete real hourly bars and published at next midnight.
Volatility filters entries only; long-only spot research, existing 1m fills.
"""
import numpy as np
import pandas as pd

from .common import size

from indicators.causal import atr, donchian, ema

REQUIRED_TIMEFRAMES = ("1h", "1m")
DECISION_TIMEFRAME = "1h"
PARAMETERS = {
    "atr_period": 14, "entry_channel": 5, "ema_fast": 50,
    "ema_slow": 200, "rv_period": 20, "rv_median_lookback": 252,
    "rv_daily_cap": .04, "stop_atr": 2.0, "target_atr": 4.0,
    "trailing": False, "max_hold_minutes": 28800, "min_trades_90d": 6,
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
    fast, slow = ema(daily.Close, 50), ema(daily.Close, 200)
    channel = donchian(daily.High, daily.Low, 5)
    returns = np.log(daily.Close / daily.Close.shift(1))
    rv20 = returns.rolling(20, min_periods=20).std(ddof=0)
    rv_threshold = rv20.shift(1).rolling(252, min_periods=252).median()
    trend_ok = (daily.Close > fast) & (fast > slow)
    vol_ok = (rv20 <= rv_threshold) & (rv20 <= .04)
    enter = (trend_ok & vol_ok & (daily.Close > channel.upper)).fillna(False)
    close_long = (daily.Close < fast).fillna(False)
    stop = 2.0 * atr14
    target = 4.0 * atr14
    room = target / daily.Close > 2 * round_trip_cost
    ready = (atr14.notna() & fast.notna() & slow.notna() & channel.upper.notna() &
             rv20.notna() & rv_threshold.notna())
    decisions = pd.DataFrame({
        "signal": (enter & room & ready).astype(int),
        "atr": atr14,
        "stop_distance": stop,
        "target_distance": target,
        "eligible_long": (trend_ok & ready).fillna(False),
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
    # completed daily decision at the first 1m open at 00:00 UTC.
    out["signal"] = out.signal.where(df.index.hour == 23, 0).fillna(0).astype(int)
    for column in ("eligible_long", "eligible_short", "close_long", "close_short"):
        out[column] = out[column].fillna(False).astype(bool)
    return out.assign(position_size=size(df))
