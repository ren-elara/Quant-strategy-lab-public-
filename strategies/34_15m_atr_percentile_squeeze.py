"""H34D: prior low ATR/close percentile plus directional eight-bar breakout.

The percentile excludes the prior observation under comparison and the
current candle. Frozen before evaluation in RESEARCH_LOG.md, Swarm7 slot B.
"""
import numpy as np
import pandas as pd

from .common import size

from indicators.causal import atr, donchian
from .multitimeframe import evidence_mask

DATA_ASSET = "BTC"
REQUIRED_TIMEFRAMES = ("1m", "1h", "15m")
DECISION_TIMEFRAME = "15m"
PARAMETERS = {"atr_period": 14, "percentile_bars": 240,
              "squeeze_quantile": .2, "breakout_bars": 8,
              "close_location_min": .75, "stop_atr": 2., "target_atr": 6.,
              "trailing": False, "max_hold_minutes": 720, "min_trades_90d": 6}


def build_signal(df, *, timeframes=None, regime=None, health=None, frequency=None,
                 round_trip_cost=.003):
    volatility = atr(df.High, df.Low, df.Close, 14)
    normalized = volatility / df.Close.replace(0, np.nan)
    threshold = normalized.shift(2).rolling(240, min_periods=240).quantile(
        .2, interpolation="linear")
    channel = donchian(df.High, df.Low, 8)
    width = df.High - df.Low
    location = (df.Close - df.Low) / width.replace(0, np.nan)
    stop, target = 2. * volatility, 6. * volatility
    features = pd.concat([normalized.shift(1), threshold, channel.upper,
                          location, volatility], axis=1)
    ready = (np.isfinite(features).all(axis=1) & (volatility > 0) &
             (stop < df.Close))
    eligible = evidence_mask(df, health, frequency) & ready
    entry = ((normalized.shift(1) <= threshold) &
             (df.Close > channel.upper) & (df.Close > df.Open) &
             (width > 0) & (location >= .75) &
             (target / df.Close > 2. * round_trip_cost))
    return pd.DataFrame({
        "signal": (entry & eligible).astype(int), "atr": volatility,
        "stop_distance": stop, "target_distance": target,
        "eligible_long": eligible, "eligible_short": False,
        "close_long": False, "close_short": False,
        "max_hold_minutes": PARAMETERS["max_hold_minutes"],
    }, index=df.index).assign(position_size=size(df))
