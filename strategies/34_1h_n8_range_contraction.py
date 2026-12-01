"""H34A: prior eight-hour range is narrowest against 24 earlier ranges.

Frozen before evaluation in RESEARCH_LOG.md, Swarm7 slot B. Long-only
fully paid BTC-USDT spot; completed candles, with no persistent armed setup.
"""
import numpy as np
import pandas as pd

from .common import size

from indicators.causal import atr
from .multitimeframe import evidence_mask

DATA_ASSET = "BTC"
REQUIRED_TIMEFRAMES = ("1m", "1h")
DECISION_TIMEFRAME = "1h"
PARAMETERS = {"range_bars": 8, "comparison_ranges": 24, "atr_period": 14,
              "stop_atr": 2., "target_atr": 6., "trailing": False,
              "max_hold_minutes": 1440, "min_trades_90d": 6}


def build_signal(df, *, timeframes=None, regime=None, health=None, frequency=None,
                 round_trip_cost=.003):
    high = df.High.rolling(8, min_periods=8).max()
    low = df.Low.rolling(8, min_periods=8).min()
    width = high - low
    prior_min = width.shift(2).rolling(24, min_periods=24).min()
    volatility = atr(df.High, df.Low, df.Close, 14)
    stop, target = 2. * volatility, 6. * volatility
    features = pd.concat([high.shift(1), low.shift(1), prior_min,
                          volatility], axis=1)
    ready = (np.isfinite(features).all(axis=1) & (volatility > 0) &
             (stop < df.Close))
    eligible = evidence_mask(df, health, frequency) & ready
    entry = ((width.shift(1) <= prior_min) & (df.Close > high.shift(1)) &
             (target / df.Close > 2. * round_trip_cost))
    return pd.DataFrame({
        "signal": (entry & eligible).astype(int), "atr": volatility,
        "stop_distance": stop, "target_distance": target,
        "eligible_long": eligible, "eligible_short": False,
        "close_long": False, "close_short": False,
        "max_hold_minutes": PARAMETERS["max_hold_minutes"],
    }, index=df.index).assign(position_size=size(df))
