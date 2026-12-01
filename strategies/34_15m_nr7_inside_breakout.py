"""H34B: prior NR7 inside bar, then a bullish upper-quartile breakout.

Frozen before evaluation in RESEARCH_LOG.md, Swarm7 slot B. The completed
15m decision never uses a current-bar boundary as its breakout threshold.
"""
import numpy as np
import pandas as pd

from .common import size

from indicators.causal import atr
from .multitimeframe import evidence_mask

DATA_ASSET = "BTC"
REQUIRED_TIMEFRAMES = ("1m", "1h", "15m")
DECISION_TIMEFRAME = "15m"
PARAMETERS = {"narrow_range_bars": 7, "close_location_min": .75,
              "atr_period": 14, "stop_atr": 2., "target_atr": 6.,
              "trailing": False, "max_hold_minutes": 360, "min_trades_90d": 6}


def build_signal(df, *, timeframes=None, regime=None, health=None, frequency=None,
                 round_trip_cost=.003):
    width = df.High - df.Low
    prior_min = width.shift(2).rolling(6, min_periods=6).min()
    inside = ((df.High.shift(1) <= df.High.shift(2)) &
              (df.Low.shift(1) >= df.Low.shift(2)))
    location = (df.Close - df.Low) / width.replace(0, np.nan)
    volatility = atr(df.High, df.Low, df.Close, 14)
    stop, target = 2. * volatility, 6. * volatility
    features = pd.concat([prior_min, df.High.shift(1), df.High.shift(2),
                          df.Low.shift(1), df.Low.shift(2), location,
                          volatility], axis=1)
    ready = (np.isfinite(features).all(axis=1) & (volatility > 0) &
             (stop < df.Close))
    eligible = evidence_mask(df, health, frequency) & ready
    entry = ((width.shift(1) <= prior_min) & inside &
             (df.Close > df.High.shift(1)) & (df.Close > df.Open) &
             (width > 0) & (location >= .75) &
             (target / df.Close > 2. * round_trip_cost))
    return pd.DataFrame({
        "signal": (entry & eligible).astype(int), "atr": volatility,
        "stop_distance": stop, "target_distance": target,
        "eligible_long": eligible, "eligible_short": False,
        "close_long": False, "close_short": False,
        "max_hold_minutes": PARAMETERS["max_hold_minutes"],
    }, index=df.index).assign(position_size=size(df))
