"""H34C: hourly lower-quintile Bollinger bandwidth, then an expanding break.

The 120-width reference distribution ends two bars before the decision.
Frozen before evaluation in RESEARCH_LOG.md, Swarm7 slot B.
"""
import numpy as np
import pandas as pd

from .common import size

from indicators.causal import atr, bollinger
from .multitimeframe import evidence_mask

DATA_ASSET = "BTC"
REQUIRED_TIMEFRAMES = ("1m", "1h")
DECISION_TIMEFRAME = "1h"
PARAMETERS = {"bollinger_bars": 20, "bollinger_sigma": 2.,
              "percentile_bars": 120, "squeeze_quantile": .2,
              "atr_period": 14, "stop_atr": 2., "target_atr": 6.,
              "trailing": False, "max_hold_minutes": 2880, "min_trades_90d": 6}


def build_signal(df, *, timeframes=None, regime=None, health=None, frequency=None,
                 round_trip_cost=.003):
    bands = bollinger(df.Close, 20, 2.)
    width = (bands.upper - bands.lower) / bands.middle.replace(0, np.nan)
    threshold = width.shift(2).rolling(120, min_periods=120).quantile(
        .2, interpolation="linear")
    volatility = atr(df.High, df.Low, df.Close, 14)
    stop, target = 2. * volatility, 6. * volatility
    features = pd.concat([bands.upper.shift(1), width, width.shift(1),
                          threshold, volatility], axis=1)
    ready = (np.isfinite(features).all(axis=1) & (volatility > 0) &
             (stop < df.Close))
    eligible = evidence_mask(df, health, frequency) & ready
    entry = ((width.shift(1) <= threshold) & (width > width.shift(1)) &
             (df.Close > bands.upper.shift(1)) &
             (target / df.Close > 2. * round_trip_cost))
    return pd.DataFrame({
        "signal": (entry & eligible).astype(int), "atr": volatility,
        "stop_distance": stop, "target_distance": target,
        "eligible_long": eligible, "eligible_short": False,
        "close_long": False, "close_short": False,
        "max_hold_minutes": PARAMETERS["max_hold_minutes"],
    }, index=df.index).assign(position_size=size(df))
