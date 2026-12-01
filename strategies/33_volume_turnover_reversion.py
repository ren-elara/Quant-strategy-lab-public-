"""Frozen H33A-C: completed BTC-USDT 1h volume/activity-confirmed reversals.

Preregistered in research/RESEARCH_LOG.md and
research/hypotheses/swarm6_volume_turnover.md before evaluation. Close*Volume
is an explicitly derived activity proxy, not observed quote turnover. Spot
execution rejects short candidates; the module never manufactures short P&L.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from indicators.causal import bollinger, rsi, zscore
from .common import result, size
from .multitimeframe import evidence_mask, shared_regime

DATA_ASSET = "BTC"
REQUIRED_TIMEFRAMES = ("1h", "1m")
DECISION_TIMEFRAME = "1h"
COMMON_PARAMETERS = {
    "atr_period": 14, "rsi_period": 14, "mean_period": 20,
    "volume_median_prior_bars": 72, "stop_atr": 4, "target_atr": 8,
    "trailing": False, "max_hold_minutes": 720, "min_trades_90d": 6,
    "chop_only": True, "minimum_room_round_trips": 2,
}
PARAMETERS_BY_VARIANT = {
    "volume_surge_rsi_zscore": {
        **COMMON_PARAMETERS, "hypothesis": "H33A", "volume_surge_ratio": 1.5,
        "long_rsi_below": 35, "short_rsi_above": 65, "z_entry": 1.5,
    },
    "turnover_percentile_band": {
        **COMMON_PARAMETERS, "hypothesis": "H33B", "turnover_prior_bars": 168,
        "turnover_percentile_min": .50, "turnover_percentile_max": .90,
        "band_sigma": 1.75, "turnover_observation": "Close*Volume OHLCV proxy",
    },
    "volume_dryup_exhaustion": {
        **COMMON_PARAMETERS, "hypothesis": "H33C", "prior_surge_ratio": 1.5,
        "dryup_median_ratio": .60, "dryup_prior_volume_ratio": .50,
        "prior_long_rsi_below": 35, "prior_short_rsi_above": 65,
        "prior_z_entry": 1.5,
    },
}
PARAMETERS = PARAMETERS_BY_VARIANT["volume_surge_rsi_zscore"]


def build_signal_variant(df, variant, *, timeframes=None, regime=None, health=None,
                         frequency=None, round_trip_cost=.003):
    """Emit close-known decisions; rolling_folds supplies the 1m fill clock."""
    if variant not in PARAMETERS_BY_VARIANT:
        raise ValueError(f"Unknown preregistered H33 variant: {variant}")
    labels = shared_regime(df, 60, timeframes, regime)
    strength, deviation = rsi(df.Close, 14), zscore(df.Close, 20)
    bands = bollinger(df.Close, 20, 1.75)
    median = df.Volume.shift(1).rolling(72, min_periods=72).median()
    ratio = df.Volume / median.where(median > 0)
    activity = df.Close * df.Volume
    # Ranking the current value among current+168 prior observations, minus
    # one with min-rank, counts exactly the strictly smaller PRIOR values.
    percentile = (activity.rolling(169, min_periods=169).rank(method="min")
                  .sub(1).div(168))
    out = result(df, pd.Series(0, index=df.index), 4, 8)
    ready = (out.atr.notna() & deviation.notna() & bands.notna().all(axis=1)
             & median.gt(0) & df.Volume.gt(0) & np.isfinite(ratio))

    if variant == "volume_surge_rsi_zscore":
        ready &= strength.notna()
        raw_long = strength.lt(35) & deviation.lt(-1.5) & ratio.ge(1.5)
        raw_short = strength.gt(65) & deviation.gt(1.5) & ratio.ge(1.5)
    elif variant == "turnover_percentile_band":
        ready &= percentile.notna()
        activity_gate = percentile.ge(.50) & percentile.le(.90)
        raw_long = activity_gate & df.Close.lt(bands.lower)
        raw_short = activity_gate & df.Close.gt(bands.upper)
    else:
        ready &= strength.notna() & strength.shift(1).notna() & ratio.shift(1).notna()
        dryup = (df.Volume.le(.60 * median)
                 & df.Volume.le(.50 * df.Volume.shift(1)))
        prior_surge = ratio.shift(1).ge(1.5)
        raw_long = (prior_surge & strength.shift(1).lt(35)
                    & deviation.shift(1).lt(-1.5) & dryup
                    & df.Close.gt(df.Close.shift(1)) & df.Close.gt(df.Open)
                    & df.Close.lt(bands.middle))
        raw_short = (prior_surge & strength.shift(1).gt(65)
                     & deviation.shift(1).gt(1.5) & dryup
                     & df.Close.lt(df.Close.shift(1)) & df.Close.lt(df.Open)
                     & df.Close.gt(bands.middle))

    eligible = (evidence_mask(df, health, frequency) & ready
                & labels.isin(["chop_lowvol", "chop_highvol"])).fillna(False)
    mean_room = (df.Close - bands.middle).abs() / df.Close
    room = ((mean_room > 2 * round_trip_cost)
            & (out.target_distance / df.Close > 2 * round_trip_cost))
    out.loc[(eligible & room & raw_long).fillna(False), "signal"] = 1
    out.loc[(eligible & room & raw_short).fillna(False), "signal"] = -1
    if variant == "turnover_percentile_band":
        close_long, close_short = df.Close.ge(bands.middle), df.Close.le(bands.middle)
    else:
        close_long = deviation.ge(0) | strength.ge(50)
        close_short = deviation.le(0) | strength.le(50)
    return out.assign(
        position_size=size(df, risk_fraction=.0025), regime=labels,
        eligible_long=eligible, eligible_short=eligible,
        close_long=close_long.fillna(False), close_short=close_short.fillna(False),
        max_hold_minutes=720, rsi14=strength, zscore20=deviation,
        sma20=bands.middle, band_lower=bands.lower, band_upper=bands.upper,
        volume_prior_median72=median, volume_ratio=ratio,
        turnover_proxy=activity, turnover_prior_percentile168=percentile,
        raw_long=raw_long.fillna(False), raw_short=raw_short.fillna(False),
        mean_room_fraction=mean_room, cost_room=room.fillna(False),
    )


def build_signal(df, **kwargs):
    """Default registry entry; research gives each frozen variant its own ID."""
    return build_signal_variant(df, "volume_surge_rsi_zscore", **kwargs)
