"""W11/S24 completed-bar return-kurtosis burst momentum variants.

This is an isolated research strategy, not a live trading recommendation.
All features use completed decision candles. Trades execute at the next 1m
open through the shared research fill clock.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from indicators.causal import atr
from indicators.regime import classify_regime
from strategies.common import size
from strategies.multitimeframe import shared_regime

DATA_ASSET = "BTC"
REQUIRED_TIMEFRAMES = ("1h", "1m")
DECISION_TIMEFRAME = "1h"
VARIANTS = {"A": "1h kurtosis burst + one-bar momentum",
            "B": "15m kurtosis burst + relative-volume confirmation",
            "C": "1h kurtosis burst + signed-skew/momentum agreement"}
THRESHOLDS = (1.5, 2.0, 3.0, 4.0, 5.0)
LOOKBACKS = (96, 192, 288, 576, 1152)
PRIMARY = {"A": (3.0, 288), "B": (3.0, 288), "C": (3.0, 288)}
PARAMETERS = {"kurtosis_threshold": 3.0, "lookback": 288,
              "stop_atr": 2.0, "target_atr": 4.0,
              "max_hold_minutes": 360, "volume_multiple": 1.5,
              "volume_reference_bars": 96, "minimum_abs_skew": 0.0}


def features(df: pd.DataFrame, lookback: int) -> pd.DataFrame:
    """Unbiased Fisher excess kurtosis/skewness of completed log returns."""
    if isinstance(lookback, bool) or lookback not in LOOKBACKS:
        raise ValueError("Unregistered W11 lookback")
    r = np.log(df.Close.astype(float)).diff()
    rolling = r.rolling(int(lookback), min_periods=int(lookback))
    volume_ref = df.Volume.shift(1).rolling(96, min_periods=96)
    return pd.DataFrame({
        "log_return": r,
        "excess_kurtosis": rolling.kurt(),
        "skewness": rolling.skew(),
        "volume_reference_median": volume_ref.median(),
        "atr": atr(df.High, df.Low, df.Close),
    }, index=df.index)


def build_signal(df: pd.DataFrame, *, variant: str = "A",
                 threshold: float = 3.0, lookback: int = 288,
                 timeframes=None, regime=None, prepared=None) -> pd.DataFrame:
    """Build a decision-timeframe impulse and fixed execution instructions.

    A/C run on completed hourly bars; B runs on completed 15m bars. The only
    tuned coordinates are the preregistered threshold and lookback. Variant B
    requires signal-bar volume > 1.5x the median of its prior 96 completed
    bars. Variant C requires nonzero rolling skew to agree with the current
    completed return's direction.
    """
    if variant not in VARIANTS:
        raise ValueError("Unknown W11 variant")
    if threshold not in THRESHOLDS or lookback not in LOOKBACKS:
        raise ValueError("Unregistered W11 parameter value")
    if (not isinstance(df.index, pd.DatetimeIndex) or df.index.tz is None or
            not df.index.is_unique or not df.index.is_monotonic_increasing):
        raise ValueError("Ordered timezone-aware completed candles required")
    if not {"High", "Low", "Close", "Volume"}.issubset(df.columns):
        raise ValueError("OHLCV inputs required")
    if prepared is None:
        f = features(df, lookback)
    else:
        f = prepared
        if not f.index.equals(df.index):
            raise ValueError("Prepared features must align exactly with candles")
    decision_minutes = 15 if variant == "B" else 60
    labels = shared_regime(df, decision_minutes, timeframes=timeframes, regime=regime)
    kurt = f.excess_kurtosis
    burst = kurt.ge(threshold) & kurt.shift(1).lt(threshold)
    direction = np.sign(f.log_return).astype(float)
    if variant == "B":
        volume_ok = df.Volume > f.volume_reference_median * 1.5
        impulse = direction.where(burst & volume_ok, 0.0)
    elif variant == "C":
        skew_direction = np.sign(f.skewness)
        joint = (burst & f.skewness.abs().gt(0.0) &
                 (skew_direction == direction) & (direction != 0))
        impulse = direction.where(joint, 0.0)
    else:
        impulse = direction.where(burst, 0.0)
    ready = (f.excess_kurtosis.notna() & f.excess_kurtosis.shift(1).notna() &
             f.log_return.notna() & f.atr.notna() & labels.notna())
    eligible = ready & f.atr.gt(0) & (df.Close > 2 * f.atr)
    signal = impulse.where(eligible, 0).astype(int)
    stop, target = f.atr * 2.0, f.atr * 4.0
    return pd.DataFrame({
        "signal": signal,
        "raw_signal": impulse.fillna(0).astype(int),
        "excess_kurtosis": f.excess_kurtosis,
        "skewness": f.skewness,
        "volume_reference_median": f.volume_reference_median,
        "volume_ratio": df.Volume / f.volume_reference_median,
        "atr": f.atr,
        "position_size": size(df),
        "stop_distance": stop,
        "target_distance": target,
        "eligible_long": eligible,
        "eligible_short": eligible,
        "close_long": False,
        "close_short": False,
        "max_hold_minutes": 360.0,
        "regime": labels,
        "feature_ready": ready,
        "burst": burst,
    }, index=df.index)


def build_default(df: pd.DataFrame, **kwargs) -> pd.DataFrame:
    """Default plugin surface used by the general prefix/perturbation suite."""
    hourly = (kwargs.get("timeframes") or {}).get("1h")
    labels = kwargs.get("regime")
    if labels is None and hourly is not None:
        labels = classify_regime(hourly.High, hourly.Low, hourly.Close).regime
    return build_signal(df, variant="A", threshold=3.0, lookback=288,
                        timeframes=kwargs.get("timeframes"), regime=labels)
