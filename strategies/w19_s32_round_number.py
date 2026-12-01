"""W19/S32 completed-hour round-number signals; no execution or future state.

The frozen exact A/B/C rules and pre-results boundary conventions are in
research/hypotheses/w19_s32_implementation_20261127.md. Rows use candle OPEN
timestamps; nothing in a row is available before its open plus one hour.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from indicators.causal import atr
from indicators.regime import classify_regime

VARIANTS = ("A_fade", "B_breakout", "C_compressed_breakout")
D_GRID = (250, 500, 1000, 1500, 2000)
PRIMARY_D = 1000
GRID_USD = 1000.0


def build_features(hourly: pd.DataFrame) -> pd.DataFrame:
    """Causal features, including one current-close-selected level per hour."""
    required = {"Open", "High", "Low", "Close", "Volume"}
    if not required.issubset(hourly):
        raise ValueError("Require OHLCV")
    index = hourly.index
    if (not isinstance(index, pd.DatetimeIndex) or index.tz is None
            or not index.is_unique or not index.is_monotonic_increasing
            or not index.equals(index.floor("h"))
            or (len(index) > 1 and not np.all(np.diff(index.as_unit("ns").asi8) == 3_600_000_000_000))):
        raise ValueError("Require contiguous, UTC-aligned, timezone-aware hourly candles")
    close = hourly.Close
    level = (np.ceil(close / GRID_USD) - 1) * GRID_USD
    prior, two_prior = close.shift(1), close.shift(2)
    atr14 = atr(hourly.High, hourly.Low, close, 14)
    context = classify_regime(hourly.High, hourly.Low, close)
    regime = context.regime.fillna("unknown")
    ready = np.isfinite(atr14) & atr14.gt(0) & regime.ne("unknown")
    return pd.DataFrame({
        "close": close, "prior_close": prior, "two_prior_close": two_prior,
        "level": level, "distance_below": close - level,
        "two_prior_distance": (two_prior - level).abs(),
        "crossed_up": close.gt(level) & prior.lt(level),
        "atr": atr14, "ready": ready, "regime": regime,
        "vol_percentile": context.vol_percentile,
        "vol_bucket": np.where(context.vol_percentile.isna(), "unknown",
                               np.where(context.vol_percentile.ge(.75), "high_vol", "low_vol")),
    }, index=index)


def signals(features: pd.DataFrame, variant: str, d: int = PRIMARY_D) -> pd.DataFrame:
    """Apply frozen rules. B deliberately has no d predicate in registration."""
    if variant not in VARIANTS or d not in D_GRID:
        raise ValueError("Unknown frozen W19 variant or d")
    out = features.copy()
    if variant == VARIANTS[0]:
        active = out.distance_below.gt(0) & out.distance_below.le(d)
        side = -1
    else:
        active, side = out.crossed_up.copy(), 1
        if variant == VARIANTS[2]:
            active &= out.two_prior_distance.le(.5 * d)
    out["signal"] = np.where(active & out.ready, side, 0).astype("int8")
    out["stop_distance"] = 1.5 * out.atr
    out["target_distance"] = 3.0 * out.atr
    return out


def build_signal(hourly: pd.DataFrame, variant: str = VARIANTS[0], d: int = PRIMARY_D) -> pd.DataFrame:
    return signals(build_features(hourly), variant, d)
