"""W20/S36 frozen UTC seasonal signals from strictly previous same-hour returns.

Hourly index labels candle OPEN; the row is available only one hour later.
See research/hypotheses/w20_s36_implementation_20261127.md for clock conventions.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from indicators.causal import atr
from indicators.regime import classify_regime

VARIANTS = ("A_hour_fade", "B_hour_momentum", "C_session_hybrid")
WINDOW_GRID = (14, 28, 56, 84, 168)
PRIMARY_WINDOW = 56
FADE_HOURS = tuple(range(0, 8))
MOMENTUM_HOURS = tuple(range(13, 21))


def build_features(hourly: pd.DataFrame) -> pd.DataFrame:
    """Compute fixed risk/regime context and all five trailing seasonal means."""
    if not {"Open", "High", "Low", "Close", "Volume"}.issubset(hourly):
        raise ValueError("Require OHLCV")
    index = hourly.index
    if (not isinstance(index, pd.DatetimeIndex) or index.tz is None
            or str(index.tz) != "UTC" or not index.is_unique
            or not index.is_monotonic_increasing or not index.equals(index.floor("h"))
            or (len(index) > 1 and not np.all(np.diff(index.as_unit("ns").asi8) == 3_600_000_000_000))):
        raise ValueError("Require contiguous, UTC-aligned hourly candles")
    values = hourly[["Open", "High", "Low", "Close", "Volume"]].to_numpy(float)
    if (not np.isfinite(values).all() or (values[:, :4] <= 0).any()
            or (values[:, 4] < 0).any() or (hourly.High < hourly[["Open", "Close"]].max(axis=1)).any()
            or (hourly.Low > hourly[["Open", "Close"]].min(axis=1)).any()):
        raise ValueError("Invalid OHLCV")
    context = classify_regime(hourly.High, hourly.Low, hourly.Close)
    a = atr(hourly.High, hourly.Low, hourly.Close, 14)
    regime = context.regime.fillna("unknown")
    rv_rank = context.vol_percentile
    out = pd.DataFrame({
        "close": hourly.Close, "hour": index.hour,
        "hour_return": hourly.Close / hourly.Open - 1,
        "atr": a, "ready": np.isfinite(a) & a.gt(0) & regime.ne("unknown"),
        "regime": regime, "realized_vol_24h": context.realized_vol,
        "vol_percentile": rv_rank,
        "vol_bucket": np.where(rv_rank.isna(), "unknown", np.where(rv_rank.ge(.75), "high_vol", "low_vol")),
        "vol_tercile": np.where(rv_rank.isna(), "unknown",
                                np.where(rv_rank.lt(1/3), "low", np.where(rv_rank.lt(2/3), "middle", "high"))),
    }, index=index)
    for window in WINDOW_GRID:
        # One observation per UTC H per day, strict shift excludes current H.
        out[f"seasonal_mean_{window}"] = out.hour_return.groupby(out.hour).transform(
            lambda x: x.shift(1).rolling(window, min_periods=window).mean())
    return out


def signals(features: pd.DataFrame, variant: str, window: int = PRIMARY_WINDOW) -> pd.DataFrame:
    if variant not in VARIANTS or window not in WINDOW_GRID:
        raise ValueError("Unknown frozen W20 variant or window")
    out = features.copy()
    out["seasonal_mean"] = out[f"seasonal_mean_{window}"]
    out["ready"] &= np.isfinite(out.seasonal_mean)
    active = out.hour.isin(FADE_HOURS if variant == VARIANTS[0] else MOMENTUM_HOURS)
    side = np.sign(out.seasonal_mean.fillna(0)).astype("int8")
    if variant == VARIANTS[0]:
        side = -side
    elif variant == VARIANTS[2]:
        active &= out.vol_percentile.ge(1/3) & out.vol_percentile.lt(2/3)
    out["signal"] = np.where(active & out.ready, side, 0).astype("int8")
    out["stop_distance"] = 1.5 * out.atr
    out["target_distance"] = 3 * out.atr
    return out


def build_signal(hourly: pd.DataFrame, variant: str = VARIANTS[0], window: int = PRIMARY_WINDOW) -> pd.DataFrame:
    return signals(build_features(hourly), variant, window)
