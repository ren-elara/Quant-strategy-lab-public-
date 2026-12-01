"""W24/S40 completed-hour close-location extreme variants.

Signals use only a completed hourly candle and its trailing range/volume
history.  Rows are indexed by candle-open time; a row is available at index +
one hour and may first enter on that next 1m open.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from indicators.causal import atr
from indicators.regime import classify_regime

VARIANTS = ("A_continuation", "B_fade", "C_volume_gated_continuation")
Q_GRID = (0.70, 0.80, 0.85, 0.90, 0.95)
PRIMARY_Q = 0.80
RANGE_HOURS = 24
VOLUME_HOURS = 96


def build_features(hourly: pd.DataFrame) -> pd.DataFrame:
    """Return causal CLV, prior range edges, ATR, volume threshold and labels."""
    required = {"Open", "High", "Low", "Close", "Volume"}
    if not required.issubset(hourly.columns):
        raise ValueError("Require OHLCV")
    index = hourly.index
    if (not isinstance(index, pd.DatetimeIndex) or index.tz is None
            or not index.is_unique or not index.is_monotonic_increasing
            or not index.equals(index.floor("h"))
            or (len(index) > 1 and not np.all(np.diff(index.as_unit("ns").asi8) == 3_600_000_000_000))):
        raise ValueError("Require contiguous, timezone-aware, UTC-aligned hourly candles")
    values = hourly[["Open", "High", "Low", "Close", "Volume"]].to_numpy(float)
    if (not np.isfinite(values).all() or (values[:, :4] <= 0).any()
            or (values[:, 4] < 0).any()
            or (hourly.Low > hourly.High).any()
            or (hourly.Open < hourly.Low).any() or (hourly.Open > hourly.High).any()
            or (hourly.Close < hourly.Low).any() or (hourly.Close > hourly.High).any()):
        raise ValueError("Require finite valid OHLCV")

    candle_range = hourly.High - hourly.Low
    clv = ((hourly.Close - hourly.Low) / candle_range.replace(0, np.nan)).where(candle_range.ne(0), 0.0)
    prior_high = hourly.High.shift(1).rolling(RANGE_HOURS, min_periods=RANGE_HOURS).max()
    prior_low = hourly.Low.shift(1).rolling(RANGE_HOURS, min_periods=RANGE_HOURS).min()
    prior_width = prior_high - prior_low
    atr14 = atr(hourly.High, hourly.Low, hourly.Close, 14)
    volume_median = hourly.Volume.shift(1).rolling(VOLUME_HOURS, min_periods=VOLUME_HOURS).quantile(.5)
    context = classify_regime(hourly.High, hourly.Low, hourly.Close)
    regime = context.regime.fillna("unknown")
    vol_percentile = context.vol_percentile
    vol_bucket = pd.Series(np.where(vol_percentile.isna(), "unknown",
                           np.where(vol_percentile.ge(.75), "high_vol", "low_vol")), index=index)
    return pd.DataFrame({
        "close": hourly.Close, "clv": clv, "candle_range": candle_range,
        "prior_range_high": prior_high,
        "prior_range_low": prior_low, "prior_range_width": prior_width,
        "upper_edge": prior_low + .90 * prior_width,
        "lower_edge": prior_low + .10 * prior_width,
        "volume": hourly.Volume, "prior_volume_median": volume_median,
        "atr": atr14, "regime": regime, "vol_percentile": vol_percentile,
        "vol_bucket": vol_bucket,
    }, index=index)


def signals(features: pd.DataFrame, variant: str, q: float = PRIMARY_Q) -> pd.DataFrame:
    """Apply one of the three frozen arms at the requested CLV threshold."""
    if variant not in VARIANTS or q not in Q_GRID:
        raise ValueError("Unknown frozen W24 variant or q")
    out = features.copy()
    ready = (out.candle_range.gt(0) & out.atr.notna() & out.atr.gt(0) & out.clv.notna()
             & out.prior_range_width.notna() & out.prior_range_width.gt(0)
             & out.prior_volume_median.notna())
    upper = out.clv.ge(q) & out.close.ge(out.upper_edge)
    lower = out.clv.le(1 - q) & out.close.le(out.lower_edge)
    active_upper, active_lower = upper, lower
    if variant == VARIANTS[2]:
        volume_gate = out.volume.ge(out.prior_volume_median)
        active_upper, active_lower = upper & volume_gate, lower & volume_gate
    side = pd.Series(0, index=out.index, dtype="int8")
    side.loc[ready & active_upper] = 1
    side.loc[ready & active_lower] = -1
    if variant == VARIANTS[1]:
        side = -side
    out["ready"] = ready.astype(bool)
    out["upper_extreme"] = (ready & upper).astype(bool)
    out["lower_extreme"] = (ready & lower).astype(bool)
    out["volume_gate"] = (out.volume.ge(out.prior_volume_median) & out.prior_volume_median.notna()).astype(bool)
    out["signal"] = side
    out["stop_distance"] = 2.0 * out.atr
    out["target_distance"] = 4.0 * out.atr
    return out


def build_signal(hourly: pd.DataFrame, variant: str = VARIANTS[0], q: float = PRIMARY_Q) -> pd.DataFrame:
    return signals(build_features(hourly), variant, q)
