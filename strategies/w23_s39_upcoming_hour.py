"""W23/S39 upcoming-UTC-hour directional mean signals.

Rows are decisions at the labeled hour's open. Hourly cache rows label candle
opens, so ATR/RV/regime use the prior row (the candle just completed) and the
same-hour return mean is shifted to exclude the upcoming block itself.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from indicators.causal import atr
from indicators.regime import classify_regime

VARIANTS = ("A_momentum", "B_fade", "C_middle_rv_momentum")
WINDOW_GRID = (14, 28, 56, 84, 168)
PRIMARY_WINDOW = 56
UTC_HOURS = (0, 1, 2, 3, 4, 5, 6, 7, 13, 14, 15, 16, 17, 18, 19, 20)


def _validate(hourly: pd.DataFrame) -> None:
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
            or (values[:, 4] < 0).any()
            or (hourly.High < hourly[["Open", "Close"]].max(axis=1)).any()
            or (hourly.Low > hourly[["Open", "Close"]].min(axis=1)).any()):
        raise ValueError("Invalid OHLCV")


def build_features(hourly: pd.DataFrame) -> pd.DataFrame:
    """Build only information available by each labeled upcoming-hour open."""
    _validate(hourly)
    index = hourly.index
    # Each observation is known after its hour closes. For the decision at H,
    # shift one occurrence within H to use the previous completed H block.
    block_returns = hourly.Close / hourly.Open - 1.0
    hour = pd.Series(index.hour, index=index)
    out = pd.DataFrame(index=index)
    out["hour"] = index.hour
    out["close"] = hourly.Close.shift(1)
    for window in WINDOW_GRID:
        out[f"mu_{window}"] = block_returns.groupby(hour).transform(
            lambda values: values.shift(1).rolling(window, min_periods=window).mean())

    # The prior hourly candle is the latest completed candle at the decision.
    atr14 = atr(hourly.High, hourly.Low, hourly.Close, 14).shift(1)
    context = classify_regime(hourly.High, hourly.Low, hourly.Close)
    regime = context.regime.shift(1).fillna("unknown")
    rv = context.realized_vol.shift(1)
    rv_rank = context.vol_percentile.shift(1)
    out["atr"] = atr14
    out["regime"] = regime
    out["realized_vol_24h"] = rv
    out["vol_percentile"] = rv_rank
    out["ready"] = (np.isfinite(atr14) & atr14.gt(0) & rv.notna()
                    & rv_rank.notna() & regime.ne("unknown") & out.close.gt(0))
    out["vol_bucket"] = np.where(rv_rank.isna(), "unknown",
                                 np.where(rv_rank.ge(.75), "high_vol", "low_vol"))
    out["vol_tercile"] = np.where(rv_rank.isna(), "unknown",
                                  np.where(rv_rank.lt(1/3), "low",
                                           np.where(rv_rank.lt(2/3), "middle", "high")))
    return out


def signals(features: pd.DataFrame, variant: str, window: int = PRIMARY_WINDOW) -> pd.DataFrame:
    if variant not in VARIANTS or window not in WINDOW_GRID:
        raise ValueError("Unknown frozen W23 variant or window")
    out = features.copy()
    out["seasonal_mean"] = out[f"mu_{window}"]
    out["ready"] = out.ready.astype(bool) & np.isfinite(out.seasonal_mean)
    active = out.hour.isin(UTC_HOURS) & out.ready & out.seasonal_mean.ne(0)
    side = np.sign(out.seasonal_mean.fillna(0)).astype("int8")
    if variant == VARIANTS[1]:
        side = -side
    elif variant == VARIANTS[2]:
        active &= out.vol_percentile.ge(1/3) & out.vol_percentile.lt(2/3)
    out["signal"] = np.where(active, side, 0).astype("int8")
    out["stop_distance"] = 1.5 * out.atr
    out["target_distance"] = 3.0 * out.atr
    return out


def build_signal(hourly: pd.DataFrame, variant: str = VARIANTS[0],
                 window: int = PRIMARY_WINDOW) -> pd.DataFrame:
    return signals(build_features(hourly), variant, window)
