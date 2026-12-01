"""W26/S42: extreme directional mean for the upcoming UTC hour.

Input rows are completed candles labeled by OPEN; output rows label the next
hour's OPEN (decision availability). No upcoming candle is needed as a dummy.
The fixed 56 same-hour observations and literal std threshold are documented in
research/hypotheses/w26_s42_implementation_20261127.md.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from indicators.causal import atr
from indicators.regime import classify_regime

VARIANTS = ("A_directional", "B_trend_directional", "C_fade")
T_GRID = (1.5, 2.0, 2.5, 3.0, 3.5)
PRIMARY_T = 2.0
PROFILE_WINDOW = 56
UTC_HOURS = (0, 1, 2, 3, 4, 5, 6, 7, 13, 14, 15, 16, 17, 18, 19, 20)


def _validate(hourly: pd.DataFrame) -> None:
    if not {"Open", "High", "Low", "Close", "Volume"}.issubset(hourly):
        raise ValueError("Require OHLCV")
    index = hourly.index
    if (not isinstance(index, pd.DatetimeIndex) or index.tz is None
            or str(index.tz) != "UTC" or not index.is_unique
            or not index.is_monotonic_increasing or not index.equals(index.floor("h"))
            or (len(index) > 1 and not np.all(np.diff(index.as_unit("ns").asi8) == 3_600_000_000_000))):
        raise ValueError("Require contiguous UTC hourly candles")
    values = hourly[["Open", "High", "Low", "Close", "Volume"]].to_numpy(float)
    if (not np.isfinite(values).all() or (values[:, :4] <= 0).any()
            or (values[:, 4] < 0).any()
            or (hourly.High < hourly[["Open", "Close"]].max(axis=1)).any()
            or (hourly.Low > hourly[["Open", "Close"]].min(axis=1)).any()):
        raise ValueError("Invalid OHLCV")


def build_features(hourly: pd.DataFrame) -> pd.DataFrame:
    """Completed-only candles yield the next open, including prefix boundary."""
    _validate(hourly)
    returns = hourly.Close / hourly.Open - 1.0
    grouped = returns.groupby(hourly.index.hour)
    mu = grouped.transform(lambda x: x.rolling(PROFILE_WINDOW, min_periods=PROFILE_WINDOW).mean())
    sigma = grouped.transform(lambda x: x.rolling(PROFILE_WINDOW, min_periods=PROFILE_WINDOW).std(ddof=0))
    # At the close of H-1, yesterday's H is 23 rows earlier. The profile at
    # that row already contains exactly the 56 most recent completed H blocks.
    mu, sigma = mu.shift(23), sigma.shift(23)
    context = classify_regime(hourly.High, hourly.Low, hourly.Close)
    a = atr(hourly.High, hourly.Low, hourly.Close, 14)
    index = hourly.index + pd.Timedelta(hours=1)
    out = pd.DataFrame({
        "hour": index.hour,
        "last_completed_hour_open": hourly.index,
        "close": hourly.Close.to_numpy(),
        "seasonal_mean": mu.to_numpy(), "seasonal_std": sigma.to_numpy(),
        "atr": a.to_numpy(), "regime": context.regime.fillna("unknown").to_numpy(),
        "adx": context.adx.to_numpy(), "realized_vol_24h": context.realized_vol.to_numpy(),
        "vol_percentile": context.vol_percentile.to_numpy(),
    }, index=index)
    out["mean_over_std"] = out.seasonal_mean / out.seasonal_std.replace(0, np.nan)
    out["ready"] = (np.isfinite(out.atr) & out.atr.gt(0)
                    & np.isfinite(out.seasonal_mean) & np.isfinite(out.seasonal_std)
                    & out.seasonal_std.ge(0))
    rank = out.vol_percentile
    out["vol_bucket"] = np.where(rank.isna(), "unknown", np.where(rank.ge(.75), "high_vol", "low_vol"))
    out["vol_tercile"] = np.where(rank.isna(), "unknown",
        np.where(rank.lt(1/3), "low", np.where(rank.lt(2/3), "middle", "high")))
    return out


def signals(features: pd.DataFrame, variant: str, t: float = PRIMARY_T) -> pd.DataFrame:
    """Literal preregistered mean/std extremes, with only B's trend gate."""
    if variant not in VARIANTS or t not in T_GRID:
        raise ValueError("Unknown frozen W26 variant or t")
    out = features.copy()
    extreme = np.where(out.seasonal_mean.gt(t * out.seasonal_std), 1,
        np.where(out.seasonal_mean.lt(-t * out.seasonal_std), -1, 0))
    active = out.ready & out.hour.isin(UTC_HOURS)
    if variant == VARIANTS[1]:
        active &= out.regime.isin(("trend_up", "trend_down"))
    side = -extreme if variant == VARIANTS[2] else extreme
    out["threshold_t"] = float(t)
    out["signal"] = np.where(active, side, 0).astype("int8")
    out["stop_distance"] = 2.0 * out.atr
    out["target_distance"] = 4.0 * out.atr
    return out


def build_signal(hourly: pd.DataFrame, variant: str = VARIANTS[0], t: float = PRIMARY_T) -> pd.DataFrame:
    return signals(build_features(hourly), variant, t)
