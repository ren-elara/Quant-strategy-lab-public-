"""W28 completed-hour minute-path efficiency features and signals."""
from __future__ import annotations

import numpy as np
import pandas as pd

from indicators.regime import classify_regime

Q_GRID = (0.70, 0.75, 0.80, 0.85, 0.90)
PRIMARY_Q = 0.80
VARIANTS = ("A_efficient_continuation", "B_efficient_reversal", "C_inefficient_reversal")
MINUTE_NS = 60_000_000_000


def validate_minutes(minute: pd.DataFrame) -> None:
    if not isinstance(minute.index, pd.DatetimeIndex) or minute.index.tz is None:
        raise ValueError("Minute inputs require a timezone-aware DatetimeIndex")
    if minute.empty or not minute.index.is_unique or not minute.index.is_monotonic_increasing:
        raise ValueError("Minute inputs must be nonempty, unique, ordered observations")
    if not np.all(np.diff(minute.index.as_unit("ns").asi8) == MINUTE_NS):
        raise ValueError("Minute inputs contain gaps or non-minute steps")
    needed = ("Open", "High", "Low", "Close", "Volume")
    if any(c not in minute for c in needed):
        raise ValueError("Minute OHLCV columns are required")
    v = minute.loc[:, needed].to_numpy(float)
    if not np.isfinite(v).all() or (v[:, :4] <= 0).any() or (v[:, 4] < 0).any():
        raise ValueError("Minute OHLCV must be finite, positive (zero volume allowed)")
    if ((minute.High < minute.Open) | (minute.High < minute.Close)
            | (minute.Low > minute.Open) | (minute.Low > minute.Close)
            | (minute.High < minute.Low)).any():
        raise ValueError("Malformed OHLC minute candle")
    if minute.index[0] != minute.index[0].floor("h") or minute.index[-1] + pd.Timedelta(minutes=1) != (minute.index[-1] + pd.Timedelta(minutes=1)).floor("h"):
        raise ValueError("Minute history must begin and end on complete UTC-hour boundaries")
    if not minute.index.equals(minute.index.tz_convert("UTC")):
        raise ValueError("Minute inputs must be UTC")


def aggregate_completed_hours(minute: pd.DataFrame) -> pd.DataFrame:
    """Aggregate only full observed hours; reject gaps and partial-hour inputs."""
    validate_minutes(minute)
    grouped = minute.resample("1h", closed="left", label="left")
    counts = grouped.size()
    if counts.empty or not (counts == 60).all():
        raise ValueError("Every aggregated hour must contain exactly 60 complete minutes")
    out = grouped.agg({"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"})
    if len(out) * 60 != len(minute):
        raise ValueError("Incomplete hourly aggregation")
    return out


def path_efficiency(minute: pd.DataFrame, hourly: pd.DataFrame | None = None) -> pd.Series:
    """PER = absolute completed-hour log displacement / minute path length."""
    validate_minutes(minute)
    if hourly is None:
        hourly = aggregate_completed_hours(minute)
    closes = minute.Close.to_numpy(float)
    opens = minute.Open.to_numpy(float)
    # Reset each hour's first increment to its own first 1m open; minute-boundary
    # gaps between adjacent hours are outside both completed-hour signal paths.
    minute_close = closes.reshape(-1, 60)
    minute_open = opens.reshape(-1, 60)
    increments = np.empty_like(minute_close)
    increments[:, 0] = np.log(minute_close[:, 0] / minute_open[:, 0])
    increments[:, 1:] = np.log(minute_close[:, 1:] / minute_close[:, :-1])
    path_length = np.abs(increments).sum(axis=1)
    signed = increments.sum(axis=1)
    # Numerator exactly matches hourly Close/Open on continuous 1m observations.
    if not np.allclose(signed, np.log(hourly.Close.to_numpy() / hourly.Open.to_numpy()), rtol=1e-12, atol=1e-12):
        raise ValueError("Minute-path displacement does not reconcile to hourly OHLC")
    result = np.divide(np.abs(signed), path_length, out=np.full(len(path_length), np.nan), where=path_length > 0)
    if np.any((result[np.isfinite(result)] < -1e-12) | (result[np.isfinite(result)] > 1 + 1e-12)):
        raise ValueError("PER outside its theoretical [0,1] bounds")
    return pd.Series(result, index=hourly.index, name="per")


def build_features(minute: pd.DataFrame) -> pd.DataFrame:
    hourly = aggregate_completed_hours(minute)
    per = path_efficiency(minute, hourly)
    regimes = classify_regime(hourly.High, hourly.Low, hourly.Close)
    out = hourly.copy()
    out["per"] = per
    out["return"] = np.log(out.Close / out.Open)
    out["regime"] = regimes.regime
    out["vol_percentile"] = regimes.vol_percentile
    out["vol_bucket"] = np.where(regimes.vol_percentile >= 0.75, "high_vol", "low_vol")
    out.loc[regimes.vol_percentile.isna(), "vol_bucket"] = "unknown"
    out["broad_regime"] = np.where(regimes.regime.str.startswith("trend", na=False), "trend",
                            np.where(regimes.regime.str.startswith("chop", na=False), "chop", "unknown"))
    return out


def signal_frame(features: pd.DataFrame, variant: str, q: float) -> pd.DataFrame:
    if variant not in VARIANTS:
        raise ValueError(f"Unknown W28 variant {variant}")
    if not np.isfinite(q) or not 0.5 < q < 1:
        raise ValueError("q must be in (0.5, 1)")
    reference = features.per.rolling(720, min_periods=720).quantile(q, interpolation="linear").shift(1)
    low_reference = features.per.rolling(720, min_periods=720).quantile(1-q, interpolation="linear").shift(1)
    high = features.per.ge(reference) & reference.notna()
    low = features.per.le(low_reference) & low_reference.notna()
    sign = np.sign(features["return"]).astype(float)
    out = pd.DataFrame(index=features.index)
    if variant == VARIANTS[0]:
        out["signal"] = np.where(high & sign.ne(0), sign, 0).astype("int8")
    elif variant == VARIANTS[1]:
        out["signal"] = np.where(high & sign.ne(0), -sign, 0).astype("int8")
    else:
        out["signal"] = np.where(low & sign.ne(0), -sign, 0).astype("int8")
    out["per"] = features.per
    out["reference"] = reference
    out["low_reference"] = low_reference
    out["hourly_return"] = features["return"]
    out["regime"] = features.regime.fillna("unknown").astype(str)
    out["broad_regime"] = features.broad_regime
    out["vol_bucket"] = features.vol_bucket
    out["vol_percentile"] = features.vol_percentile
    return out
