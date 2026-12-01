"""W29 Europe-open setup and fixed-delay completed-hour acceptance.

This isolated study is long-only on the cached spot instrument. Hour-open
labels become available exactly one hour later; no caller may execute sooner.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from indicators.causal import atr
from indicators.regime import classify_regime

VARIANTS = ("A_delayed", "B_retest_hold", "C_volume")
DELAYS = (1, 2, 3, 4, 6)
BUFFERS = (0., .05, .10, .15, .20)
PRIMARY = (2, .10)
MINUTE_NS = 60_000_000_000
HOUR_NS = 60 * MINUTE_NS


def aggregate_hours(minute: pd.DataFrame) -> pd.DataFrame:
    if not isinstance(minute.index, pd.DatetimeIndex) or str(minute.index.tz) != "UTC":
        raise ValueError("UTC minute index required")
    if minute.empty or not minute.index.is_unique or not minute.index.is_monotonic_increasing:
        raise ValueError("Nonempty ordered unique minutes required")
    stamps = minute.index.as_unit("ns").asi8
    if stamps[0] % HOUR_NS or (stamps[-1] + MINUTE_NS) % HOUR_NS:
        raise ValueError("Incomplete UTC hour")
    if not np.all(np.diff(stamps) == MINUTE_NS):
        raise ValueError("Missing or non-minute observations")
    values = minute[["Open", "High", "Low", "Close", "Volume"]].to_numpy(float)
    if not np.isfinite(values).all() or (values[:, :4] <= 0).any() or (values[:, 4] < 0).any():
        raise ValueError("Invalid OHLCV")
    if ((values[:, 1] < values[:, [0, 3]].max(axis=1)).any()
            or (values[:, 2] > values[:, [0, 3]].min(axis=1)).any()
            or (values[:, 1] < values[:, 2]).any()):
        raise ValueError("Malformed OHLC")
    grouped = minute.resample("1h", label="left", closed="left")
    if not grouped.size().eq(60).all():
        raise ValueError("Require all sixty completed minutes")
    return grouped.agg({"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"})


def build_features(hourly: pd.DataFrame) -> pd.DataFrame:
    if hourly.empty or str(hourly.index.tz) != "UTC" or not hourly.index.is_unique:
        raise ValueError("UTC completed hourly candles required")
    stamps = hourly.index.as_unit("ns").asi8
    if (stamps % HOUR_NS).any() or not np.all(np.diff(stamps) == HOUR_NS):
        raise ValueError("Missing/unordered/non-hour candles")
    out = hourly.copy()
    out["atr"] = atr(out.High, out.Low, out.Close, 14)
    regimes = classify_regime(out.High, out.Low, out.Close)
    out["regime"] = regimes.regime.fillna("unknown").astype(str)
    out["vol_percentile"] = regimes.vol_percentile
    out["vol_bucket"] = np.where(regimes.vol_percentile.ge(.75), "high_vol", "low_vol")
    out.loc[regimes.vol_percentile.isna(), "vol_bucket"] = "unknown"
    out["broad_regime"] = np.where(out.regime.str.startswith("trend"), "trend",
                                   np.where(out.regime.str.startswith("chop"), "chop", "unknown"))
    out["reference_atr"] = out.atr.shift(1)
    out["overnight_high"] = out.High.shift(1).rolling(15, min_periods=15).max()
    out["overnight_low"] = out.Low.shift(1).rolling(15, min_periods=15).min()
    out["displacement"] = (out.Close.shift(1) - out.Close.shift(16)) / out.reference_atr.replace(0, np.nan)
    out["body_atr"] = (out.Close - out.Open) / out.reference_atr.replace(0, np.nan)
    out["volume_reference"] = out.Volume.shift(1).rolling(96, min_periods=96).median()
    out["ready"] = out.atr.gt(0) & out.reference_atr.gt(0) & out.regime.ne("unknown")
    out["setup"] = (out.index.hour == 8) & out.ready & out.displacement.ge(.50) & out.body_atr.ge(.25)
    out["setup"] &= out.Close.gt(out.Close.shift(1)) & out.Close.gt(out.overnight_high)
    return out


def decision_stream(features: pd.DataFrame, variant: str, delay: int, buffer: float,
                    *, acceptance: bool = True) -> pd.DataFrame:
    if variant not in VARIANTS or isinstance(delay, bool) or int(delay) != delay or delay < 0:
        raise ValueError("Invalid registered variant/delay")
    if not np.isfinite(buffer) or buffer < 0:
        raise ValueError("Invalid buffer")
    shifted = features.shift(delay)
    out = features[["Close", "atr", "regime", "broad_regime", "vol_bucket", "vol_percentile", "ready"]].copy()
    out["candidate"] = shifted.setup.eq(True)
    out["setup_at"] = out.index - pd.Timedelta(hours=delay)
    out["session_open"] = shifted.Open
    out["boundary"] = shifted.overnight_high
    out["range_low"] = shifted.overnight_low
    out["reference_atr"] = shifted.reference_atr
    out["setup_regime"] = shifted.regime.fillna("unknown")
    out["buffered_boundary"] = out.boundary + buffer * out.reference_atr
    out["acceptance_ok"] = out.Close.gt(out.buffered_boundary) if acceptance else True
    if delay:
        low = features.Low.rolling(delay, min_periods=delay).min()
        close = features.Close.rolling(delay, min_periods=delay).min()
        out["retest_ok"] = (low.le(out.buffered_boundary)
                            & low.ge(out.boundary - buffer * out.reference_atr) & close.gt(out.boundary))
    else:
        out["retest_ok"] = False
    out["volume"] = features.Volume
    out["volume_reference"] = features.volume_reference
    out["volume_ok"] = features.volume_reference.gt(0) & features.Volume.ge(features.volume_reference)
    out["signal"] = out.candidate & out.ready & out.acceptance_ok
    if variant == VARIANTS[1]:
        out["signal"] &= out.retest_ok
    elif variant == VARIANTS[2]:
        out["signal"] &= out.volume_ok
    out["signal"] = out.signal.astype("int8")
    return out
