"""C06-N4 risk-ATR alignment around the unchanged C06-N3 B signal."""
from __future__ import annotations

from numbers import Integral

import numpy as np
import pandas as pd

from indicators.causal import atr
from strategies.c06n3_maker_acceptance import (
    ENGINE_COLUMNS,
    acceptance,
    features as c06n3_features,
)


def _utc_frame(frame: pd.DataFrame, label: str) -> None:
    if not isinstance(frame.index, pd.DatetimeIndex) or frame.index.tz is None:
        raise ValueError(f"{label} requires a timezone-aware DatetimeIndex")
    if str(frame.index.tz) != "UTC":
        raise ValueError(f"{label} index must be UTC")
    if not frame.index.is_unique or not frame.index.is_monotonic_increasing:
        raise ValueError(f"{label} index must be unique and ordered")


def aggregate_complete_minutes(minute: pd.DataFrame, timeframe_hours: int) -> pd.DataFrame:
    """Aggregate contiguous UTC minute bars; omit only incomplete edge bins."""
    if isinstance(timeframe_hours, bool) or not isinstance(timeframe_hours, Integral):
        raise ValueError("timeframe_hours must be an integer")
    if timeframe_hours < 1 or timeframe_hours > 24 or 24 % timeframe_hours:
        raise ValueError("timeframe_hours must divide a UTC day")
    _utc_frame(minute, "minute input")
    required = ["Open", "High", "Low", "Close", "Volume"]
    if any(column not in minute for column in required):
        raise ValueError("Minute OHLCV columns are required")
    if len(minute) > 1 and not (minute.index.to_series().diff().dropna() ==
                                pd.Timedelta(minutes=1)).all():
        raise ValueError("Minute input must be contiguous; gaps are not filled")
    values = minute[required].to_numpy(float)
    if (not np.isfinite(values).all() or (values[:, :4] <= 0).any() or
            (values[:, 4] < 0).any() or
            ((minute.Low > minute[["Open", "Close"]].min(axis=1)) |
             (minute.High < minute[["Open", "Close"]].max(axis=1))).any()):
        raise ValueError("Invalid minute OHLCV")
    grouped = minute.resample(f"{int(timeframe_hours)}h", origin="epoch",
                              label="left", closed="left")
    result = grouped.agg({"Open": "first", "High": "max", "Low": "min",
                         "Close": "last", "Volume": "sum"})
    count = grouped["Close"].count()
    return result.loc[count.eq(int(timeframe_hours) * 60)].copy()


def completed_atr_asof_hourly(
    hourly: pd.DataFrame,
    risk_bars: pd.DataFrame,
    timeframe_hours: int,
    period: int = 14,
) -> pd.Series:
    """Map only fully completed risk bars to the completed-hour decision clock."""
    if isinstance(timeframe_hours, bool) or not isinstance(timeframe_hours, Integral):
        raise ValueError("timeframe_hours must be an integer")
    if timeframe_hours < 1 or timeframe_hours > 24 or 24 % timeframe_hours:
        raise ValueError("timeframe_hours must divide a UTC day")
    if isinstance(period, bool) or not isinstance(period, Integral) or period < 1:
        raise ValueError("period must be a positive integer")
    _utc_frame(hourly, "hourly decisions")
    _utc_frame(risk_bars, "risk bars")
    if len(hourly) > 1 and not (hourly.index.to_series().diff().dropna() ==
                                pd.Timedelta(hours=1)).all():
        raise ValueError("Hourly decision bars must be contiguous")
    bar_duration = pd.Timedelta(hours=int(timeframe_hours))
    if len(risk_bars) > 1 and not (risk_bars.index.to_series().diff().dropna() ==
                                   bar_duration).all():
        raise ValueError("Risk bars must be contiguous")
    required = ["High", "Low", "Close"]
    if any(column not in risk_bars for column in required):
        raise ValueError("Risk-bar High, Low, and Close columns are required")
    if not (risk_bars.index == risk_bars.index.floor(bar_duration)).all():
        raise ValueError("Risk bars must be aligned to their UTC timeframe")

    risk = atr(risk_bars.High, risk_bars.Low, risk_bars.Close, int(period))
    available_ns = (risk_bars.index + bar_duration).as_unit("ns").asi8
    decision_available_ns = (hourly.index + pd.Timedelta(hours=1)).as_unit("ns").asi8
    positions = np.searchsorted(available_ns, decision_available_ns, side="right") - 1
    mapped = np.full(len(hourly), np.nan, dtype=float)
    valid = positions >= 0
    mapped[valid] = risk.to_numpy(float)[positions[valid]]
    return pd.Series(mapped, index=hourly.index, name=f"atr{period}_{timeframe_hours}h")


def risk_atr_from_minutes(
    hourly: pd.DataFrame,
    minute: pd.DataFrame,
    timeframe_hours: int = 4,
    period: int = 14,
) -> pd.Series:
    bars = aggregate_complete_minutes(minute, timeframe_hours)
    return completed_atr_asof_hourly(hourly, bars, timeframe_hours, period)


def build_c06n4_signal(
    hourly: pd.DataFrame,
    risk_atr: pd.Series,
    score_start: str | pd.Timestamp,
    *,
    stop_atr: float = 2.0,
    target_atr: float = 4.0,
) -> pd.DataFrame:
    """Use B's unchanged hourly acceptance, substituting risk ATR only."""
    if not np.isfinite(stop_atr) or stop_atr <= 0:
        raise ValueError("Positive finite stop multiplier required")
    if not np.isfinite(target_atr) or target_atr <= 0:
        raise ValueError("Positive finite target multiplier required")
    if not risk_atr.index.equals(hourly.index):
        raise ValueError("Risk ATR must align exactly with hourly decisions")
    risk_values = risk_atr.to_numpy(float)
    if np.isinf(risk_values).any() or (risk_atr.dropna() <= 0).any():
        raise ValueError("Risk ATR must be positive when available")

    f = c06n3_features(hourly)
    out = acceptance(f, "B_retest_maker", score_start)
    for name in ("atr", "boundary_upper", "exit_lower", "volume_reference",
                 "regime", "vol_percentile", "origin"):
        out[name] = f[name]
    out["risk_atr"] = risk_atr
    out["risk_timeframe_hours"] = np.nan
    out["stop_distance"] = float(stop_atr) * risk_atr
    out["target_distance"] = float(target_atr) * risk_atr
    out["eligible_long"] = (f.ready & f.regime.eq("trend_up").fillna(False)).astype(bool)
    out["eligible_short"] = False
    out["close_long"] = ((f.Close < f.exit_lower) |
                         f.regime.ne("trend_up").fillna(False)).astype(bool)
    out["close_short"] = False
    out["trail_stop_long"] = f.Close - float(stop_atr) * risk_atr
    out["trail_stop_short"] = np.nan
    out["max_hold_minutes"] = 72.0 * 60
    return out


def engine_view(frame: pd.DataFrame) -> pd.DataFrame:
    """Return the native runner contract in its frozen column order."""
    return frame.loc[:, ENGINE_COLUMNS].copy()
