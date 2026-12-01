"""Class 06-N2: causal completed-hour Donchian breakout delay variants.

The caller supplies hourly bars aggregated from the validated one-minute cache.
Each row is a completed hour labelled by its opening timestamp.  A signal on
row ``t`` is therefore available at ``t + 1h`` and is filled by the shared
engine on the next one-minute open.  The delayed variants retain the frozen
breakout's direction and schedule a decision after a fixed number of later
completed hours; the confirmation test is evaluated only on the scheduled
completed-hour close.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from indicators.causal import atr
from indicators.regime import classify_regime


VARIANTS = ("A_undelayed_control", "B_delay_confirm", "C_delay_only")
PARAMETERS = {
    "entry_lookback": 20,
    "atr_period": 14,
    "atr_buffer": 0.25,
    "volume_multiple": 1.5,
    "volume_lookback": 24,
    "delay_hours": 1,
    "stop_atr": 2.0,
    "target_atr": 3.0,
    "max_hold_minutes": 24 * 60,
    "trailing": True,
    "min_trades_90d": 6,
}
REQUIRED_TIMEFRAMES = ("1h", "1m")
DECISION_TIMEFRAME = "1h"
DATA_ASSET = "BTC"


def _validate_hourly(df: pd.DataFrame) -> None:
    required = {"Open", "High", "Low", "Close", "Volume"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"hourly frame missing columns: {sorted(missing)}")
    if not isinstance(df.index, pd.DatetimeIndex) or df.index.tz is None:
        raise ValueError("hourly frame requires a timezone-aware index")
    if not df.index.is_unique or not df.index.is_monotonic_increasing:
        raise ValueError("hourly frame index must be unique and increasing")
    if len(df) > 1 and not (df.index.to_series().diff().dropna() == pd.Timedelta(hours=1)).all():
        raise ValueError("hourly frame must have contiguous one-hour rows")
    values = df[["Open", "High", "Low", "Close", "Volume"]].to_numpy(dtype=float)
    if not np.isfinite(values).all() or (values[:, :4] <= 0).any() or (values[:, 4] < 0).any():
        raise ValueError("hourly OHLCV values must be finite and positive")
    if ((df.Low > df.High) | (df.Close < df.Low) | (df.Close > df.High)).any():
        raise ValueError("hourly OHLC relationships are invalid")


def build_signal_variant(
    df: pd.DataFrame,
    variant: str,
    *,
    entry_lookback: int = 20,
    atr_buffer: float = 0.25,
    volume_multiple: float = 1.5,
    volume_lookback: int = 24,
    delay_hours: int = 1,
) -> pd.DataFrame:
    """Build one frozen variant using only information known at each close.

    All three arms start from the same A-qualified breakout: a 20-hour
    Donchian departure with the displacement and trailing-volume conditions.
    A emits at that breakout close.  B emits only when the exactly scheduled
    later close is strictly farther in the breakout direction.  C emits at
    that same schedule without the farther-close test.  ``delay_hours`` is a
    preregistered diagnostic for B/C and is ignored for A, whose control is
    intentionally undelayed.
    """
    if variant not in VARIANTS:
        raise ValueError(f"unknown Class 06-N2 variant: {variant}")
    if isinstance(entry_lookback, bool) or int(entry_lookback) != entry_lookback or entry_lookback < 2:
        raise ValueError("entry_lookback must be an integer >= 2")
    if not np.isfinite(atr_buffer) or atr_buffer < 0:
        raise ValueError("atr_buffer must be finite and non-negative")
    if isinstance(volume_lookback, bool) or int(volume_lookback) != volume_lookback or volume_lookback < 2:
        raise ValueError("volume_lookback must be an integer >= 2")
    if not np.isfinite(volume_multiple) or volume_multiple <= 0:
        raise ValueError("volume_multiple must be positive")
    if isinstance(delay_hours, bool) or int(delay_hours) != delay_hours or delay_hours < 1:
        raise ValueError("delay_hours must be a positive integer")
    _validate_hourly(df)

    # Every rolling statistic is shifted before it is compared with the
    # current completed hour.  This excludes the decision bar itself.
    upper = df.High.shift(1).rolling(entry_lookback, min_periods=entry_lookback).max()
    lower = df.Low.shift(1).rolling(entry_lookback, min_periods=entry_lookback).min()
    atr14 = atr(df.High, df.Low, df.Close, 14)
    trailing_median = df.Volume.shift(1).rolling(volume_lookback, min_periods=volume_lookback).median()
    regime = classify_regime(df.High, df.Low, df.Close).regime

    ready = upper.notna() & lower.notna() & atr14.notna()
    ready &= trailing_median.notna()
    volume_ok = df.Volume >= volume_multiple * trailing_median
    distance = atr_buffer * atr14
    breakout_long = ready & (df.Close >= upper + distance)
    breakout_short = ready & (df.Close <= lower - distance)
    breakout_long &= volume_ok
    breakout_short &= volume_ok

    signal = pd.Series(0, index=df.index, dtype="int64")
    setup_direction = pd.Series(0, index=df.index, dtype="int64")
    setup_boundary = pd.Series(np.nan, index=df.index, dtype=float)
    setup_age = pd.Series(np.nan, index=df.index, dtype=float)
    origin_index = pd.Series(np.nan, index=df.index, dtype=float)
    farther_ok = pd.Series(False, index=df.index, dtype=bool)
    breakout_direction = pd.Series(0, index=df.index, dtype="int64")
    breakout_direction.loc[breakout_long] = 1
    breakout_direction.loc[breakout_short] = -1
    breakout_close = df.Close.where(breakout_direction != 0)
    if variant == "A_undelayed_control":
        signal = breakout_direction.copy()
        setup_direction = signal.copy()
        setup_boundary = upper.where(signal > 0, lower.where(signal < 0))
        setup_age = setup_direction.where(setup_direction != 0).replace(0, np.nan)
        origin_index.loc[signal != 0] = np.arange(len(df), dtype=float)[signal.to_numpy() != 0]
        farther_ok.loc[signal != 0] = True
    else:
        # A scheduled origin is a pure index offset.  It cannot read a future
        # row while constructing the origin row, and the confirmation is
        # evaluated only when that later completed hour is available.
        delay = int(delay_hours)
        origin_direction = breakout_direction.shift(delay).fillna(0).astype("int64")
        origin_close = breakout_close.shift(delay)
        is_farther = ((origin_direction > 0) & (df.Close > origin_close)) | ((origin_direction < 0) & (df.Close < origin_close))
        accepted = origin_direction.ne(0)
        if variant == "B_delay_confirm":
            accepted &= is_farther
        signal = origin_direction.where(accepted, 0)
        setup_direction = signal.copy()
        setup_boundary = upper.shift(delay).where(signal > 0, lower.shift(delay).where(signal < 0))
        setup_age.loc[accepted] = delay
        origin_index.loc[accepted] = (np.arange(len(df), dtype=float) - delay)[accepted.to_numpy()]
        farther_ok = is_farther & accepted

    regime_known = regime.notna()
    close_long = (regime_known & regime.ne("trend_up")).fillna(False)
    close_short = (regime_known & regime.ne("trend_down")).fillna(False)
    # A signal's regime-loss flag is evaluated on later rows by the engine;
    # retaining the current-row label makes the exit decision auditable.
    out = pd.DataFrame(index=df.index)
    out["signal"] = signal
    out["atr"] = atr14
    out["stop_distance"] = 2.0 * atr14
    out["target_distance"] = 3.0 * atr14
    out["position_size"] = (0.01 * df.Close / out.atr.replace(0, np.nan)).clip(upper=1).fillna(0)
    out["regime"] = regime
    out["eligible_long"] = ready.fillna(False)
    out["eligible_short"] = ready.fillna(False)
    out["close_long"] = close_long.astype(bool)
    out["close_short"] = close_short.astype(bool)
    out["trail_stop_long"] = df.Close - 2.0 * atr14
    out["trail_stop_short"] = df.Close + 2.0 * atr14
    out["max_hold_minutes"] = float(24 * 60)
    out["boundary_upper"] = upper
    out["boundary_lower"] = lower
    out["volume_reference_median"] = trailing_median
    out["volume_ok"] = volume_ok.fillna(False).astype(bool)
    out["breakout_long"] = breakout_long.fillna(False).astype(bool)
    out["breakout_short"] = breakout_short.fillna(False).astype(bool)
    out["breakout_direction"] = breakout_direction
    out["breakout_close"] = breakout_close
    out["breakout_origin_index"] = origin_index
    out["farthest_close_ok"] = farther_ok
    out["setup_direction"] = setup_direction
    out["setup_boundary"] = setup_boundary
    out["setup_age_hours"] = setup_age
    return out


def build_signal(df: pd.DataFrame, **kwargs) -> pd.DataFrame:
    """Default API uses the preregistered undelayed control."""
    return build_signal_variant(df, "A_undelayed_control", **kwargs)

