"""W25/S41 causal completed-hour grind and expansion intents."""
from __future__ import annotations

from collections import deque

import numpy as np
import pandas as pd

from indicators.causal import atr
from indicators.regime import classify_regime

VARIANTS = ("A_expansion_continuation", "B_stale_grind_fade", "C_volume_gated_continuation")
G_GRID = (3, 4, 5, 6, 8)
PRIMARY_G = 5


def _validate(hourly: pd.DataFrame) -> None:
    required = {"Open", "High", "Low", "Close", "Volume"}
    if not required.issubset(hourly.columns):
        raise ValueError("Require OHLCV")
    index = hourly.index
    if (not isinstance(index, pd.DatetimeIndex) or index.tz is None or not index.is_unique
            or not index.is_monotonic_increasing or not index.equals(index.floor("h"))
            or (len(index) > 1 and not np.all(np.diff(index.as_unit("ns").asi8) == 3_600_000_000_000))):
        raise ValueError("Require contiguous, UTC-aligned, timezone-aware hourly candles")
    x = hourly[["Open", "High", "Low", "Close", "Volume"]].to_numpy(float)
    if (not np.isfinite(x).all() or (x[:, :4] <= 0).any() or (x[:, 4] < 0).any()
            or (x[:, 1] < np.maximum(x[:, 0], x[:, 3])).any()
            or (x[:, 2] > np.minimum(x[:, 0], x[:, 3])).any()):
        raise ValueError("OHLCV must be finite and valid")


def build_features(hourly: pd.DataFrame, g: int = PRIMARY_G) -> pd.DataFrame:
    """All feature rows become usable only at their corresponding hourly close."""
    if g not in G_GRID:
        raise ValueError("Unknown frozen grind count")
    _validate(hourly)
    a = atr(hourly.High, hourly.Low, hourly.Close, 14)
    body = (hourly.Close - hourly.Open).abs()
    candle_range = hourly.High - hourly.Low
    small = body.le(.25 * a) & a.gt(0)
    grind = (small.shift(1).rolling(g, min_periods=g).sum().eq(g)
             & (candle_range.shift(1).rolling(g, min_periods=g).mean()
                <= .5 * a.shift(1).rolling(g, min_periods=g).mean()))
    expansion = body.ge(.6 * a) & a.gt(0)
    # Volume threshold uses only the 96 completed observations before this bar.
    volume_median = hourly.Volume.shift(1).rolling(96, min_periods=96).quantile(.5)

    # A contiguous qualifying grind stretch is one event, with its onset at
    # the first candle whose preceding-G condition becomes true. The first
    # subsequent expansion consumes its watch; stale fires at age 24. If
    # separate watches overlap, oldest-event priority yields one intent/hour.
    a_trigger = np.zeros(len(hourly), dtype=bool)
    a_trigger_side = np.zeros(len(hourly), dtype=np.int8)
    stale = np.zeros(len(hourly), dtype=bool)
    stale_side = np.zeros(len(hourly), dtype=np.int8)
    stale_age = np.full(len(hourly), -1, dtype=np.int16)
    active: deque[tuple[int, int]] = deque()
    for i in range(len(hourly)):
        new_grind = bool(grind.iloc[i]) and (i == 0 or not bool(grind.iloc[i - 1]))
        if expansion.iloc[i] and (active or new_grind):
            a_trigger[i] = True
            a_trigger_side[i] = 1 if hourly.Close.iloc[i] > hourly.Open.iloc[i] else -1
            active.clear()
        else:
            while active and i - active[0][0] >= 24:
                start, drift = active.popleft()
                if not stale[i]:
                    stale[i], stale_side[i], stale_age[i] = True, -int(np.sign(drift)), i - start
        if new_grind and not expansion.iloc[i]:
            start = max(0, i - g)
            drift = float((hourly.Close.iloc[start:i] - hourly.Open.iloc[start:i]).sum())
            active.append((i, int(np.sign(drift))))

    context = classify_regime(hourly.High, hourly.Low, hourly.Close)
    regime = context.regime.fillna("unknown")
    vol_bucket = np.where(context.vol_percentile.isna(), "unknown",
                          np.where(context.vol_percentile.ge(.75), "high_vol", "low_vol"))
    ready = a.notna() & a.gt(0) & regime.ne("unknown")
    return pd.DataFrame({
        "open": hourly.Open, "high": hourly.High, "low": hourly.Low,
        "close": hourly.Close, "volume": hourly.Volume, "body": body,
        "atr": a, "small_body": small.fillna(False), "grind": grind.fillna(False),
        "grind_event": grind & ~grind.shift(1, fill_value=False),
        "expansion": expansion.fillna(False), "a_trigger": a_trigger,
        "a_trigger_side": a_trigger_side, "stale": stale, "stale_side": stale_side,
        "stale_age": stale_age, "volume_median96_prior": volume_median,
        "volume_gate": hourly.Volume.ge(volume_median) & volume_median.notna(),
        "ready": ready, "regime": regime.astype(str),
        "vol_percentile": context.vol_percentile,
        "vol_bucket": vol_bucket,
    }, index=hourly.index)


def signals(features: pd.DataFrame, variant: str, g: int = PRIMARY_G) -> pd.DataFrame:
    if variant not in VARIANTS or g not in G_GRID:
        raise ValueError("Unknown frozen W25 variant or G")
    out = features.copy()
    if variant == VARIANTS[1]:
        active = out.stale
        side = out.stale_side.astype(np.int8)
    else:
        active = out.a_trigger.copy()
        side = out.a_trigger_side.astype(np.int8)
        if variant == VARIANTS[2]:
            active &= out.volume_gate
    out["signal"] = np.where(active & out.ready, side, 0).astype(np.int8)
    out["stop_distance"] = 2.0 * out.atr
    out["target_distance"] = 4.0 * out.atr
    return out


def build_signal(hourly: pd.DataFrame, variant: str = VARIANTS[0], g: int = PRIMARY_G) -> pd.DataFrame:
    return signals(build_features(hourly, g), variant, g)
