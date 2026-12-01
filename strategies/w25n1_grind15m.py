"""Causal 15-minute grind and first-expansion signals for W25-N1."""
from __future__ import annotations

from collections import deque

import numpy as np
import pandas as pd

from indicators.causal import atr
from indicators.regime import classify_regime

G_GRID = (3, 4, 5, 6, 8)
PRIMARY_G = 5
VARIANTS = (
    "A_expansion_continuation",
    "B_96bar_stale_fade",
    "C_volume_gated_expansion",
)
BAR = pd.Timedelta(minutes=15)
STALE_BARS = 96


def aggregate_15m_from_1m(minute: pd.DataFrame) -> pd.DataFrame:
    """Aggregate complete UTC 15-minute bars from consecutive 1-minute OHLCV."""
    required = {"Open", "High", "Low", "Close", "Volume"}
    if not required.issubset(minute.columns):
        raise ValueError("Require 1-minute OHLCV")
    idx = minute.index
    if (not isinstance(idx, pd.DatetimeIndex) or idx.tz is None or not idx.is_unique
            or not idx.is_monotonic_increasing or not idx.equals(idx.floor("min"))
            or (len(idx) > 1 and not np.all(np.diff(idx.as_unit("ns").asi8) == 60_000_000_000))):
        raise ValueError("Require complete, ordered UTC minute candles")
    values = minute[["Open", "High", "Low", "Close", "Volume"]].to_numpy(float)
    if (not np.isfinite(values).all() or (values[:, :4] <= 0).any()
            or (values[:, 4] < 0).any()
            or (values[:, 1] < np.maximum(values[:, 0], values[:, 3])).any()
            or (values[:, 2] > np.minimum(values[:, 0], values[:, 3])).any()):
        raise ValueError("Invalid minute OHLCV")
    grouped = minute.resample("15min", label="left", closed="left", origin="start_day")
    bars = grouped.agg({"Open": "first", "High": "max", "Low": "min",
                        "Close": "last", "Volume": "sum"})
    counts = grouped["Open"].count()
    if len(bars) == 0 or not counts.eq(15).all() or bars.isna().any().any():
        raise ValueError("Every aggregated bar must contain exactly 15 completed minutes")
    return bars


def _validate(bars: pd.DataFrame) -> None:
    required = {"Open", "High", "Low", "Close", "Volume"}
    if not required.issubset(bars.columns):
        raise ValueError("Require 15-minute OHLCV")
    idx = bars.index
    if (not isinstance(idx, pd.DatetimeIndex) or idx.tz is None or not idx.is_unique
            or not idx.is_monotonic_increasing or not idx.equals(idx.floor("15min"))
            or (len(idx) > 1 and not np.all(np.diff(idx.as_unit("ns").asi8) == BAR.value))):
        raise ValueError("Require contiguous UTC-aligned 15-minute candles")
    values = bars[["Open", "High", "Low", "Close", "Volume"]].to_numpy(float)
    if (not np.isfinite(values).all() or (values[:, :4] <= 0).any()
            or (values[:, 4] < 0).any()
            or (values[:, 1] < np.maximum(values[:, 0], values[:, 3])).any()
            or (values[:, 2] > np.minimum(values[:, 0], values[:, 3])).any()):
        raise ValueError("OHLCV must be finite and valid")


def build_features(bars: pd.DataFrame, g: int = PRIMARY_G, *, range_compression: bool = True,
                   regime_features: pd.DataFrame | None = None) -> pd.DataFrame:
    """All rows are known only at the corresponding 15-minute close."""
    if g not in G_GRID:
        raise ValueError("Unknown frozen G")
    _validate(bars)
    atr14 = atr(bars.High, bars.Low, bars.Close, 14)
    body = (bars.Close - bars.Open).abs()
    ranges = bars.High - bars.Low
    small = body.le(.25 * atr14) & atr14.gt(0)
    small_run = small.shift(1).rolling(g, min_periods=g).sum().eq(g)
    if range_compression:
        compressed = (ranges.shift(1).rolling(g, min_periods=g).mean()
                      <= .5 * atr14.shift(1).rolling(g, min_periods=g).mean())
        grind = small_run & compressed
    else:
        grind = small_run
    expansion = body.ge(.6 * atr14) & atr14.gt(0)
    volume_median = bars.Volume.shift(1).rolling(96, min_periods=96).quantile(.5)

    a_trigger = np.zeros(len(bars), dtype=bool)
    a_side = np.zeros(len(bars), dtype=np.int8)
    stale = np.zeros(len(bars), dtype=bool)
    stale_side = np.zeros(len(bars), dtype=np.int8)
    stale_age = np.full(len(bars), -1, dtype=np.int16)
    event_id = np.full(len(bars), -1, dtype=np.int32)
    active: deque[tuple[int, int, int]] = deque()
    next_event_id = 0

    for i in range(len(bars)):
        new_event = bool(grind.iloc[i]) and (i == 0 or not bool(grind.iloc[i - 1]))
        if expansion.iloc[i] and active:
            _, _, event_id[i] = active[0]
            a_trigger[i] = True
            a_side[i] = 1 if bars.Close.iloc[i] > bars.Open.iloc[i] else -1
            active.clear()
        else:
            while active and i - active[0][0] >= STALE_BARS:
                start, drift_sign, expired_id = active.popleft()
                if not stale[i]:
                    stale[i] = True
                    stale_side[i] = -drift_sign
                    stale_age[i] = i - start
                    event_id[i] = expired_id
        if new_event:
            start = max(0, i - g)
            drift = float((bars.Close.iloc[start:i] - bars.Open.iloc[start:i]).sum())
            active.append((i, int(np.sign(drift)), next_event_id))
            if event_id[i] < 0:
                event_id[i] = next_event_id
            next_event_id += 1

    if regime_features is None:
        regimes = classify_regime(bars.High, bars.Low, bars.Close,
            adx_period=56, adx_threshold=25.0, vol_window=96,
            percentile_window=2880, highvol_percentile=.75)
    else:
        if not regime_features.index.equals(bars.index):
            raise ValueError("Precomputed regime rows must align with completed bars")
        regimes = regime_features
    regime = regimes.regime.fillna("unknown")
    vol_bucket = np.where(regimes.vol_percentile.isna(), "unknown",
        np.where(regimes.vol_percentile.ge(.75), "high_vol", "low_vol"))
    ready = atr14.notna() & atr14.gt(0) & regime.ne("unknown")
    return pd.DataFrame({
        "open": bars.Open, "high": bars.High, "low": bars.Low,
        "close": bars.Close, "volume": bars.Volume, "body": body,
        "atr": atr14, "small_body": small.fillna(False), "grind": grind.fillna(False),
        "grind_event": grind & ~grind.shift(1, fill_value=False),
        "event_id": event_id, "expansion": expansion.fillna(False),
        "a_trigger": a_trigger, "a_trigger_side": a_side,
        "stale": stale, "stale_side": stale_side, "stale_age": stale_age,
        "volume_median96_prior": volume_median,
        "volume_gate": bars.Volume.ge(volume_median) & volume_median.notna(),
        "ready": ready, "regime": regime.astype(str),
        "vol_percentile": regimes.vol_percentile, "vol_bucket": vol_bucket,
    }, index=bars.index)


def signals(features: pd.DataFrame, variant: str, g: int = PRIMARY_G) -> pd.DataFrame:
    if variant not in VARIANTS or g not in G_GRID:
        raise ValueError("Unknown frozen W25-N1 variant or G")
    out = features.copy()
    if variant == VARIANTS[1]:
        active, side = out.stale, out.stale_side.astype(np.int8)
    else:
        active, side = out.a_trigger.copy(), out.a_trigger_side.astype(np.int8)
        if variant == VARIANTS[2]:
            active &= out.volume_gate
    out["signal"] = np.where(active & out.ready, side, 0).astype(np.int8)
    out["stop_distance"] = 2.0 * out.atr
    out["target_distance"] = 4.0 * out.atr
    return out


def build_signal(bars: pd.DataFrame, variant: str = VARIANTS[0], g: int = PRIMARY_G) -> pd.DataFrame:
    return signals(build_features(bars, g), variant, g)
