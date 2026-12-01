"""W21/S37 completed-hour taker-flow confirm/fade variants.

The data cache has no aggressor-side field, so the registered fallback is the
candle-range-imputed taker-buy ratio documented in the implementation note.
Features are indexed by candle open; a signal becomes tradable one hour later.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from indicators.causal import atr
from indicators.regime import classify_regime

VARIANTS = ("A_confirm", "B_fade", "C_volume_filtered_fade")
P_GRID = (70, 75, 80, 85, 90)
PRIMARY_P = 80
ROLLING_HOURS = 168


def _taker_buy_ratio(hourly: pd.DataFrame) -> tuple[pd.Series, str]:
    """Return a validated aggressor ratio or the preregistered range proxy."""
    candidates = ("Taker buy base asset volume", "taker_buy_base_volume",
                  "taker_buy_volume", "TakerBuyVolume")
    field = next((name for name in candidates if name in hourly.columns), None)
    if field is not None:
        total = hourly["Volume"].astype(float)
        buy = hourly[field].astype(float)
        if (not np.isfinite(buy).all() or (buy < 0).any()
                or (buy > total + 1e-10).any()):
            raise ValueError(f"Invalid cached taker-buy volume field: {field}")
        return (buy / total.replace(0, np.nan)).clip(0, 1), f"field:{field}"
    width = (hourly.High - hourly.Low).astype(float)
    ratio = ((hourly.Close - hourly.Low) / width.replace(0, np.nan)).clip(0, 1)
    ratio = ratio.where(width.ne(0), 0.5)
    return ratio.astype(float), "range_imputed_close_location"


def build_features(hourly: pd.DataFrame) -> pd.DataFrame:
    """Build completed-hour flow, prior-window thresholds, ATR and regimes."""
    required = {"Open", "High", "Low", "Close", "Volume"}
    if not required.issubset(hourly):
        raise ValueError("Require OHLCV")
    index = hourly.index
    if (not isinstance(index, pd.DatetimeIndex) or index.tz is None
            or not index.is_unique or not index.is_monotonic_increasing
            or not index.equals(index.floor("h"))
            or (len(index) > 1 and not np.all(np.diff(index.as_unit("ns").asi8)
                                               == 3_600_000_000_000))):
        raise ValueError("Require contiguous, UTC-aligned, timezone-aware hourly candles")
    buy_ratio, source = _taker_buy_ratio(hourly)
    high = buy_ratio.rolling(ROLLING_HOURS, min_periods=ROLLING_HOURS).quantile(.8).shift(1)
    low = buy_ratio.rolling(ROLLING_HOURS, min_periods=ROLLING_HOURS).quantile(.2).shift(1)
    volume_p60 = (hourly.Volume.astype(float)
                  .rolling(ROLLING_HOURS, min_periods=ROLLING_HOURS)
                  .quantile(.6).shift(1))
    atr14 = atr(hourly.High, hourly.Low, hourly.Close, 14)
    context = classify_regime(hourly.High, hourly.Low, hourly.Close)
    regime = context.regime.fillna("unknown")
    ready = (np.isfinite(atr14) & atr14.gt(0) & regime.ne("unknown")
             & high.notna() & low.notna() & volume_p60.notna())
    return pd.DataFrame({
        "close": hourly.Close.astype(float), "volume": hourly.Volume.astype(float),
        "flow_ratio": buy_ratio, "flow_source": source,
        "threshold_80": high, "threshold_20": low, "volume_p60": volume_p60,
        "high_flow": buy_ratio.gt(high), "low_flow": buy_ratio.lt(low),
        "high_volume": hourly.Volume.gt(volume_p60), "atr": atr14,
        "ready": ready.astype(bool), "regime": regime,
        "vol_percentile": context.vol_percentile,
        "vol_bucket": np.where(context.vol_percentile.isna(), "unknown",
                               np.where(context.vol_percentile.ge(.75), "high_vol", "low_vol")),
    }, index=index)


def signals(features: pd.DataFrame, variant: str, percentile: int = PRIMARY_P) -> pd.DataFrame:
    """Apply symmetric threshold confirm/fade arms at the requested percentile."""
    if variant not in VARIANTS or percentile not in P_GRID:
        raise ValueError("Unknown frozen W21 variant or percentile")
    out = features.copy()
    ratio = out.flow_ratio
    hi = ratio.rolling(ROLLING_HOURS, min_periods=ROLLING_HOURS).quantile(
        percentile / 100).shift(1)
    lo = ratio.rolling(ROLLING_HOURS, min_periods=ROLLING_HOURS).quantile(
        1 - percentile / 100).shift(1)
    high_flow, low_flow = ratio.gt(hi), ratio.lt(lo)
    if variant == VARIANTS[0]:
        long, short = high_flow, low_flow
    else:
        active = high_flow | low_flow
        if variant == VARIANTS[2]:
            active &= out.high_volume
        long, short = low_flow & active, high_flow & active
    out["threshold_high"], out["threshold_low"] = hi, lo
    out["signal"] = np.select([out.ready & long, out.ready & short], [1, -1], default=0).astype("int8")
    out["stop_distance"] = 1.5 * out.atr
    out["target_distance"] = 3.0 * out.atr
    out["percentile"] = int(percentile)
    return out


def build_signal(hourly: pd.DataFrame, variant: str = VARIANTS[0],
                 percentile: int = PRIMARY_P) -> pd.DataFrame:
    return signals(build_features(hourly), variant, percentile)
