"""W18/S31 causal squeeze-release range escapes.

All rows are indexed by the hourly candle OPEN and become available at its
close, one hour later.  The caller supplies the account-dependent state
(flat, pending, or held) to the execution state machine; these features never
look ahead or independently turn overlapping releases into orders.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from indicators.causal import atr
from indicators.regime import classify_regime

QUANTILE = 0.80
VARIANTS = ("A_release_close", "B_one_close", "C_two_closes")
REGIMES = ("trend_up", "trend_down", "chop_lowvol", "chop_highvol", "unknown")


def build_features(hourly: pd.DataFrame, quantile: float = QUANTILE) -> pd.DataFrame:
    """Return completed-hour squeeze, range, ATR and attribution features.

    Squeeze/release calculations exactly retain W17's BB/KC width ratio and
    720-prior-hour linear threshold. ``escape_direction`` compares the
    release close against the last compressed candle's high/low. Candidate
    confirmation and account state are handled by the replay engine.
    """
    if quantile != QUANTILE:
        raise ValueError("W18 fixes the W17 squeeze quantile at 0.80")
    required = {"Open", "High", "Low", "Close", "Volume"}
    if not required.issubset(hourly.columns):
        raise ValueError(f"Missing OHLCV columns: {sorted(required - set(hourly.columns))}")
    if (not hourly.index.is_unique or not hourly.index.is_monotonic_increasing
            or hourly.index.tz is None):
        raise ValueError("Require ordered, unique, timezone-aware hourly candles")

    atr14 = atr(hourly.High, hourly.Low, hourly.Close, 14)
    atr20 = atr(hourly.High, hourly.Low, hourly.Close, 20)
    ratio = 4 * hourly.Close.rolling(20, min_periods=20).std(ddof=0) / (3 * atr20.replace(0, np.nan))
    threshold = ratio.shift(1).rolling(720, min_periods=720).quantile(
        QUANTILE, interpolation="linear")
    squeeze = (ratio <= threshold) & threshold.notna()
    release = squeeze.shift(1, fill_value=False) & ~squeeze & (ratio > ratio.shift(1)) & threshold.notna()

    prior_high, prior_low = hourly.High.shift(1), hourly.Low.shift(1)
    direction = pd.Series(0, index=hourly.index, dtype="int8")
    direction.loc[release & (hourly.Close > prior_high)] = 1
    direction.loc[release & (hourly.Close < prior_low)] = -1
    boundary = pd.Series(np.nan, index=hourly.index, dtype=float)
    boundary.loc[direction.eq(1)] = prior_high.loc[direction.eq(1)]
    boundary.loc[direction.eq(-1)] = prior_low.loc[direction.eq(-1)]

    regime = classify_regime(hourly.High, hourly.Low, hourly.Close)
    labels = regime.regime.fillna("unknown").astype("string")
    feature_ready = (np.isfinite(pd.concat([atr14, ratio, threshold], axis=1)).all(axis=1)
                     & (atr14 > 0))
    # Keep the W17 release definition intact. Regime availability is a
    # separate entry/confirmation gate, so unknown context never backfills.
    ready = feature_ready & labels.ne("unknown")
    vol_bucket = np.where(regime.vol_percentile.isna(), "unknown",
                          np.where(regime.vol_percentile >= .75, "highvol", "lowvol"))
    return pd.DataFrame({
        "atr": atr14,
        "ratio": ratio,
        "threshold": threshold,
        "squeeze": squeeze,
        "release": release & feature_ready,
        "escape_direction": direction.where(release & feature_ready, 0).astype("int8"),
        "boundary": boundary.where(release & feature_ready),
        "ready": ready,
        "regime": labels,
        "vol_bucket": vol_bucket,
        "close": hourly.Close,
        "high": hourly.High,
        "low": hourly.Low,
    }, index=hourly.index)


def confirms(close: float, boundary: float, direction: int) -> bool:
    """Strict, same-side close beyond the candidate's unchanged boundary."""
    if direction not in (-1, 1) or not np.isfinite(close) or not np.isfinite(boundary):
        return False
    return bool(close > boundary if direction > 0 else close < boundary)
