"""Causal ADX/directional-movement and realized-volatility regime classifier.

Inputs are aligned, chronologically ordered, completed OHLC bars. Signals using
these labels may execute no earlier than the next bar. Defaults target 1h bars:
24 returns for realized volatility, compared with 720 *previous* valid estimates.
Warm-up labels are missing; callers must treat them as ineligible for trading.
"""
from numbers import Integral

import numpy as np
import pandas as pd

from .causal import adx, wilder


def classify_regime(high, low, close, adx_period=14, adx_threshold=25.0,
                    vol_window=24, percentile_window=720, highvol_percentile=0.75):
    """Return ``adx``, ``realized_vol``, ``vol_percentile`` and ``regime``.

    RV is the population standard deviation of trailing log returns, without
    annualization. Its empirical percentile is the fraction of the preceding
    ``percentile_window`` RV estimates strictly below the current RV (ties do
    not count). No current/future observations enter the reference sample.

    ADX >= threshold denotes a trend; Wilder-smoothed +DM > -DM means up,
    otherwise down. Below threshold, percentile >= highvol_percentile denotes
    high-vol chop. Trend takes precedence over volatility. All diagnostics must
    be available before assigning one of the four labels. ADX follows the
    existing causal module's seeding; zero-range histories remain unclassified.
    Window lengths count bars, so callers must configure other timeframes.
    """
    for name, value, minimum in [("adx_period", adx_period, 2),
                                  ("vol_window", vol_window, 2),
                                  ("percentile_window", percentile_window, 1)]:
        if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
            raise ValueError(f"{name} must be an integer >= {minimum}")
    if not np.isfinite(adx_threshold) or not 0 < adx_threshold <= 100:
        raise ValueError("adx_threshold must be in (0, 100]")
    if not np.isfinite(highvol_percentile) or not 0 < highvol_percentile <= 1:
        raise ValueError("highvol_percentile must be in (0, 1]")

    high, low, close = (pd.Series(x, copy=False, dtype=float) for x in (high, low, close))
    if not high.index.equals(close.index) or not low.index.equals(close.index):
        raise ValueError("OHLC inputs must have identical indexes")
    if not close.index.is_unique or not close.index.is_monotonic_increasing:
        raise ValueError("OHLC inputs must be unique and chronologically ordered")
    values = np.column_stack([high.to_numpy(), low.to_numpy(), close.to_numpy()])
    if (not np.isfinite(values).all() or (values <= 0).any()
            or (high < close).any() or (low > close).any()):
        raise ValueError("OHLC inputs must be finite, positive and satisfy Low <= Close <= High")

    strength = adx(high, low, close, adx_period)
    up, down = high.diff(), -low.diff()
    plus = wilder(up.where((up > down) & (up > 0), 0.0), adx_period)
    minus = wilder(down.where((down > up) & (down > 0), 0.0), adx_period)
    realized_vol = np.log(close).diff().rolling(vol_window, min_periods=vol_window).std(ddof=0)
    # Min-rank minus one counts strictly smaller values. The current estimate
    # cannot count itself, leaving exactly percentile_window prior references.
    percentile = (realized_vol.rolling(percentile_window + 1,
                                      min_periods=percentile_window + 1)
                  .rank(method="min").sub(1).div(percentile_window))
    ready = strength.notna() & realized_vol.notna() & percentile.notna()
    trend = strength >= adx_threshold
    highvol = percentile >= highvol_percentile
    labels = pd.Series(pd.NA, index=close.index, dtype="string")
    labels.loc[ready & trend & (plus > minus)] = "trend_up"
    labels.loc[ready & trend & (plus <= minus)] = "trend_down"
    labels.loc[ready & ~trend & highvol] = "chop_highvol"
    labels.loc[ready & ~trend & ~highvol] = "chop_lowvol"
    return pd.DataFrame({"adx": strength, "realized_vol": realized_vol,
                         "vol_percentile": percentile, "regime": labels}, index=close.index)
