"""H22W3: a fresh expansion in hourly realized volatility-of-volatility.

Frozen specification: H22W3-VOV-20261127 in research/RESEARCH_LOG.md.
Inputs are completed candles labelled by their open; execution is next minute
after the hourly close. This is a long-only spot expression of a volatility
transition, with no price-channel, moving-average or ADX entry requirement.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .common import result, size
from .multitimeframe import evidence_mask

DATA_ASSET = "BTC"
REQUIRED_TIMEFRAMES = ("1h", "1m")
DECISION_TIMEFRAME = "1h"
PARAMETERS = {
    "rv_bars": 24, "vov_bars": 12, "reference_bars": 720,
    "on_quantile": .80, "off_quantile": .50,
    "rv_expansion_lag": 6, "rv_expansion_min": 1.15,
    "atr_period": 14, "stop_atr": 6., "target_atr": 9.,
    "trailing": False, "max_hold_minutes": 2880, "min_trades_90d": 6,
}


def diagnostics(df):
    """Trailing population estimates with strictly prior threshold samples."""
    r = np.log(df.Close).diff()
    rv = r.rolling(24, min_periods=24).std(ddof=0)
    change = np.log(rv.where(rv > 0)).diff()
    vov = change.rolling(12, min_periods=12).std(ddof=0)
    reference = vov.shift(1).rolling(720, min_periods=720)
    on, off = reference.quantile(.80), reference.quantile(.50)
    ratio = rv / rv.shift(6).where(rv.shift(6) > 0)
    crossing = (vov > on) & (vov.shift(1) <= on.shift(1))
    return pd.DataFrame({
        "log_return": r, "realized_vol": rv, "vol_of_vol": vov,
        "vov_on_prior": on, "vov_off_prior": off,
        "rv_expansion_ratio": ratio, "vov_transition": crossing,
        "rv_rising": rv > rv.shift(1),
    }, index=df.index)


def build_signal(df, *, timeframes=None, regime=None, health=None,
                 frequency=None, round_trip_cost=.003):
    """Health/frequency must be supplied prospectively; missing means off."""
    features = diagnostics(df)
    out = result(df, pd.Series(0, index=df.index), 6., 9.)
    ready = (features.drop(columns=["vov_transition", "rv_rising"]).notna().all(axis=1)
             & features.vov_on_prior.shift(1).notna() & out.atr.notna())
    eligible = (ready & evidence_mask(df, health, frequency)).fillna(False)
    room = out.target_distance / df.Close > 2 * round_trip_cost
    entry = (eligible & features.vov_transition
             & (features.rv_expansion_ratio >= 1.15) & features.rv_rising
             & (features.log_return > 0) & room)
    out.loc[entry, "signal"] = 1
    close = ((features.vol_of_vol <= features.vov_off_prior)
             | (features.rv_expansion_ratio < 1.)).fillna(False)
    return out.assign(
        eligible_long=eligible, eligible_short=False,
        close_long=close, close_short=False,
        max_hold_minutes=2880,
    ).join(features).assign(position_size=size(df))
