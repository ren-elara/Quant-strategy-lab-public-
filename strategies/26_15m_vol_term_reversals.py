"""Preregistered BTC-USDT realized-volatility conditioned reversals.

Both variants use completed 15m bars and prior-only volatility thresholds.
Exact rules and falsifiers were preregistered in research/RESEARCH_LOG.md.
The 1m small-account replay treats this as fully funded spot and rejects
short orders rather than assuming borrowing.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from indicators.causal import bollinger
from .common import result, size
from .multitimeframe import evidence_mask, shared_regime

REQUIRED_TIMEFRAMES = ("15m", "1m")
DECISION_TIMEFRAME = "15m"
PARAMETERS_BY_VARIANT = {
    "elevated_relative_vol_chop_reversal": {
        "rv_fast_bars": 96, "rv_slow_bars": 2880, "rv_ratio_min": 1.50,
        "band_period": 20, "band_sigma": 1.5, "atr_period": 14,
        "stop_atr": 2, "target_atr": 3, "trailing": False,
        "max_hold_minutes": 720, "min_trades_90d": 6,
    },
    "middle_percentile_rv_reversal_timing": {
        "rv_bars": 96, "rv_history_bars": 2880,
        "rv_lower_quantile": .25, "rv_upper_quantile": .75,
        "band_period": 20, "band_sigma": 1.5, "atr_period": 14,
        "stop_atr": 2, "target_atr": 3, "trailing": False,
        "max_hold_minutes": 720, "min_trades_90d": 6,
    },
}
PARAMETERS = PARAMETERS_BY_VARIANT["elevated_relative_vol_chop_reversal"]


def build_signal_variant(df, variant, *, timeframes=None, regime=None, health=None,
                         frequency=None, round_trip_cost=.003):
    if variant not in PARAMETERS_BY_VARIANT:
        raise ValueError(f"Unknown preregistered 26 variant: {variant}")
    labels = shared_regime(df, 15, timeframes, regime)
    bands = bollinger(df.Close, 20, 1.5)
    returns = np.log(df.Close).diff()
    rv24 = returns.pow(2).rolling(96, min_periods=96).sum().pow(.5)
    out = result(df, pd.Series(0, index=df.index), 2, 3)

    if variant == "elevated_relative_vol_chop_reversal":
        rv30 = returns.rolling(2880, min_periods=2880).std(ddof=0)
        ratio = returns.rolling(96, min_periods=96).std(ddof=0) / rv30.where(rv30 > 0)
        vol_condition = ratio > 1.50
        volatility_ready = ratio.notna()
        allowed_regime = "chop_highvol"
    else:
        lower = rv24.shift(1).rolling(2880, min_periods=2880).quantile(.25)
        upper = rv24.shift(1).rolling(2880, min_periods=2880).quantile(.75)
        vol_condition = rv24.ge(lower) & rv24.le(upper)
        volatility_ready = rv24.notna() & lower.notna() & upper.notna()
        allowed_regime = "chop_lowvol"

    ready = (volatility_ready & bands.notna().all(axis=1) & out.atr.notna())
    evidence = evidence_mask(df, health, frequency)
    room = out.target_distance / df.Close > 2 * round_trip_cost
    eligible = (evidence & ready & labels.eq(allowed_regime)).fillna(False)
    long_entry = eligible & vol_condition & room & (df.Close < bands.lower)
    short_entry = eligible & vol_condition & room & (df.Close > bands.upper)
    out.loc[long_entry.fillna(False), "signal"] = 1
    out.loc[short_entry.fillna(False), "signal"] = -1
    return out.assign(
        position_size=size(df), regime=labels,
        eligible_long=eligible, eligible_short=eligible,
        close_long=(df.Close >= bands.middle).fillna(False),
        close_short=(df.Close <= bands.middle).fillna(False),
        max_hold_minutes=720,
    )


def build_signal(df, **kwargs):
    """Default registry entry; variant batches call ``build_signal_variant``."""
    return build_signal_variant(df, "elevated_relative_vol_chop_reversal", **kwargs)
