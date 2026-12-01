"""Preregistered BTC-USDT volatility term-structure breakout hypotheses.

Both variants use completed 15m bars and causal, prior-only volatility
thresholds. Exact thresholds and falsifiers were preregistered in
research/RESEARCH_LOG.md. Evaluation uses the existing 1m fill replay; the
small-account spot model rejects shorts and infeasible orders.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from indicators.causal import donchian
from .common import result, size
from .multitimeframe import evidence_mask, shared_regime

REQUIRED_TIMEFRAMES = ("15m", "1m")
DECISION_TIMEFRAME = "15m"
PARAMETERS_BY_VARIANT = {
    "compressed_term_structure": {
        "rv_fast_bars": 96, "rv_slow_bars": 2880, "rv_ratio_max": .80,
        "channel_bars": 20, "atr_period": 14, "stop_atr": 2,
        "target_atr": 4, "trailing": False, "max_hold_minutes": 720,
        "min_trades_90d": 6,
    },
    "vol_of_vol_expansion": {
        "rv_bars": 96, "vov_bars": 2880, "vov_prior_percentile": .90,
        "channel_bars": 20, "atr_period": 14, "stop_atr": 2,
        "target_atr": 4, "trailing": False, "max_hold_minutes": 720,
        "min_trades_90d": 6,
    },
}
# The default keeps this file directly loadable by the repository's plugin
# registry. The research driver evaluates both frozen variants explicitly.
PARAMETERS = PARAMETERS_BY_VARIANT["compressed_term_structure"]


def build_signal_variant(df, variant, *, timeframes=None, regime=None, health=None,
                         frequency=None, round_trip_cost=.003):
    if variant not in PARAMETERS_BY_VARIANT:
        raise ValueError(f"Unknown preregistered 25 variant: {variant}")
    channel = donchian(df.High, df.Low, 20)
    labels = shared_regime(df, 15, timeframes, regime)
    returns = np.log(df.Close).diff()
    out = result(df, pd.Series(0, index=df.index), 2, 4)

    if variant == "compressed_term_structure":
        fast = returns.rolling(96, min_periods=96).std(ddof=0)
        slow = returns.rolling(2880, min_periods=2880).std(ddof=0)
        ratio = fast / slow.where(slow > 0)
        volatility_ready = ratio.notna()
        entry_filter = ratio < .80
    else:
        rv24 = returns.pow(2).rolling(96, min_periods=96).sum().pow(.5)
        log_rv_change = np.log(rv24.where(rv24 > 0)).diff()
        vov = log_rv_change.rolling(2880, min_periods=2880).std(ddof=0)
        prior_threshold = vov.shift(1).rolling(2880, min_periods=2880).quantile(.90)
        volatility_ready = vov.notna() & prior_threshold.notna()
        entry_filter = vov > prior_threshold

    ready = (volatility_ready & channel.notna().all(axis=1) & out.atr.notna())
    evidence = evidence_mask(df, health, frequency)
    room = out.target_distance / df.Close > 2 * round_trip_cost
    long_eligible = (evidence & ready & labels.eq("trend_up")).fillna(False)
    short_eligible = (evidence & ready & labels.eq("trend_down")).fillna(False)
    long_entry = long_eligible & entry_filter & room & (df.Close > channel.upper)
    short_entry = short_eligible & entry_filter & room & (df.Close < channel.lower)
    out.loc[long_entry.fillna(False), "signal"] = 1
    out.loc[short_entry.fillna(False), "signal"] = -1
    return out.assign(
        position_size=size(df), regime=labels,
        eligible_long=long_eligible, eligible_short=short_eligible,
        close_long=False, close_short=False, max_hold_minutes=720,
    )


def build_signal(df, **kwargs):
    """Default registry entry; variant batches call ``build_signal_variant``."""
    return build_signal_variant(df, "compressed_term_structure", **kwargs)
