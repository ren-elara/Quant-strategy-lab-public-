"""Batch 2 preregistered 20: hourly range expansion momentum.

Exact frozen rules/falsifiers: research/hypotheses/batch2.md, variant 20.
Completed 1h bars; next 1m open fills; fail-closed fresh hourly regimes
and externally supplied prospective health/frequency. Signal-close ATR14
stop/target 2.5/4; no trailing; 8h elapsed hold limit.
Retrospective spot research with synthetic shorts, no funding/borrow claim.
"""
import pandas as pd

from indicators.causal import true_range
from .common import result, size
from .multitimeframe import evidence_mask, shared_regime

REQUIRED_TIMEFRAMES = ('1h', '1m')
DECISION_TIMEFRAME = '1h'
PARAMETERS = {'atr_period': 14, 'stop_atr': 2.5, 'target_atr': 4, 'trailing': False, 'max_hold_minutes': 480, 'min_trades_90d': 6, 'range_median_bars': 12}


def build_signal(df, *, timeframes=None, regime=None, health=None, frequency=None,
                 round_trip_cost=.003):
    labels = shared_regime(df, 60, timeframes, regime)
    tr = true_range(df.High, df.Low, df.Close)
    reference = tr.shift(1).rolling(12, min_periods=12).median()
    previous = df.Close.shift(1)
    ready = reference.notna() & previous.notna()
    enter_long, enter_short = (tr > reference) & (df.Close > previous), (tr > reference) & (df.Close < previous)
    close_long, close_short = df.Close < previous, df.Close > previous
    out = result(df, pd.Series(0, index=df.index), 2.5, 4)
    eligible = evidence_mask(df, health, frequency) & ready & out.atr.notna()
    long = eligible & labels.isin(["trend_up", "chop_lowvol", "chop_highvol"])
    short = eligible & labels.isin(["trend_down", "chop_lowvol", "chop_highvol"])
    room = out.target_distance / df.Close > 2 * round_trip_cost
    out.loc[long & room & enter_long, "signal"] = 1
    out.loc[short & room & enter_short, "signal"] = -1
    return out.assign(position_size=size(df), regime=labels,
                      eligible_long=long, eligible_short=short,
                      close_long=close_long.fillna(False), close_short=close_short.fillna(False),
                      max_hold_minutes=480)
