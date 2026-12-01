"""Batch 2 preregistered 17: 4h one day momentum.

Exact frozen rules/falsifiers: research/hypotheses/batch2.md, variant 17.
Completed 4h bars; next 1m open fills; fail-closed fresh hourly regimes
and externally supplied prospective health/frequency. Signal-close ATR14
stop/target 2/3; no trailing; 72h elapsed hold limit.
Retrospective spot research with synthetic shorts, no funding/borrow claim.
"""
import pandas as pd

from indicators.causal import sma
from .common import result, size
from .multitimeframe import evidence_mask, shared_regime

REQUIRED_TIMEFRAMES = ('4h', '1h', '1m')
DECISION_TIMEFRAME = '4h'
PARAMETERS = {'atr_period': 14, 'stop_atr': 2, 'target_atr': 3, 'trailing': False, 'max_hold_minutes': 4320, 'min_trades_90d': 6, 'momentum_bars': 6, 'sma_period': 12}


def build_signal(df, *, timeframes=None, regime=None, health=None, frequency=None,
                 round_trip_cost=.003):
    labels = shared_regime(df, 240, timeframes, regime)
    mean = sma(df.Close, 12)
    momentum = df.Close / df.Close.shift(6) - 1
    ready = mean.notna() & momentum.notna()
    enter_long, enter_short = (df.Close > mean) & (momentum > 0), (df.Close < mean) & (momentum < 0)
    close_long, close_short = (momentum <= 0) | (df.Close < mean), (momentum >= 0) | (df.Close > mean)
    out = result(df, pd.Series(0, index=df.index), 2, 3)
    eligible = evidence_mask(df, health, frequency) & ready & out.atr.notna()
    long = eligible & labels.isin(["trend_up", "chop_lowvol", "chop_highvol"])
    short = eligible & labels.isin(["trend_down", "chop_lowvol", "chop_highvol"])
    room = out.target_distance / df.Close > 2 * round_trip_cost
    out.loc[long & room & enter_long, "signal"] = 1
    out.loc[short & room & enter_short, "signal"] = -1
    return out.assign(position_size=size(df), regime=labels,
                      eligible_long=long, eligible_short=short,
                      close_long=close_long.fillna(False), close_short=close_short.fillna(False),
                      max_hold_minutes=4320)


def execution_eligibility(df, *, timeframes=None, regime=None):
    """Restrict existing alpha at each next open; never revive old entries."""
    labels = shared_regime(df, 1, timeframes, regime)
    long = labels.isin(["trend_up", "chop_lowvol", "chop_highvol"])
    short = labels.isin(["trend_down", "chop_lowvol", "chop_highvol"])
    return pd.DataFrame({"eligible_long": long, "eligible_short": short}, index=df.index)
