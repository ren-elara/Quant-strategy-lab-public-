"""Batch 2 preregistered 14: hourly broad trend state.

Exact frozen rules/falsifiers: research/hypotheses/batch2.md, variant 14.
Completed 1h bars; next 1m open fills; fail-closed fresh hourly regimes
and externally supplied prospective health/frequency. Signal-close ATR14
stop/target 2.5/4; no trailing; 24h elapsed hold limit.
Retrospective spot research with synthetic shorts, no funding/borrow claim.
"""
import pandas as pd

from indicators.causal import ema
from .common import result, size
from .multitimeframe import evidence_mask, shared_regime

REQUIRED_TIMEFRAMES = ('1h', '1m')
DECISION_TIMEFRAME = '1h'
PARAMETERS = {'atr_period': 14, 'stop_atr': 2.5, 'target_atr': 4, 'trailing': False, 'max_hold_minutes': 1440, 'min_trades_90d': 6, 'fast_ema': 8, 'slow_ema': 24, 'momentum_bars': 3}


def build_signal(df, *, timeframes=None, regime=None, health=None, frequency=None,
                 round_trip_cost=.003):
    labels = shared_regime(df, 60, timeframes, regime)
    fast, slow = ema(df.Close, 8), ema(df.Close, 24)
    momentum = df.Close / df.Close.shift(3) - 1
    ready = fast.notna() & slow.notna() & momentum.notna()
    enter_long = (fast > slow) & (df.Close > fast) & (momentum > 0)
    enter_short = (fast < slow) & (df.Close < fast) & (momentum < 0)
    close_long = (df.Close < slow) | (momentum <= 0)
    close_short = (df.Close > slow) | (momentum >= 0)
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
                      max_hold_minutes=1440)
