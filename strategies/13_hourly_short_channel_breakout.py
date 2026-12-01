"""Batch 2 preregistered 13: hourly short channel breakout.

Exact frozen rules/falsifiers: research/hypotheses/batch2.md, variant 13.
Completed 1h bars; next 1m open fills; fail-closed fresh hourly regimes
and externally supplied prospective health/frequency. Signal-close ATR14
stop/target 1.5/2; no trailing; 12h elapsed hold limit.
Retrospective spot research with synthetic shorts, no funding/borrow claim.
"""
import pandas as pd

from indicators.causal import donchian
from .common import result, size
from .multitimeframe import evidence_mask, shared_regime

REQUIRED_TIMEFRAMES = ('1h', '1m')
DECISION_TIMEFRAME = '1h'
PARAMETERS = {'atr_period': 14, 'stop_atr': 1.5, 'target_atr': 2, 'trailing': False, 'max_hold_minutes': 720, 'min_trades_90d': 6, 'entry_channel': 6, 'exit_channel': 3}


def build_signal(df, *, timeframes=None, regime=None, health=None, frequency=None,
                 round_trip_cost=.003):
    labels = shared_regime(df, 60, timeframes, regime)
    channel = donchian(df.High, df.Low, 6)
    exits = donchian(df.High, df.Low, 3)
    ready = channel.notna().all(axis=1) & exits.notna().all(axis=1)
    enter_long, enter_short = df.Close > channel.upper, df.Close < channel.lower
    close_long, close_short = df.Close < exits.lower, df.Close > exits.upper
    out = result(df, pd.Series(0, index=df.index), 1.5, 2)
    eligible = evidence_mask(df, health, frequency) & ready & out.atr.notna()
    long = eligible & labels.isin(["trend_up", "chop_lowvol", "chop_highvol"])
    short = eligible & labels.isin(["trend_down", "chop_lowvol", "chop_highvol"])
    room = out.target_distance / df.Close > 2 * round_trip_cost
    out.loc[long & room & enter_long, "signal"] = 1
    out.loc[short & room & enter_short, "signal"] = -1
    return out.assign(position_size=size(df), regime=labels,
                      eligible_long=long, eligible_short=short,
                      close_long=close_long.fillna(False), close_short=close_short.fillna(False),
                      max_hold_minutes=720)
