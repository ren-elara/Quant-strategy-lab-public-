"""Batch 2 preregistered 19: hourly shallow rsi pullback.

Exact frozen rules/falsifiers: research/hypotheses/batch2.md, variant 19.
Completed 1h bars; next 1m open fills; fail-closed fresh hourly regimes
and externally supplied prospective health/frequency. Signal-close ATR14
stop/target 2.5/4; no trailing; 24h elapsed hold limit.
Retrospective spot research with synthetic shorts, no funding/borrow claim.
"""
import pandas as pd

from indicators.causal import ema, rsi
from .common import result, size
from .multitimeframe import evidence_mask, shared_regime

REQUIRED_TIMEFRAMES = ('1h', '1m')
DECISION_TIMEFRAME = '1h'
PARAMETERS = {'atr_period': 14, 'stop_atr': 2.5, 'target_atr': 4, 'trailing': False, 'max_hold_minutes': 1440, 'min_trades_90d': 6, 'ema_period': 48, 'rsi_period': 14, 'long_rsi_entry': 45, 'short_rsi_entry': 55, 'long_rsi_exit': 55, 'short_rsi_exit': 45}


def build_signal(df, *, timeframes=None, regime=None, health=None, frequency=None,
                 round_trip_cost=.003):
    labels = shared_regime(df, 60, timeframes, regime)
    mean, strength = ema(df.Close, 48), rsi(df.Close, 14)
    ready = mean.notna() & strength.notna()
    enter_long, enter_short = (df.Close > mean) & (strength < 45), (df.Close < mean) & (strength > 55)
    close_long, close_short = (strength >= 55) | (df.Close < mean), (strength <= 45) | (df.Close > mean)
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
