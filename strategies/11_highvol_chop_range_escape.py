"""Preregistered 11: hourly high-vol chop prior-range escape.

Completed 1h close > preceding 20-bar high enters long, close < preceding
20-bar low enters short, only in shared chop_highvol. Channels exclude the
current candle. Wilder ATR14 sets stop 2x and fixed target 4x entry ATR from
actual fill. Tighten long stop to max(old, completed close -2x current ATR),
short to min(old, completed close +2x ATR); never widen. Exit on departure
from chop_highvol or any common ineligibility; no channel or EMA exit.

Clock/freshness resolution: the 12h time exit is elapsed time from actual
entry, not from the signal open. Shared availability expires required 1h
context at age >=1h since close. Entry waits for channel, ATR and regime
readiness. Strict target/close >2x scenario round-trip cost is the common
room filter. Missing prospective health/frequency evidence is off; replay
uses independent daily net PF >=1 and >=6 closed OOS shadow trades/90d.
Synthetic shorts omit funding/borrow; this is a frozen research prototype.
"""
import pandas as pd

from indicators.causal import donchian
from .common import result, size
from .multitimeframe import evidence_mask, shared_regime

REQUIRED_TIMEFRAMES = ("1h", "1m")
DECISION_TIMEFRAME = "1h"
PARAMETERS = {"entry_channel": 20, "atr_period": 14, "stop_atr": 2,
              "target_atr": 4, "trailing": True, "max_hold_bars": 12,
              "min_trades_90d": 6}


def build_signal(df, *, timeframes=None, regime=None, health=None, frequency=None,
                 round_trip_cost=.003):
    channel = donchian(df.High, df.Low, 20)
    labels = shared_regime(df, 60, timeframes, regime)
    out = result(df, pd.Series(0, index=df.index), 2, 4)
    ready = out.atr.notna() & channel.notna().all(axis=1)
    eligible = (evidence_mask(df, health, frequency) & ready &
                labels.eq("chop_highvol")).fillna(False)
    room = out.target_distance / df.Close > 2 * round_trip_cost
    out.loc[eligible & room & (df.Close > channel.upper), "signal"] = 1
    out.loc[eligible & room & (df.Close < channel.lower), "signal"] = -1
    return out.assign(position_size=size(df), regime=labels,
                      eligible_long=eligible, eligible_short=eligible,
                      close_long=False, close_short=False,
                      trail_stop_long=df.Close - 2 * out.atr,
                      trail_stop_short=df.Close + 2 * out.atr,
                      max_hold_minutes=12 * 60)
