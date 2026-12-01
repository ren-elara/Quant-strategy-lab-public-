"""Preregistered 10: hourly trend pullback reclaim, fixed research rules.

Use completed 1h Wilder RSI14/ATR14, EMA20 and shared hourly regime, plus
fresh completed 4h close/EMA50. Long: trend_up, 4h close > EMA50, previous
RSI <=40, current RSI >40 and close > EMA20. Short: trend_down, 4h close
< EMA50, previous RSI >=60, current RSI <60 and close < EMA20. Stop/target
are 2/4 signal-close ATR from actual entry; no trailing. Long exits when
close < EMA20 or RSI >=70, short when close > EMA20 or RSI <=30.

Clock/freshness resolution: previous RSI means the immediately preceding
1h candle. Time exit is 48 elapsed hours from actual entry. The shared
availability convention expires 1h/4h context at age >=1h/4h since its
close; all required diagnostics (including previous RSI) must be ready.
Matching regime, fresh context or common evidence loss flattens next open;
the 4h price/EMA comparison is entry-only. Target/close >2x scenario round-
trip cost is the sole common room filter. Health/frequency masks are supplied
prospectively; absent evidence is off. Rolling replay bypasses these masks
only for its independent daily PF >=1, >=6 closed OOS shadow trades/90d
ledger. Synthetic shorts omit funding/borrow; no live promotion claim.
"""
import pandas as pd

from indicators.causal import ema, rsi
from .common import result, size
from .multitimeframe import available, evidence_mask, shared_regime

REQUIRED_TIMEFRAMES = ("1h", "4h", "1m")
DECISION_TIMEFRAME = "1h"
PARAMETERS = {"rsi_period": 14, "ema_period": 20, "atr_period": 14,
              "ema_4h": 50, "long_reclaim": 40, "short_reclaim": 60,
              "long_rsi_exit": 70, "short_rsi_exit": 30,
              "stop_atr": 2, "target_atr": 4, "trailing": False,
              "max_hold_bars": 48, "min_trades_90d": 6}


def build_signal(df, *, timeframes=None, regime=None, health=None, frequency=None,
                 round_trip_cost=.003):
    strength, mean = rsi(df.Close, 14), ema(df.Close, 20)
    prior = strength.shift(1)
    labels = shared_regime(df, 60, timeframes, regime)
    slow = (timeframes or {}).get("4h")
    confirmation = pd.DataFrame(index=df.index, columns=["close", "ema"], dtype=float)
    if slow is not None:
        values = pd.DataFrame({"close": slow.Close, "ema": ema(slow.Close, 50)})
        confirmation = available(values, 240, df.index + pd.Timedelta(hours=1))
        confirmation.index = df.index
    out = result(df, pd.Series(0, index=df.index), 2, 4)
    ready = (strength.notna() & prior.notna() & mean.notna() & out.atr.notna() &
             confirmation.notna().all(axis=1))
    eligible = evidence_mask(df, health, frequency) & ready
    long = (eligible & labels.eq("trend_up")).fillna(False)
    short = (eligible & labels.eq("trend_down")).fillna(False)
    room = out.target_distance / df.Close > 2 * round_trip_cost
    out.loc[long & room & (confirmation.close > confirmation.ema) &
            (prior <= 40) & (strength > 40) & (df.Close > mean), "signal"] = 1
    out.loc[short & room & (confirmation.close < confirmation.ema) &
            (prior >= 60) & (strength < 60) & (df.Close < mean), "signal"] = -1
    return out.assign(position_size=size(df), regime=labels,
                      eligible_long=long, eligible_short=short,
                      close_long=(df.Close < mean) | (strength >= 70),
                      close_short=(df.Close > mean) | (strength <= 30),
                      max_hold_minutes=48 * 60)
