"""H35C: finished 4h higher-high/higher-low blocks and immediate 1h retest.

Frozen Slot C/Swarm8 rules: research/hypotheses/swarm8_slotC_registration.md.
No centered pivots, delayed confirmations or synthetic executable shorts.
"""
import pandas as pd

from indicators.causal import atr, ema
from .common import result, size
from .multitimeframe import available, evidence_mask

DATA_ASSET = "BTC"
REQUIRED_TIMEFRAMES = ("1m", "1h", "4h")
DECISION_TIMEFRAME = "1h"
PARAMETERS = {
    "structure_4h_block": 6, "ema_4h": 20, "breakout_1h_bars": 20,
    "retest_tolerance_prior_1h_atr": .5, "ema_1h_exit": 20,
    "atr_period": 14, "stop_4h_atr": 1.5, "target_4h_atr": 3.,
    "trailing": False, "max_hold_minutes": 72 * 60, "min_trades_90d": 6,
}


def regime_context(df, timeframes=None):
    slow = (timeframes or {}).get("4h")
    columns = ["close", "high_new", "high_old", "low_new", "low_old", "ema20", "atr14", "gate"]
    if slow is None or slow.empty:
        return pd.DataFrame(index=df.index, columns=columns, dtype=float)
    values = pd.DataFrame({
        "close": slow.Close, "high_new": slow.High.rolling(6, min_periods=6).max(),
        "high_old": slow.High.shift(6).rolling(6, min_periods=6).max(),
        "low_new": slow.Low.rolling(6, min_periods=6).min(),
        "low_old": slow.Low.shift(6).rolling(6, min_periods=6).min(),
        "ema20": ema(slow.Close, 20), "atr14": atr(slow.High, slow.Low, slow.Close, 14),
    })
    values["gate"] = (values.notna().all(axis=1) & (values.high_new > values.high_old) &
                      (values.low_new > values.low_old) & (values.close > values.ema20))
    joined = available(values, 240, df.index + pd.Timedelta(hours=1))
    joined.index = df.index
    return joined


def build_signal(df, *, timeframes=None, regime=None, health=None, frequency=None,
                 round_trip_cost=.003):
    context = regime_context(df, timeframes)
    upper = df.High.shift(1).rolling(20, min_periods=20).max()
    level = upper.shift(1)
    prior_atr = atr(df.High, df.Low, df.Close, 14).shift(1)
    mean = ema(df.Close, 20)
    out = result(df, pd.Series(0, index=df.index))
    out["stop_distance"] = 1.5 * context.atr14
    out["target_distance"] = 3. * context.atr14
    ready = (context.notna().all(axis=1) & (context.atr14 > 0) & mean.notna() &
             level.notna() & upper.shift(2).notna() & prior_atr.notna() &
             df.Close.shift(1).notna() & df.Close.shift(2).notna())
    eligible = evidence_mask(df, health, frequency) & ready & context.gate.eq(True)
    previous_breakout = ((df.Close.shift(1) > level) &
                         (df.Close.shift(2) <= upper.shift(2)))
    retest = ((df.Low <= level) & (df.Low >= level - .5 * prior_atr) &
              (df.Close > level) & (df.Close > df.Open))
    room = out.target_distance / df.Close > 2 * round_trip_cost
    out.loc[eligible & previous_breakout & retest & room, "signal"] = 1
    out = out.assign(eligible_long=eligible, eligible_short=False,
                     close_long=(df.Close < mean).fillna(False), close_short=False,
                     max_hold_minutes=PARAMETERS["max_hold_minutes"], retest_level=level)
    return out.join(context.add_prefix("h4_")).assign(position_size=size(df))
