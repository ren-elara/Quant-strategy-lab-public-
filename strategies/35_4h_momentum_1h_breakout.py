"""H35B: prior-only 4h momentum percentile gate and fresh hourly breakout.

Frozen Slot C/Swarm8 rules: research/hypotheses/swarm8_slotC_registration.md.
Long-only spot research; external health/frequency evidence is fail-closed.
"""
import pandas as pd

from indicators.causal import atr, ema
from .common import result, size
from .multitimeframe import available, evidence_mask

DATA_ASSET = "BTC"
REQUIRED_TIMEFRAMES = ("1m", "1h", "4h")
DECISION_TIMEFRAME = "1h"
PARAMETERS = {
    "momentum_4h_bars": 6, "percentile_history": 180, "quantile": .75,
    "ema_4h": 50, "breakout_1h_bars": 24, "ema_1h_exit": 20,
    "atr_period": 14, "stop_4h_atr": 1.5, "target_4h_atr": 3.,
    "trailing": False, "max_hold_minutes": 48 * 60, "min_trades_90d": 6,
}


def regime_context(df, timeframes=None):
    slow = (timeframes or {}).get("4h")
    columns = ["close", "momentum", "q75", "ema50", "atr14", "gate"]
    if slow is None or slow.empty:
        return pd.DataFrame(index=df.index, columns=columns, dtype=float)
    momentum = slow.Close / slow.Close.shift(6) - 1
    values = pd.DataFrame({
        "close": slow.Close, "momentum": momentum,
        "q75": momentum.shift(1).rolling(180, min_periods=180).quantile(.75),
        "ema50": ema(slow.Close, 50), "atr14": atr(slow.High, slow.Low, slow.Close, 14),
    })
    values["gate"] = (values.notna().all(axis=1) & (values.momentum > 0) &
                      (values.momentum > values.q75) & (values.close > values.ema50))
    joined = available(values, 240, df.index + pd.Timedelta(hours=1))
    joined.index = df.index
    return joined


def build_signal(df, *, timeframes=None, regime=None, health=None, frequency=None,
                 round_trip_cost=.003):
    context = regime_context(df, timeframes)
    upper = df.High.shift(1).rolling(24, min_periods=24).max()
    mean = ema(df.Close, 20)
    out = result(df, pd.Series(0, index=df.index))
    out["stop_distance"] = 1.5 * context.atr14
    out["target_distance"] = 3. * context.atr14
    ready = (context.notna().all(axis=1) & (context.atr14 > 0) & mean.notna() &
             upper.notna() & upper.shift(1).notna() & df.Close.shift(1).notna())
    eligible = evidence_mask(df, health, frequency) & ready & context.gate.eq(True)
    breakout = (df.Close > upper) & (df.Close.shift(1) <= upper.shift(1))
    room = out.target_distance / df.Close > 2 * round_trip_cost
    out.loc[eligible & breakout & room, "signal"] = 1
    out = out.assign(eligible_long=eligible, eligible_short=False,
                     close_long=(df.Close < mean).fillna(False), close_short=False,
                     max_hold_minutes=PARAMETERS["max_hold_minutes"], channel_upper=upper)
    return out.join(context.add_prefix("h4_")).assign(position_size=size(df))
