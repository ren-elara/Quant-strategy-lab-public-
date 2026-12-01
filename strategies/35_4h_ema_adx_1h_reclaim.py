"""H35A: completed 4h EMA/ADX alignment and a completed 1h reclaim.

Frozen Slot C/Swarm8 rules: research/hypotheses/swarm8_slotC_registration.md.
Long-only spot research; external health/frequency evidence is fail-closed.
"""
import pandas as pd

from indicators.causal import adx, atr, ema
from .common import result, size
from .multitimeframe import available, evidence_mask

DATA_ASSET = "BTC"
REQUIRED_TIMEFRAMES = ("1m", "1h", "4h")
DECISION_TIMEFRAME = "1h"
PARAMETERS = {
    "ema_4h_fast": 20, "ema_4h_slow": 50, "ema_4h_slope_bars": 3,
    "adx_period": 14, "adx_min": 20, "ema_1h_fast": 8, "ema_1h_slow": 20,
    "atr_period": 14, "stop_4h_atr": 1.5, "target_4h_atr": 3.,
    "trailing": False, "max_hold_minutes": 48 * 60, "min_trades_90d": 6,
}


def regime_context(df, timeframes=None):
    """Return only fresh 4h values known at each hourly decision close."""
    slow = (timeframes or {}).get("4h")
    columns = ["close", "ema20", "ema50", "ema20_prior3", "adx14", "atr14", "gate"]
    if slow is None or slow.empty:
        return pd.DataFrame(index=df.index, columns=columns, dtype=float)
    fast, mean = ema(slow.Close, 20), ema(slow.Close, 50)
    values = pd.DataFrame({
        "close": slow.Close, "ema20": fast, "ema50": mean,
        "ema20_prior3": fast.shift(3), "adx14": adx(slow.High, slow.Low, slow.Close, 14),
        "atr14": atr(slow.High, slow.Low, slow.Close, 14),
    })
    values["gate"] = (values.notna().all(axis=1) & (values.close > values.ema20) &
                      (values.ema20 > values.ema50) &
                      (values.ema20 > values.ema20_prior3) & (values.adx14 >= 20))
    joined = available(values, 240, df.index + pd.Timedelta(hours=1))
    joined.index = df.index
    return joined


def build_signal(df, *, timeframes=None, regime=None, health=None, frequency=None,
                 round_trip_cost=.003):
    context = regime_context(df, timeframes)
    mean, fast = ema(df.Close, 20), ema(df.Close, 8)
    out = result(df, pd.Series(0, index=df.index))
    out["stop_distance"] = 1.5 * context.atr14
    out["target_distance"] = 3. * context.atr14
    ready = (context.notna().all(axis=1) & (context.atr14 > 0) & mean.notna() &
             mean.shift(1).notna() & fast.notna() & df.Low.shift(1).notna() &
             df.Close.shift(1).notna() & df.High.shift(1).notna())
    eligible = evidence_mask(df, health, frequency) & ready & context.gate.eq(True)
    reclaim = ((df.Low.shift(1) <= mean.shift(1)) & (df.Close.shift(1) <= mean.shift(1)) &
               (df.Close > mean) & (df.Close > df.High.shift(1)) & (fast > mean))
    room = out.target_distance / df.Close > 2 * round_trip_cost
    out.loc[eligible & reclaim & room, "signal"] = 1
    out = out.assign(eligible_long=eligible, eligible_short=False,
                     close_long=(df.Close < mean).fillna(False), close_short=False,
                     max_hold_minutes=PARAMETERS["max_hold_minutes"])
    return out.join(context.add_prefix("h4_")).assign(position_size=size(df))
