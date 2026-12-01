"""PAXG-only long continuation at the fixed 13:00 UTC session boundary.

Frozen rule: research/RESEARCH_LOG.md, Swarm3 28A. Signals and fills both use
real Binance PAXG-USDT data; BTC prices are not traded or substituted.
"""
import pandas as pd

from indicators.causal import ema
from .common import result, size
from .multitimeframe import evidence_mask

DATA_ASSET = "PAXG"
REQUIRED_ASSETS = ("PAXG",)
REQUIRED_TIMEFRAMES = ("1h", "1m")
DECISION_TIMEFRAME = "1h"
PARAMETERS = {
    "entry_hour_utc": 12, "session_available_hour_utc": 13,
    "lookback_hours": 24, "ema_filter": 24, "atr_period": 14,
    "stop_atr": 2.0, "target_atr": 3.0,
    "max_hold_minutes": 360, "min_trades_90d": 6,
}


def build_signal(df, *, timeframes=None, health=None, frequency=None,
                 round_trip_cost=0.003, **kwargs):
    fast = ema(df.Close, 24)
    out = result(df, pd.Series(0, index=df.index), 2.0, 3.0)
    ready = df.Close.shift(24).notna() & fast.notna() & out.atr.notna()
    eligible = evidence_mask(df, health, frequency) & ready
    at_session_close = df.index.hour == 12
    enter_long = at_session_close & (df.Close > df.Close.shift(24)) & (df.Close > fast)
    room = out.target_distance / df.Close > 2 * round_trip_cost
    out.loc[eligible & room & enter_long, "signal"] = 1
    return out.assign(position_size=size(df), eligible_long=eligible,
                      eligible_short=False, close_long=(df.Close < fast).fillna(True),
                      close_short=False, max_hold_minutes=360)
