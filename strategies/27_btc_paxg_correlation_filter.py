"""BTC trend entries gated by a causal BTC/PAXG correlation regime.

Frozen rule: research/RESEARCH_LOG.md, Swarm3 27A. Both assets are Binance
spot; PAXG features are synchronized by hourly open label and are available
only when that hour closes. Long-only spot research, no physical-gold claim.
"""
import numpy as np
import pandas as pd

from indicators.causal import ema
from .common import result, size
from .multitimeframe import evidence_mask

DATA_ASSET = "BTC"
REQUIRED_ASSETS = ("BTC", "PAXG")
REQUIRED_TIMEFRAMES = ("1h", "1m")
DECISION_TIMEFRAME = "1h"
PARAMETERS = {
    "correlation_hours": 168, "risk_on_correlation_lt": 0.0,
    "breakout_hours": 24, "ema_fast": 24, "ema_slow": 72,
    "atr_period": 14, "stop_atr": 2.0, "target_atr": 4.0,
    "max_hold_minutes": 2880, "min_trades_90d": 6,
}


def build_signal(df, *, timeframes=None, asset_timeframes=None, health=None,
                 frequency=None, round_trip_cost=0.003, **kwargs):
    paired = (asset_timeframes or {}).get("PAXG", {})
    paxg = paired.get("1h")
    if paxg is None:
        paxg_close = pd.Series(np.nan, index=df.index)
    else:
        paxg_close = paxg.Close.reindex(df.index)
    btc_return = np.log(df.Close / df.Close.shift(1))
    paxg_return = np.log(paxg_close / paxg_close.shift(1))
    correlation = btc_return.rolling(168, min_periods=168).corr(paxg_return)

    fast = ema(df.Close, 24)
    slow = ema(df.Close, 72)
    prior_high = df.High.shift(1).rolling(24, min_periods=24).max()
    out = result(df, pd.Series(0, index=df.index), 2.0, 4.0)
    paired_ready = paxg_close.notna() & btc_return.notna() & paxg_return.notna()
    ready = paired_ready & correlation.notna() & prior_high.notna() & fast.notna() & slow.notna() & out.atr.notna()
    eligible = evidence_mask(df, health, frequency) & ready
    risk_on = correlation.lt(0.0)
    room = out.target_distance / df.Close > 2 * round_trip_cost
    enter_long = risk_on & (df.Close > prior_high) & (fast > slow)
    close_long = (correlation.ge(0.0) | (df.Close < fast) | ~paired_ready | correlation.isna())
    out.loc[eligible & room & enter_long, "signal"] = 1
    return out.assign(position_size=size(df), eligible_long=eligible,
                      eligible_short=False, close_long=close_long.fillna(True),
                      close_short=False, max_hold_minutes=2880,
                      correlation_168=correlation, risk_on=risk_on.fillna(False))
