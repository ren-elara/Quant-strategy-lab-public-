"""BTC long entries on causal seven-day return outperformance versus PAXG.

Frozen rule: research/RESEARCH_LOG.md, Swarm3 27B. Both inputs are real
Binance spot histories synchronized by hourly open label; no imputation.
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
    "relative_return_hours": 168, "zscore_reference_hours": 720,
    "entry_zscore_cross": 1.5, "exit_zscore": 0.0, "ema_exit": 24,
    "atr_period": 14, "stop_atr": 2.0, "target_atr": 4.0,
    "max_hold_minutes": 2880, "min_trades_90d": 6,
}


def build_signal(df, *, timeframes=None, asset_timeframes=None, health=None,
                 frequency=None, round_trip_cost=0.003, **kwargs):
    paired = (asset_timeframes or {}).get("PAXG", {})
    paxg = paired.get("1h")
    paxg_close = (pd.Series(np.nan, index=df.index) if paxg is None
                  else paxg.Close.reindex(df.index))
    divergence = (np.log(df.Close / df.Close.shift(168)) -
                  np.log(paxg_close / paxg_close.shift(168)))
    prior = divergence.shift(1)
    mean = prior.rolling(720, min_periods=720).mean()
    deviation = prior.rolling(720, min_periods=720).std(ddof=0)
    zscore = (divergence - mean) / deviation.where(deviation > 0)
    fast = ema(df.Close, 24)
    out = result(df, pd.Series(0, index=df.index), 2.0, 4.0)
    paired_ready = paxg_close.notna() & df.Close.gt(0) & paxg_close.gt(0)
    ready = paired_ready & zscore.notna() & fast.notna() & out.atr.notna()
    eligible = evidence_mask(df, health, frequency) & ready
    crossing = zscore.shift(1).le(1.5) & zscore.gt(1.5)
    room = out.target_distance / df.Close > 2 * round_trip_cost
    out.loc[eligible & room & crossing & (df.Close > fast), "signal"] = 1
    close_long = (zscore.le(0.0) | (df.Close < fast) | ~paired_ready | zscore.isna())
    return out.assign(position_size=size(df), eligible_long=eligible,
                      eligible_short=False, close_long=close_long.fillna(True),
                      close_short=False, max_hold_minutes=2880,
                      relative_return_168=divergence, relative_zscore=zscore)
