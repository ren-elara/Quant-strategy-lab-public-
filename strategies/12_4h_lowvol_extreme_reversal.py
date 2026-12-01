"""Preregistered 12: 4h extreme reversal with hourly eligibility exits.

Completed 4h Wilder RSI14/ATR14, population zscore20 and SMA20; last available
completed 1h regime must be chop_lowvol. Long RSI <30 and z <-2; short RSI
>70 and z >2. Require both abs(close-SMA20)/close and target/close strictly
>2x scenario round-trip costs. Stop/target 1.5/3 signal-close ATR from actual
fill, no trailing. Long exits at z >=0 or RSI >=50; short at z <=0 or RSI
<=50; time exit after 24 elapsed hours from actual entry.

Clock/freshness resolution: alpha entries and RSI/z exits occur only after
completed 4h closes. execution_eligibility is a required 1m replay overlay:
its open-labelled row t evaluates hourly availability at t+1m, because the
engine reads that row at the next open. A completed hourly regime update
therefore flattens at that same boundary open; missing/NA/hour-old regimes
also flatten. It cannot generate entries or revive a previous 4h impulse.
The 4h diagnostic state expires >=4h after its close via execution_signals;
hourly context expires >=1h. Daily health stays on the separate 1m execution
clock; independent net PF >=1 and >=6 closed OOS shadow trades/90d is required.
Missing prospective health/frequency evidence is off. Synthetic shorts omit
funding/borrow; no live promotion claim.
"""
import pandas as pd

from indicators.causal import rsi, sma, zscore
from .common import result, size
from .multitimeframe import evidence_mask, shared_regime

REQUIRED_TIMEFRAMES = ("4h", "1h", "1m")
DECISION_TIMEFRAME = "4h"
PARAMETERS = {"rsi_period": 14, "zscore_period": 20, "sma_period": 20,
              "atr_period": 14, "oversold": 30, "overbought": 70,
              "z_entry": 2, "stop_atr": 1.5, "target_atr": 3,
              "trailing": False, "max_hold_bars": 6, "min_trades_90d": 6}


def build_signal(df, *, timeframes=None, regime=None, health=None, frequency=None,
                 round_trip_cost=.003):
    strength, z, mean = rsi(df.Close, 14), zscore(df.Close, 20), sma(df.Close, 20)
    labels = shared_regime(df, 240, timeframes, regime)
    out = result(df, pd.Series(0, index=df.index), 1.5, 3)
    ready = strength.notna() & z.notna() & mean.notna() & out.atr.notna()
    eligible = (evidence_mask(df, health, frequency) & ready &
                labels.eq("chop_lowvol")).fillna(False)
    room = ((df.Close - mean).abs() / df.Close > 2 * round_trip_cost) & (
            out.target_distance / df.Close > 2 * round_trip_cost)
    out.loc[eligible & room & (strength < 30) & (z < -2), "signal"] = 1
    out.loc[eligible & room & (strength > 70) & (z > 2), "signal"] = -1
    return out.assign(position_size=size(df), regime=labels,
                      eligible_long=eligible, eligible_short=eligible,
                      close_long=(z >= 0) | (strength >= 50),
                      close_short=(z <= 0) | (strength <= 50), max_hold_minutes=24 * 60)


def execution_eligibility(df, *, timeframes=None, regime=None):
    """Hourly regime guard on prior-minute rows consumed at the next open."""
    labels = shared_regime(df, 1, timeframes, regime)
    eligible = labels.eq("chop_lowvol").fillna(False)
    return pd.DataFrame({"eligible_long": eligible, "eligible_short": eligible}, index=df.index)
