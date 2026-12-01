"""Batch 2 preregistered 16: ny open range breakout.

Exact frozen rules/falsifiers: research/hypotheses/batch2.md, variant 16.
Completed 15m bars; next 1m open fills; fail-closed fresh hourly regimes
and externally supplied prospective health/frequency. Signal-close ATR14
stop/target 3/5; no trailing; 6h elapsed hold limit.
Retrospective spot research with synthetic shorts, no funding/borrow claim.
"""
import pandas as pd


from .common import result, size
from .multitimeframe import evidence_mask, shared_regime

REQUIRED_TIMEFRAMES = ('15m', '1h', '1m')
DECISION_TIMEFRAME = '15m'
PARAMETERS = {'atr_period': 14, 'stop_atr': 3, 'target_atr': 5, 'trailing': False, 'max_hold_minutes': 360, 'min_trades_90d': 6, 'range_start_local': '09:30', 'range_end_local': '10:00', 'entry_close_start_local': '10:15', 'entry_close_end_local': '12:00', 'timezone': 'America/New_York'}


def opening_range(df):
    """Prefix-only NY 09:30/09:45 range; never broadcast a future daily max."""
    local = df.index.tz_convert("America/New_York")
    day = local.date
    minute = local.hour * 60 + local.minute
    opening = (minute == 570) | (minute == 585)
    high = df.High.where(opening).groupby(day).cummax().groupby(day).ffill()
    low = df.Low.where(opening).groupby(day).cummin().groupby(day).ffill()
    count = pd.Series(opening.astype(int), index=df.index).groupby(day).cumsum()
    return high, low, count


def session_mask(decisions):
    """Actual availability/open time, NY DST-aware; weekdays 09:30–16:00."""
    local = decisions.tz_convert("America/New_York")
    minute = local.hour * 60 + local.minute
    return (local.day_of_week < 5) & (minute >= 570) & (minute < 960)


def build_signal(df, *, timeframes=None, regime=None, health=None, frequency=None,
                 round_trip_cost=.003):
    labels = shared_regime(df, 15, timeframes, regime)
    high, low, count = opening_range(df)
    local_close = (df.index + pd.Timedelta(minutes=15)).tz_convert("America/New_York")
    minute = local_close.hour * 60 + local_close.minute
    entry_window = (local_close.day_of_week < 5) & (minute >= 615) & (minute <= 720)
    ready = high.notna() & low.notna() & count.eq(2)
    enter_long, enter_short = (df.Close > high) & entry_window, (df.Close < low) & entry_window
    close_long, close_short = df.Close < low, df.Close > high
    out = result(df, pd.Series(0, index=df.index), 3, 5)
    eligible = evidence_mask(df, health, frequency) & ready & out.atr.notna()
    long = eligible & labels.isin(["trend_up", "chop_lowvol", "chop_highvol"])
    short = eligible & labels.isin(["trend_down", "chop_lowvol", "chop_highvol"])
    session = session_mask(df.index + pd.Timedelta(minutes=15))
    long, short = long & session, short & session
    room = out.target_distance / df.Close > 2 * round_trip_cost
    out.loc[long & room & enter_long, "signal"] = 1
    out.loc[short & room & enter_short, "signal"] = -1
    return out.assign(position_size=size(df), regime=labels,
                      eligible_long=long, eligible_short=short,
                      close_long=close_long.fillna(False), close_short=close_short.fillna(False),
                      max_hold_minutes=360)


def execution_eligibility(df, *, timeframes=None, regime=None):
    """Restrict existing alpha at each next open; never revive old entries."""
    labels = shared_regime(df, 1, timeframes, regime)
    long = labels.isin(["trend_up", "chop_lowvol", "chop_highvol"])
    short = labels.isin(["trend_down", "chop_lowvol", "chop_highvol"])
    session = session_mask(df.index + pd.Timedelta(minutes=1))
    long, short = long & session, short & session
    return pd.DataFrame({"eligible_long": long, "eligible_short": short}, index=df.index)
