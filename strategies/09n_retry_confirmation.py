"""CLASS09-N(retry): causal multi-close opening-range confirmation family.

This is a distinct follow-up to the earlier Class 09 ORB study.  Each signal is
formed only from completed 15-minute candles and executes at the next minute
open through the shared causal runner.  The range is a prefix-only UTC session
range; confirmation requires consecutive completed closes beyond that fixed
range boundary.  Short trades are synthetic directional spot observations.
"""
from numbers import Integral
import numpy as np
import pandas as pd
from .common import result, size
from .multitimeframe import evidence_mask, shared_regime

REQUIRED_TIMEFRAMES = ("15m", "1h", "1m")
DECISION_TIMEFRAME = "15m"
_COMMON = {"atr_period": 14, "stop_atr": 2., "target_atr": 4.,
           "trailing": False, "min_trades_90d": 6}
PARAMETERS_BY_VARIANT = {
    "09N1": {**_COMMON, "session_start_minute": 0, "session_minutes": 1440,
             "opening_minutes": 60, "extension_atr": 0., "entry_window_minutes": 360,
             "max_hold_minutes": 720, "confirmation_bars": 2,
             "body_fraction": 0., "atr_expansion_multiple": 1., "atr_reference_bars": 96},
    "09N2": {**_COMMON, "session_start_minute": 0, "session_minutes": 1440,
             "opening_minutes": 60, "extension_atr": 0., "entry_window_minutes": 360,
             "max_hold_minutes": 720, "confirmation_bars": 3,
             "body_fraction": 0., "atr_expansion_multiple": 1., "atr_reference_bars": 96},
    "09N3": {**_COMMON, "session_start_minute": 480, "session_minutes": 480,
             "opening_minutes": 15, "extension_atr": .25, "entry_window_minutes": 240,
             "max_hold_minutes": 240, "confirmation_bars": 2,
             "body_fraction": .50, "atr_expansion_multiple": 1.10,
             "atr_reference_bars": 96},
}
SENSITIVITY = {
    "09N1": {
        "opening_minutes": (15,30,60,90,120),
        "extension_atr": (0.,.10,.25,.50,.75),
        "entry_window_minutes": (60,120,240,360,480),
        "stop_atr": (1.,1.5,2.,2.5,3.),
        "target_atr": (2.,3.,4.,5.,6.),
        "max_hold_minutes": (120,240,360,480,720),
    },
    "09N2": {
        "opening_minutes": (15,30,60,90,120),
        "extension_atr": (0.,.10,.25,.50,.75),
        "entry_window_minutes": (60,120,240,360,480),
        "stop_atr": (1.,1.5,2.,2.5,3.),
        "target_atr": (2.,3.,4.,5.,6.),
        "max_hold_minutes": (120,240,360,480,720),
    },
    "09N3": {
        "opening_minutes": (15,30,45,60,90),
        "extension_atr": (0.,.10,.25,.50,.75),
        "entry_window_minutes": (60,120,240,360,480),
        "stop_atr": (1.,1.5,2.,2.5,3.),
        "target_atr": (2.,3.,4.,5.,6.),
        "max_hold_minutes": (120,240,360,480,720),
        "atr_expansion_multiple": (.90,1.,1.10,1.20,1.30),
        "atr_reference_bars": (24,48,96,192,384),
    },
}

def parameters_for(variant, overrides=None):
    if variant not in PARAMETERS_BY_VARIANT:
        raise ValueError(f"Unknown CLASS09-N variant: {variant}")
    p = dict(PARAMETERS_BY_VARIANT[variant]); overrides = {} if overrides is None else dict(overrides)
    unknown = overrides.keys() - SENSITIVITY[variant].keys()
    if unknown: raise ValueError(f"Unsupported diagnostic parameters: {sorted(unknown)}")
    p.update(overrides)
    for name in ("opening_minutes", "entry_window_minutes", "max_hold_minutes"):
        v = p[name]
        if isinstance(v, bool) or not isinstance(v, Integral) or v <= 0 or v % 15:
            raise ValueError(f"{name} must be a positive multiple of 15 minutes")
    if p["opening_minutes"] >= p["session_minutes"]: raise ValueError("opening range must end before session")
    for name in ("stop_atr", "target_atr", "extension_atr"):
        v = p[name]
        if not np.isfinite(v) or v < 0 or (name != "extension_atr" and v == 0): raise ValueError(f"invalid {name}")
    if variant == "09N3":
        if p["atr_reference_bars"] < 1 or not isinstance(p["atr_reference_bars"], Integral): raise ValueError("invalid atr_reference_bars")
        if not np.isfinite(p["atr_expansion_multiple"]) or p["atr_expansion_multiple"] <= 0: raise ValueError("invalid atr multiple")
    return p

def _clock(index, start_minute):
    if not isinstance(index, pd.DatetimeIndex) or index.tz is None or not index.is_unique or not index.is_monotonic_increasing:
        raise ValueError("Candles require unique ordered timezone-aware timestamps")
    utc = index.tz_convert("UTC"); offset = pd.Timedelta(minutes=start_minute)
    anchors = (utc - offset).normalize() + offset
    elapsed = (utc - anchors).total_seconds() / 60
    return anchors, elapsed

def opening_range(df, opening_minutes, session_start_minute=0):
    anchors, elapsed = _clock(df.index, session_start_minute)
    if isinstance(opening_minutes, bool) or not isinstance(opening_minutes, Integral) or opening_minutes <= 0 or opening_minutes % 15:
        raise ValueError("opening_minutes must be a positive multiple of 15")
    on_grid = df.index == df.index.floor("15min")
    opening = (elapsed < opening_minutes) & on_grid
    malformed = pd.Series((~on_grid & (elapsed < opening_minutes)).astype(int), index=df.index).groupby(anchors).cumsum()
    count = pd.Series(opening.astype(int), index=df.index).groupby(anchors).cumsum()
    high = df.High.where(opening).groupby(anchors).cummax().groupby(anchors).ffill()
    low = df.Low.where(opening).groupby(anchors).cummin().groupby(anchors).ffill()
    ready = (count.eq(opening_minutes // 15) & (elapsed >= opening_minutes) & malformed.eq(0) & on_grid)
    return pd.DataFrame({"range_high": high.where(ready), "range_low": low.where(ready), "range_ready": ready,
                         "elapsed_minutes": elapsed}, index=df.index)

def build_signal_variant(df, variant, *, timeframes=None, regime=None, health=None, frequency=None,
                         round_trip_cost=.003, parameter_overrides=None, entry_ablation=False,
                         exit_ablation=False, atr_filter_ablation=False):
    p = parameters_for(variant, parameter_overrides)
    labels = shared_regime(df, 15, timeframes, regime)
    ranges = opening_range(df, p["opening_minutes"], p["session_start_minute"])
    out = result(df, pd.Series(0, index=df.index), p["stop_atr"], p["target_atr"])
    close_elapsed = ranges.elapsed_minutes + 15
    in_session = close_elapsed < p["session_minutes"]
    ready = ranges.range_ready & out.atr.notna()
    eligible = evidence_mask(df, health, frequency) & ready & in_session
    eligible_long = eligible & labels.isin(["trend_up", "chop_lowvol", "chop_highvol"])
    eligible_short = eligible & labels.isin(["trend_down", "chop_lowvol", "chop_highvol"])
    entry_window = (close_elapsed > p["opening_minutes"]) & (close_elapsed <= p["opening_minutes"] + p["entry_window_minutes"])
    if entry_ablation:
        midpoint = (ranges.range_high + ranges.range_low) / 2
        long_single, short_single = df.Close > midpoint, df.Close < midpoint
    else:
        extension = p["extension_atr"] * out.atr
        long_single = df.Close > ranges.range_high + extension
        short_single = df.Close < ranges.range_low - extension
    n = int(p["confirmation_bars"])
    long_confirm = long_single.copy(); short_confirm = short_single.copy()
    for lag in range(1, n):
        long_confirm &= long_single.shift(lag, fill_value=False)
        short_confirm &= short_single.shift(lag, fill_value=False)
    if p["body_fraction"] > 0:
        body = (df.Close - df.Open) / out.atr.replace(0, np.nan)
        long_confirm &= body >= p["body_fraction"]
        short_confirm &= body <= -p["body_fraction"]
    atr_reference = pd.Series(float("nan"), index=df.index); expansion = pd.Series(True, index=df.index)
    if variant == "09N3":
        atr_reference = out.atr.shift(1).rolling(int(p["atr_reference_bars"]), min_periods=int(p["atr_reference_bars"])).median()
        if not atr_filter_ablation: expansion = out.atr >= p["atr_expansion_multiple"] * atr_reference
    room = out.target_distance / df.Close > 2 * round_trip_cost
    out.loc[eligible_long & entry_window & expansion & long_confirm, "signal"] = 1
    out.loc[eligible_short & entry_window & expansion & short_confirm, "signal"] = -1
    close_long, close_short = df.Close < ranges.range_low, df.Close > ranges.range_high
    if exit_ablation: close_long = close_short = pd.Series(False, index=df.index)
    return out.assign(position_size=size(df), regime=labels,
        eligible_long=eligible_long.fillna(False), eligible_short=eligible_short.fillna(False),
        close_long=close_long.fillna(False), close_short=close_short.fillna(False),
        max_hold_minutes=p["max_hold_minutes"], range_high=ranges.range_high, range_low=ranges.range_low,
        range_ready=ranges.range_ready, atr_reference=atr_reference)

def execution_eligibility_variant(df, variant, *, timeframes=None, regime=None, parameter_overrides=None):
    p = parameters_for(variant, parameter_overrides); labels = shared_regime(df, 1, timeframes, regime)
    _, elapsed = _clock(df.index + pd.Timedelta(minutes=1), p["session_start_minute"])
    session = (elapsed >= p["opening_minutes"]) & (elapsed < p["session_minutes"])
    return pd.DataFrame({"eligible_long": labels.isin(["trend_up","chop_lowvol","chop_highvol"]) & session,
                         "eligible_short": labels.isin(["trend_down","chop_lowvol","chop_highvol"]) & session}, index=df.index)

def build_signal(df, *, timeframes=None, regime=None, health=None, frequency=None, round_trip_cost=.003):
    return build_signal_variant(df, "09N1", timeframes=timeframes, regime=regime, health=health, frequency=frequency, round_trip_cost=round_trip_cost)

def execution_eligibility(df, *, timeframes=None, regime=None):
    return execution_eligibility_variant(df, "09N1", timeframes=timeframes, regime=regime)
