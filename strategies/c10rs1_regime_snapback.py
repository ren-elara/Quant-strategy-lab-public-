"""C10-RS1 frozen hourly long-only mean reversion on Binance BTC-USDT spot.

Scientific authority: research/runs/c10rs1_regime_snapback_*/preregistration.md.
This module reads no files. Masks are prospective; None never enables trading.
"""
from __future__ import annotations

from numbers import Integral, Real
import numpy as np
import pandas as pd

from indicators.causal import atr, rsi
from .multitimeframe import evidence_mask, shared_regime

REQUIRED_TIMEFRAMES = ("1h", "1m")
DECISION_TIMEFRAME = "1h"
DATA_ASSET = "BTC"
REGIMES = ("trend_up", "trend_down", "chop_lowvol", "chop_highvol")
ARMS = {"A_lowvol": ("chop_lowvol",),
        "B_chop": ("chop_lowvol", "chop_highvol"), "C_all": REGIMES}
PARAMETERS = dict(rsi_period=2, rsi_threshold=10, mean_hours=24, atr_period=14,
                  stop_atr=1.5, target_atr=3., hold_hours=12, min_trades_90d=6,
                  trailing=False)
ABLATIONS = ("no_snapback", "no_mean_exit", "no_mean_room")


def configuration(overrides=None):
    overrides = overrides or {}
    if set(overrides) - set(PARAMETERS):
        raise ValueError("Unknown C10-RS1 parameter")
    p = {**PARAMETERS, **overrides}
    for name in ("rsi_period", "mean_hours", "atr_period", "hold_hours", "min_trades_90d"):
        if isinstance(p[name], bool) or not isinstance(p[name], Integral) or p[name] < 1:
            raise ValueError(f"{name} must be a positive integer")
    if p["rsi_period"] != 2 or p["atr_period"] != 14 or p["trailing"] is not False:
        raise ValueError("Indicator conventions and non-trailing stops are frozen")
    for name in ("rsi_threshold", "stop_atr", "target_atr"):
        if (isinstance(p[name], bool) or not isinstance(p[name], Real)
                or not np.isfinite(p[name]) or p[name] <= 0):
            raise ValueError(f"Invalid {name}")
    if p["rsi_threshold"] >= 70:
        raise ValueError("Entry threshold must be below the fixed RSI exit")
    return p


def validate_hourly(df):
    if not isinstance(df.index, pd.DatetimeIndex) or df.index.tz is None:
        raise ValueError("Timezone-aware hourly candle opens required")
    if not df.index.is_unique or not df.index.is_monotonic_increasing:
        raise ValueError("Unique ordered candles required")
    if not df.index.equals(df.index.floor("h")):
        raise ValueError("Hourly alignment required")
    if len(df) > 1 and not df.index.to_series().diff().iloc[1:].eq(pd.Timedelta(hours=1)).all():
        raise ValueError("Missing hourly candles; no bridging gaps")
    values = df[["Open", "High", "Low", "Close", "Volume"]].to_numpy(dtype=float)
    if (not np.isfinite(values).all() or (values[:, :4] <= 0).any()
            or (values[:, 4] < 0).any()
            or (df.High < df[["Open", "Close"]].max(axis=1)).any()
            or (df.Low > df[["Open", "Close"]].min(axis=1)).any()):
        raise ValueError("Invalid OHLCV")


def build_signal(df, *, timeframes=None, regime=None, health=None, frequency=None,
                 round_trip_cost=.003, arm="A_lowvol", overrides=None, ablation=None):
    validate_hourly(df)
    if arm not in ARMS or ablation not in (None, *ABLATIONS):
        raise ValueError("Unknown registered arm or ablation")
    if (isinstance(round_trip_cost, bool) or not np.isfinite(round_trip_cost)
            or round_trip_cost < 0):
        raise ValueError("Finite nonnegative round-trip cost required")
    p = configuration(overrides)
    strength = rsi(df.Close, p["rsi_period"])
    scale = atr(df.High, df.Low, df.Close, p["atr_period"])
    mean = df.Close.shift(1).rolling(p["mean_hours"], min_periods=p["mean_hours"]).mean()
    labels = shared_regime(df, 60, timeframes, regime)
    ready = (strength.notna() & strength.shift(1).notna() & mean.notna()
             & scale.notna() & (scale > 0) & labels.isin(REGIMES))
    snapback = ((strength.shift(1) < p["rsi_threshold"])
                & (strength >= p["rsi_threshold"]) & (df.Close > df.Close.shift(1)))
    if ablation == "no_snapback":
        snapback = strength < p["rsi_threshold"]
    trigger = (snapback & (df.Close < mean)).fillna(False)
    regime_ok = labels.isin(ARMS[arm])
    target_room = p["target_atr"] * scale / df.Close > 2 * round_trip_cost
    mean_room = (mean - df.Close) / df.Close > 2 * round_trip_cost
    if ablation == "no_mean_room":
        mean_room = pd.Series(True, index=df.index)
    eligible = (ready & regime_ok & evidence_mask(df, health, frequency)).fillna(False)
    entries = eligible & trigger & target_room & mean_room
    mean_exit = df.Close >= mean
    if ablation == "no_mean_exit":
        mean_exit = pd.Series(False, index=df.index)
    return pd.DataFrame({
        "signal": entries.astype(int), "atr": scale,
        "stop_distance": p["stop_atr"] * scale,
        "target_distance": p["target_atr"] * scale,
        "eligible_long": eligible.astype(bool), "eligible_short": False,
        "close_long": (mean_exit | (strength >= 70)).fillna(False), "close_short": False,
        "max_hold_minutes": p["hold_hours"] * 60,
        "position_size": (0.01 * df.Close / (p["stop_atr"] * scale)).clip(upper=1).fillna(0),
        "regime": labels, "rsi": strength, "prior_mean": mean,
        "ready": ready, "trigger": trigger, "regime_ok": regime_ok,
        "target_room": target_room, "mean_room": mean_room,
    }, index=df.index)
