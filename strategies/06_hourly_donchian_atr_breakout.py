"""PLAN 06: preregistered causal hourly BTC Donchian breakouts.

The conventional launcher retains its 55/20 breakout and completed-4h EMA
confirmation. ``build_signal_variant`` exposes the three frozen class-06
parameterizations to the rolling-fold evaluator without fitting parameters.
Short signals are a research-only synthetic directional lane in the shared
spot-price engine; they do not model borrow, funding, margin, or live shorts.
"""
import pandas as pd

from indicators.causal import donchian, ema
from .common import result, size
from .multitimeframe import available, evidence_mask, shared_regime

REQUIRED_TIMEFRAMES = ("1h", "4h", "1m")
DECISION_TIMEFRAME = "1h"

PARAMETERS_BY_VARIANT = {
    "06A": {"entry_channel": 20, "exit_channel": 10, "atr_period": 14,
            "stop_atr": 2, "target_atr": 4, "trailing": True,
            "max_hold_bars": 72, "min_trades_90d": 6},
    "06B": {"entry_channel": 55, "exit_channel": 20, "atr_period": 14,
            "stop_atr": 2, "target_atr": 4, "trailing": True,
            "max_hold_bars": 72, "min_trades_90d": 6},
    "06C": {"entry_channel": 10, "exit_channel": 5, "atr_period": 14,
            "stop_atr": 2, "target_atr": 4, "trailing": True,
            "max_hold_bars": 72, "min_trades_90d": 6,
            "atr_expansion_multiple": 1.10, "atr_expansion_lag": 6},
}

# The launcher retains its completed-4h confirmation; research variants are explicit.
PARAMETERS = {"entry_channel": 55, "exit_channel": 20, "atr_period": 14,
              "ema_4h": 50, "stop_atr": 2, "target_atr": 4,
              "trailing": True, "max_hold_bars": 72, "min_trades_90d": 6}


def build_signal_variant(df, variant, *, timeframes=None, regime=None, health=None,
                         frequency=None, round_trip_cost=.003,
                         entry_channel=None, entry_ablation=False,
                         exit_ablation=False):
    """Build one preregistered variant using only completed decision bars.

    ``entry_channel`` is exposed only for the frozen sensitivity diagnostic.
    The two ablation switches are diagnostic-only interventions; the normal
    primary evaluation uses their default values.
    """
    if variant not in PARAMETERS_BY_VARIANT:
        raise ValueError(f"Unknown class-06 variant: {variant}")
    parameters = PARAMETERS_BY_VARIANT[variant]
    entry_length = parameters["entry_channel"] if entry_channel is None else int(entry_channel)
    exit_length = parameters["exit_channel"]
    if entry_length < 1:
        raise ValueError("entry_channel must be positive")

    entry = donchian(df.High, df.Low, entry_length)
    exits = donchian(df.High, df.Low, exit_length)
    labels = shared_regime(df, 60, timeframes, regime)
    signals = result(df, pd.Series(0, index=df.index),
                     parameters["stop_atr"], parameters["target_atr"])

    ready = signals.atr.notna() & exits.notna().all(axis=1)
    if not entry_ablation:
        ready &= entry.notna().all(axis=1)
    common_eligible = evidence_mask(df, health, frequency) & ready
    eligible_long = (common_eligible & labels.eq("trend_up")).fillna(False)
    eligible_short = (common_eligible & labels.eq("trend_down")).fillna(False)

    if entry_ablation:
        breakout_long = pd.Series(True, index=df.index)
        breakout_short = pd.Series(True, index=df.index)
    else:
        breakout_long = df.Close > entry.upper
        breakout_short = df.Close < entry.lower

    expansion = pd.Series(True, index=df.index)
    if variant == "06C":
        lag = parameters["atr_expansion_lag"]
        expansion = signals.atr >= signals.atr.shift(lag) * parameters["atr_expansion_multiple"]

    # 4x ATR target room must strictly exceed twice round-trip friction.
    target_room = signals.target_distance / df.Close > 2 * round_trip_cost
    long_entry = eligible_long & breakout_long & expansion & target_room
    short_entry = eligible_short & breakout_short & expansion & target_room
    signals.loc[long_entry, "signal"] = 1
    signals.loc[short_entry, "signal"] = -1

    if exit_ablation:
        close_long = pd.Series(False, index=df.index)
        close_short = pd.Series(False, index=df.index)
    else:
        close_long = df.Close < exits.lower
        close_short = df.Close > exits.upper

    return signals.assign(
        position_size=size(df),
        regime=labels,
        eligible_long=eligible_long,
        eligible_short=eligible_short,
        close_long=close_long.fillna(False),
        close_short=close_short.fillna(False),
        trail_stop_long=df.Close - 2 * signals.atr,
        trail_stop_short=df.Close + 2 * signals.atr,
        max_hold_minutes=parameters["max_hold_bars"] * 60,
    )


def build_signal(df, *, timeframes=None, regime=None, health=None, frequency=None,
                 round_trip_cost=.003):
    """Conventional 55/20 rule with fresh completed-4h EMA confirmation."""
    channel = donchian(df.High, df.Low, 55)
    exits = donchian(df.High, df.Low, 20)
    labels = shared_regime(df, 60, timeframes, regime)
    slow = (timeframes or {}).get("4h")
    confirmation = pd.DataFrame(index=df.index, columns=["close", "ema"], dtype=float)
    if slow is not None:
        values = pd.DataFrame({"close": slow.Close, "ema": ema(slow.Close, 50)})
        confirmation = available(values, 240, df.index + pd.Timedelta(hours=1))
        confirmation.index = df.index
    out = result(df, pd.Series(0, index=df.index), 2, 4)
    ready = out.atr.notna() & channel.notna().all(axis=1) & exits.notna().all(axis=1)
    eligible = evidence_mask(df, health, frequency) & ready & confirmation.notna().all(axis=1)
    long = (eligible & labels.eq("trend_up")).fillna(False)
    short = (eligible & labels.eq("trend_down")).fillna(False)
    room = out.target_distance / df.Close > 2 * round_trip_cost
    out.loc[long & room & (df.Close > channel.upper) & (confirmation.close > confirmation.ema), "signal"] = 1
    out.loc[short & room & (df.Close < channel.lower) & (confirmation.close < confirmation.ema), "signal"] = -1
    return out.assign(position_size=size(df), regime=labels,
                      eligible_long=long, eligible_short=short,
                      close_long=(df.Close < exits.lower), close_short=(df.Close > exits.upper),
                      trail_stop_long=df.Close - 2 * out.atr,
                      trail_stop_short=df.Close + 2 * out.atr,
                      max_hold_minutes=72 * 60)
