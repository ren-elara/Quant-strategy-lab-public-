"""Class 08: preregistered EMA20/50 trend-pullback continuation variants.

The launcher retains the fail-closed perpetual funding API. Research can call
``build_variant_signal`` with 08A, 08B, or 08C to replay each frozen hypothesis
through the same causal 1h/1m spot execution path. All signals use completed
hourly candles. The research variants are long-only for fully paid BTC-USDT
spot; the conventional funding signal requires explicit perpetual provenance,
funding history and venue access.
"""
from __future__ import annotations

import pandas as pd

from data.funding import settled_at
from indicators.causal import ema
from .common import result, size
from .multitimeframe import evidence_mask, shared_regime

REQUIRED_TIMEFRAMES = ("1h", "1m")
REQUIRED_DATA = ("binance_usdm_perpetual_ohlcv", "settled_funding", "perpetual_accounting")
DECISION_TIMEFRAME = "1h"

VARIANTS = {
    "08A": {
        "ema_fast": 20, "ema_slow": 50, "slope_lookback": 5,
        "pullback_lookback": 3, "stop_atr": 2.0, "target_atr": 3.0,
        "max_hold_hours": 24,
    },
    "08B": {
        "ema_fast": 20, "ema_slow": 50, "slope_lookback": 10,
        "pullback_lookback": 6, "stop_atr": 2.5, "target_atr": 4.0,
        "max_hold_hours": 36,
    },
    "08C": {
        "ema_fast": 20, "ema_slow": 50, "slope_lookback": 3,
        "pullback_lookback": 4, "breakout_lookback": 2,
        "stop_atr": 1.5, "target_atr": 2.5,
        "max_hold_hours": 12,
    },
}

# Funding launcher parameters are independent from the explicit spot research variants.
PARAMETERS = {"atr_period": 14, "funding_entry": .0003, "funding_exit": .0001,
              "max_funding_age_hours": 12, "stop_atr": 2, "target_atr": 3,
              "trailing": False, "max_hold_bars": 24, "min_trades_90d": 6,
              "max_gross_exposure": 1., "availability": "first hourly decision strictly after settlement"}


def _any_true_in_prior(values: pd.Series, lookback: int) -> pd.Series:
    return (values.shift(1).rolling(lookback, min_periods=lookback)
            .sum().ge(1)).fillna(False)


def build_variant_signal(
    df,
    *,
    variant="08A",
    parameters=None,
    timeframes=None,
    regime=None,
    health=None,
    frequency=None,
    round_trip_cost=0.003,
    regime_filter=None,
    entry_ablation=False,
    exit_ablation=False,
):
    """Build one frozen variant, with explicit diagnostic-only overrides."""
    if variant not in VARIANTS:
        raise ValueError(f"Unknown class-08 variant: {variant}")
    p = dict(VARIANTS[variant] if parameters is None else parameters)
    fast = ema(df.Close, p["ema_fast"])
    slow = ema(df.Close, p["ema_slow"])
    out = result(df, pd.Series(0, index=df.index), p["stop_atr"], p["target_atr"])
    labels = shared_regime(df, 60, timeframes, regime)
    required_label = "trend_up" if regime_filter is None else regime_filter

    slope = slow.shift(p["slope_lookback"])
    ready = (fast.notna() & slow.notna() & slope.notna() & out.atr.notna() &
             out.atr.gt(0) & labels.notna())
    eligible = (evidence_mask(df, health, frequency) & ready &
                labels.eq(required_label) & fast.gt(slow) & slow.gt(slope))
    reclaim = df.Close.shift(1).le(fast.shift(1)) & df.Close.gt(fast)
    fast_touch = _any_true_in_prior(df.Low.le(fast), p["pullback_lookback"])

    if variant == "08A":
        setup = reclaim if entry_ablation else (reclaim & fast_touch)
        exit_below = fast
    elif variant == "08B":
        slow_touch = _any_true_in_prior(df.Low.le(slow), p["pullback_lookback"])
        setup = reclaim if entry_ablation else (reclaim & slow_touch)
        exit_below = slow
    else:
        holding_floor = (df.Close.shift(1).ge(slow.shift(1))
                         .rolling(p["pullback_lookback"],
                                  min_periods=p["pullback_lookback"])
                         .sum().eq(p["pullback_lookback"]).fillna(False))
        previous_high = (df.High.shift(1)
                         .rolling(p["breakout_lookback"],
                                  min_periods=p["breakout_lookback"]).max())
        breakout = df.Close.gt(previous_high)
        setup = reclaim if entry_ablation else (fast_touch & holding_floor & breakout)
        exit_below = fast

    room = out.target_distance / df.Close > 2 * round_trip_cost
    out.loc[eligible & setup & room, "signal"] = 1
    discretionary_exit = pd.Series(False, index=df.index)
    if not exit_ablation:
        discretionary_exit = df.Close.lt(exit_below).fillna(False)
    false = pd.Series(False, index=df.index)
    return out.assign(
        position_size=size(df), regime=labels, eligible_long=eligible.fillna(False),
        eligible_short=false, close_long=discretionary_exit,
        close_short=false, max_hold_minutes=p["max_hold_hours"] * 60,
    )


def build_signal(df, *, timeframes=None, regime=None, funding=None, venue_access=False,
                 health=None, frequency=None, round_trip_cost=.003):
    """Conventional signed funding signal; missing perpetual evidence is off."""
    labels = shared_regime(df, 60, timeframes, regime)
    known = settled_at(funding, df.index + pd.Timedelta(hours=1))
    known.index = df.index
    out = result(df, pd.Series(0, index=df.index), PARAMETERS["stop_atr"], PARAMETERS["target_atr"])
    perpetual = (df.attrs.get("market") == "binance_usdm_perpetual" and
                 df.attrs.get("symbol") == "BTCUSDT" and venue_access is True)
    fresh = known.age_hours.between(0, PARAMETERS["max_funding_age_hours"])
    ready = (out.atr > 0) & df.High.shift(1).notna() & df.Low.shift(1).notna()
    eligible = evidence_mask(df, health, frequency) & ready & fresh & perpetual
    long = (eligible & labels.isin(["trend_up", "chop_lowvol", "chop_highvol"])).fillna(False)
    short = (eligible & labels.isin(["trend_down", "chop_lowvol", "chop_highvol"])).fillna(False)
    room = out.target_distance / df.Close > 2 * round_trip_cost
    out.loc[short & room & known.fundingRate.ge(PARAMETERS["funding_entry"]) & (df.Close < df.Low.shift(1)), "signal"] = -1
    out.loc[long & room & known.fundingRate.le(-PARAMETERS["funding_entry"]) & (df.Close > df.High.shift(1)), "signal"] = 1
    return out.assign(position_size=size(df), regime=labels,
                      funding_rate=known.fundingRate, funding_time=known.fundingTime,
                      funding_available_at=known.available_at, funding_age_hours=known.age_hours,
                      eligible_long=long, eligible_short=short,
                      close_long=known.fundingRate.gt(-PARAMETERS["funding_exit"]) | ~fresh,
                      close_short=known.fundingRate.lt(PARAMETERS["funding_exit"]) | ~fresh,
                      max_hold_minutes=PARAMETERS["max_hold_bars"] * 60)
