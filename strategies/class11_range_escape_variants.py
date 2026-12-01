"""Separate preregistered class-11 parameterizations; legacy plugin is untouched.

Not numbered: the generic strategy/plugin loader must not silently add these
retrospective experimental variants to operational or benchmark universes.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from types import SimpleNamespace

import numpy as np
import pandas as pd

from indicators.causal import atr, donchian
from indicators.regime import classify_regime
from strategies.multitimeframe import evidence_mask, shared_regime


@dataclass(frozen=True)
class Parameters:
    entry_channel: int
    atr_period: int
    stop_atr: float
    target_atr: float
    max_hold_hours: int

    def __post_init__(self):
        for name in ("entry_channel", "atr_period", "max_hold_hours"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if min(self.stop_atr, self.target_atr) <= 0 or not np.isfinite(
                [self.stop_atr, self.target_atr]).all():
            raise ValueError("ATR multipliers must be finite and positive")


VARIANTS = {
    "H11A_fast12": Parameters(12, 14, 1.5, 3., 6),
    "H11B_day24": Parameters(24, 14, 2., 4., 12),
    "H11C_slow36": Parameters(36, 14, 2.5, 5., 24),
}
GRIDS = {
    "H11A_fast12": dict(entry_channel=[6, 9, 12, 15, 18], atr_period=[7, 10, 14, 21, 28],
                        stop_atr=[1., 1.25, 1.5, 1.75, 2.], target_atr=[2., 2.5, 3., 3.5, 4.],
                        max_hold_hours=[3, 4, 6, 9, 12]),
    "H11B_day24": dict(entry_channel=[12, 18, 24, 30, 36], atr_period=[7, 10, 14, 21, 28],
                       stop_atr=[1., 1.5, 2., 2.5, 3.], target_atr=[2., 3., 4., 5., 6.],
                       max_hold_hours=[6, 9, 12, 18, 24]),
    "H11C_slow36": dict(entry_channel=[18, 27, 36, 45, 54], atr_period=[7, 10, 14, 21, 28],
                        stop_atr=[1.5, 2., 2.5, 3., 3.5], target_atr=[3., 4., 5., 6., 7.],
                        max_hold_hours=[12, 18, 24, 36, 48]),
}
ABLATIONS = ("entry_without_range", "exit_without_trailing",
             "exit_without_regime_departure", "exit_without_time_limit")


def configurations():
    """75 distinct configurations; primary points are reused on five axes."""
    configs = []
    for variant, params in VARIANTS.items():
        configs.append(dict(variant=variant, setting="primary", kind="primary", axis="primary",
                            value=None, parameters=asdict(params), ablation=None))
        for axis, values in GRIDS[variant].items():
            for value in values:
                if value == getattr(params, axis):
                    continue
                configs.append(dict(variant=variant, setting=f"{axis}_{value:g}", kind="sensitivity",
                                    axis=axis, value=value,
                                    parameters=asdict(replace(params, **{axis: value})), ablation=None))
        for ablation in ABLATIONS:
            configs.append(dict(variant=variant, setting=ablation, kind="ablation", axis=ablation,
                                value=None, parameters=asdict(params), ablation=ablation))
    assert len(configs) == 75
    return configs


def build_signal(df, parameters, *, ablation=None, timeframes=None, regime=None,
                 health=None, frequency=None, round_trip_cost=.003, diagnostics=None):
    if ablation is not None and ablation not in ABLATIONS:
        raise ValueError("Unknown ablation")
    p = parameters
    a = atr(df.High, df.Low, df.Close, p.atr_period)
    channel = donchian(df.High, df.Low, p.entry_channel)
    labels = shared_regime(df, 60, timeframes, regime)
    ready = a.notna() & a.gt(0) & channel.notna().all(axis=1)
    known = evidence_mask(df, health, frequency) & ready & labels.notna()
    entry_ok = (known & labels.eq("chop_highvol")).fillna(False)
    eligible = known if ablation == "exit_without_regime_departure" else entry_ok
    room = a * p.target_atr / df.Close > 2 * round_trip_cost
    if ablation == "entry_without_range":
        long, short = df.Close.gt(df.Close.shift(1)), df.Close.lt(df.Close.shift(1))
    else:
        long, short = df.Close.gt(channel.upper), df.Close.lt(channel.lower)
    signal = pd.Series(0, index=df.index, dtype=int)
    signal.loc[entry_ok & room & long] = 1
    signal.loc[entry_ok & room & short] = -1
    if diagnostics is None:
        diagnostics = classify_regime(df.High, df.Low, df.Close)
    return pd.DataFrame({
        "signal": signal, "atr": a, "stop_distance": a * p.stop_atr,
        "target_distance": a * p.target_atr, "regime": labels,
        "eligible_long": eligible.fillna(False).astype(bool),
        "eligible_short": eligible.fillna(False).astype(bool),
        "close_long": False, "close_short": False,
        "trail_stop_long": df.Close - p.stop_atr * a,
        "trail_stop_short": df.Close + p.stop_atr * a,
        # One million minutes exceeds every scored window; no elapsed exit can fire.
        "max_hold_minutes": 1_000_000 if ablation == "exit_without_time_limit" else 60 * p.max_hold_hours,
        "channel_upper": channel.upper, "channel_lower": channel.lower,
        "entry_ok": entry_ok, "room": room, "raw_range_long": long, "raw_range_short": short,
        "vol_percentile": diagnostics.vol_percentile.reindex(df.index),
        "adx": diagnostics.adx.reindex(df.index),
    }, index=df.index)


def plugin(config):
    params = Parameters(**config["parameters"])

    def build(df, **kwargs):
        return build_signal(df, params, ablation=config["ablation"], **kwargs)

    return SimpleNamespace(__name__="strategies." + config["variant"],
                           REQUIRED_TIMEFRAMES=("1m", "1h"), DECISION_TIMEFRAME="1h",
                           PARAMETERS={**asdict(params), "trailing": config["ablation"] != "exit_without_trailing",
                                       "min_trades_90d": 6}, build_signal=build)
