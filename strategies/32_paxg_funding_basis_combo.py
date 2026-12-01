"""Frozen Swarm5 PAXG funding plus basis convergence; full pair costs required."""
from __future__ import annotations

from importlib import import_module

import numpy as np

_carry = import_module("strategies.31_paxg_regime_funding_carry")

DECISION_TIMEFRAME = "1h"
REQUIRED_TIMEFRAMES = ("1h",)
REQUIRED_DATA = ("perpetual_accounting", "paxg_carry_accounting")
POSITION_MODEL = "equal-unit-spot-perpetual-pair"
VARIANTS = {
    "32_premium_z15": {"direction": 1, "entry_z": 1.5},
    "32_discount_z15": {"direction": -1, "entry_z": -1.5},
}
PARAMETERS = {"funding_z_prior_records": 42, "funding_mean_records": 6,
              "max_funding_age_hours": 9, "exit_basis_fraction": .0001,
              "max_hold_hours": 72, "max_hold_bars": 72,
              "trailing": False, "min_trades_90d": 20}


def build_signal(spot, *, perpetual=None, funding=None, variant="32_premium_z15",
                 costs=None, **kwargs):
    if variant not in VARIANTS:
        raise ValueError("Unknown frozen PAXG funding/basis variant")
    if perpetual is None or funding is None or len(funding) == 0 or costs is None:
        return _carry.failclosed_inactive(spot, variant)
    out = _carry.carry_features(spot, perpetual=perpetual, funding=funding)
    direction = VARIANTS[variant]["direction"]
    friction, borrow = _carry.cost_hurdles(costs, direction)
    ready = (out.price_ready & out.funding_ready & np.isfinite(out.basis) &
             np.isfinite(friction+borrow))
    entry = (ready & (direction*out.funding_z).ge(1.5) &
             (direction*out.hourly_rate).gt(0) & (direction*out.hourly_mean6).gt(0) &
             (direction*out.basis).ge(friction+borrow+.0001) &
             (direction*72*out.hourly_mean6).gt(borrow))
    out["signal"] = entry.astype(int)*direction
    out["position_size"] = np.where(entry, .03, 0.)
    out["close_position"] = (~ready | (direction*out.basis).le(.0001) |
                             (direction*out.hourly_rate).le(0) |
                             (direction*out.funding_z).le(0))
    out["ready"] = ready
    out["variant"] = variant
    out["forecast_funding_fraction"] = direction*72*out.hourly_mean6
    out["forecast_borrow_fraction"] = borrow
    out["round_trip_one_leg_fraction"] = friction
    return out
