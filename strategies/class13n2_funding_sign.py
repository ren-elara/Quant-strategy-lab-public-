"""C13-N2: entry-only settled-funding sign gates on original Class 13.

Hour-open labels become decisions one hour later. Funding availability follows
data.funding: first hourly decision strictly after settlement, or later receipt.
This module builds causal signals; it does not implement perpetual accounting.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from importlib import import_module

import numpy as np
import pandas as pd

from data.funding import settled_at
from research.class13_heavyweight import Config as ParentConfig, build_signal as parent_signal

VARIANTS = ("A_unchanged_control", "B_funding_gate", "C_inverse_gate")
GRIDS = {
    "entry_channel": (3, 4, 6, 9, 12),
    "exit_channel": (1, 2, 3, 4, 6),
    "atr_period": (7, 10, 14, 20, 28),
    "stop_atr": (1., 1.25, 1.5, 2., 2.5),
    "target_atr": (1., 1.5, 2., 3., 4.),
    "max_hold_minutes": (180, 360, 720, 1440, 2880),
    "funding_max_age_hours": (4., 6., 8., 12., 16.),
}
EVIDENCE_KEYS = ("trade_minutes_authenticated", "mark_minutes_authenticated",
                 "funding_authenticated", "full_two_year_coverage_valid",
                 "causal_execution_verified", "independent_funded_accounting_verified")


@dataclass(frozen=True)
class Config:
    variant: str = VARIANTS[0]
    entry_channel: int = 6
    exit_channel: int = 3
    atr_period: int = 14
    stop_atr: float = 1.5
    target_atr: float = 2.
    max_hold_minutes: int = 720
    funding_max_age_hours: float = 12.
    entry_momentum: bool = False
    regime_gate: bool = True
    channel_exit: bool = True

    def __post_init__(self):
        if self.variant not in VARIANTS:
            raise ValueError("Unknown C13-N2 variant")
        for key in ("entry_channel", "exit_channel", "atr_period", "max_hold_minutes"):
            value = getattr(self, key)
            if isinstance(value, bool) or not isinstance(value, int) or value < (2 if key == "atr_period" else 1):
                raise ValueError(f"Invalid positive integer {key}")
        for key in ("stop_atr", "target_atr", "funding_max_age_hours"):
            if not np.isfinite(getattr(self, key)) or getattr(self, key) <= 0:
                raise ValueError(f"Invalid positive {key}")


def registry():
    """Deduplicate computation, retaining all five-value sensitivity labels."""
    configs, labels, lookup = [], [], {}

    def add(config, kind, parameter="", value=""):
        key = tuple(asdict(config).values())
        if key not in lookup:
            lookup[key] = f"c{len(configs):03d}"
            configs.append(dict(config_id=lookup[key], **asdict(config)))
        labels.append(dict(config_id=lookup[key], variant=config.variant,
                           kind=kind, parameter=parameter, value=value))

    for variant in VARIANTS:
        base = Config(variant)
        add(base, "primary")
        for key, values in GRIDS.items():
            for value in values:
                add(replace(base, **{key: value}), "sensitivity", key, value)
        for key, value in (("entry_momentum", True), ("regime_gate", False), ("channel_exit", False)):
            add(replace(base, **{key: value}), "ablation", key, value)
    return configs, labels


def continuation(hourly, config, *, round_trip_cost=.003, health=None, frequency=None, regime=None):
    """Call the unchanged original plugin at primary settings."""
    default = Config(config.variant, funding_max_age_hours=config.funding_max_age_hours)
    kwargs = dict(health=health, frequency=frequency, regime=regime, round_trip_cost=round_trip_cost)
    if config == default:
        return import_module("strategies.13_hourly_short_channel_breakout").build_signal(hourly, **kwargs)
    options = {k: v for k, v in asdict(config).items() if k not in ("variant", "funding_max_age_hours")}
    return parent_signal(hourly, ParentConfig("C13N2_parent", **options), **kwargs)


def build_signal(hourly, funding, config=Config(), *, round_trip_cost=.003,
                 health=None, frequency=None, regime=None, _observed=None):
    base = continuation(hourly, config, round_trip_cost=round_trip_cost,
                        health=health, frequency=frequency, regime=regime)
    decisions = hourly.index + pd.Timedelta(hours=1)
    if _observed is None:
        observed = settled_at(funding, decisions)
    else:
        if not _observed.index.equals(decisions):
            raise ValueError("Cached funding must match exact decision timestamps")
        observed = _observed.copy()
    observed.index = hourly.index
    valid = (observed.fundingRate.notna() & np.isfinite(observed.fundingRate)
             & observed.fundingTime.lt(pd.Series(decisions, index=hourly.index))
             & observed.age_hours.ge(0) & observed.age_hours.le(config.funding_max_age_hours))
    original = base.signal.copy()
    product = original * observed.fundingRate
    if config.variant == VARIANTS[1]:
        base.loc[~(valid & product.lt(0)), "signal"] = 0
    elif config.variant == VARIANTS[2]:
        base.loc[~(valid & product.gt(0)), "signal"] = 0
    # Eligibility and exit intents retain their parent meaning. A funding
    # sign change does not turn this entry-only experiment into an exit filter.
    return base.assign(continuation_signal=original, funding_rate=observed.fundingRate,
                       funding_at=observed.fundingTime, funding_available_at=observed.available_at,
                       funding_age_hours=observed.age_hours, funding_valid=valid)


def require_evidence(gate):
    if not all(gate.get(key) is True for key in EVIDENCE_KEYS):
        raise RuntimeError("BLOCKED: authenticated perpetual trade/mark/funding and independent funded accounting required")


def numerical_verdict(rows):
    """User's exact frozen screen; no additional economic conditions."""
    out = []
    for variant in VARIANTS:
        group = rows.loc[rows.variant.eq(variant)]
        complete = len(group) == 6 and set(zip(group.fold, group.scenario)) == {
            (f"F{f}", s) for f in (1, 2, 3) for s in ("base", "stress")}
        valid = complete and group.status.eq("VALID").all()
        base = group.loc[group.scenario.eq("base")]
        stress = group.loc[group.scenario.eq("stress")]
        counts = pd.to_numeric(group.active_closes, errors="coerce")
        bp = pd.to_numeric(base.profit_factor, errors="coerce")
        sp = pd.to_numeric(stress.profit_factor, errors="coerce")
        cb = pd.to_numeric(base.active_closes, errors="coerce").sum(min_count=3)
        cs = pd.to_numeric(stress.active_closes, errors="coerce").sum(min_count=3)
        event_pass = bool(valid and counts.notna().all() and counts.ge(1).all() and cb >= 20 and cs >= 20)
        median = float(bp.median()) if len(bp) == 3 and bp.notna().all() else np.nan
        stress_passes = int(sp.gt(1).sum()) if len(sp) == 3 and sp.notna().all() else None
        economic_pass = bool(event_pass and bp.notna().all() and sp.notna().all()
                             and median > 1 and stress_passes >= 2)
        status = "BLOCKED" if not valid else ("INSUFFICIENT-EVENTS" if not event_pass else ("PASS" if economic_pass else "FAIL"))
        out.append(dict(variant=variant, complete_3x2=complete, valid_data_and_accounting=bool(valid),
                        pooled_base_closes=cb if valid else np.nan, pooled_stress_closes=cs if valid else np.nan,
                        minimum_one_each_cell=bool(valid and counts.ge(1).all()), median_base_pf=median if valid else np.nan,
                        stress_pf_gt_1_folds=stress_passes if valid else None,
                        event_pass=event_pass, economic_pass=economic_pass, verdict=status))
    return pd.DataFrame(out)
