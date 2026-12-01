"""Frozen C08-N2 confirmed pullbacks and an entry-only raw-open room gate.

Availability-labelled completed-hour features come from unchanged Class 08-N1.
Schedules never depend on fills, cost tier, account health, or a room veto.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
import pandas as pd

from strategies.class08n1_pullback import EVENT_COLUMNS, completed_hours, features

ARMS = ("A_unchanged_C_control", "B_cost_room_gate", "C_room_gate_loose")
ROOMS = (.006, .008, .010, .012, .016)
ANCHORS = (6, 8, 10)
THRESHOLDS = dict(zip(ARMS, (None, .012, .008)))


@dataclass(frozen=True)
class Config:
    variant: str
    threshold: float | None
    anchor_hours: int = 8
    primary: bool = False

    def __post_init__(self):
        if self.anchor_hours not in ANCHORS:
            raise ValueError("Unregistered confirmation window")
        if self.threshold is not None and self.threshold not in ROOMS:
            raise ValueError("Unregistered room threshold")
        if self.primary and (self.variant not in ARMS or self.anchor_hours != 8 or
                             self.threshold != THRESHOLDS[self.variant]):
            raise ValueError("Primary definition cannot change")

    @property
    def key(self):
        room = "off" if self.threshold is None else f"{self.threshold:.3f}"
        return f"room_{room}_anchor_{self.anchor_hours}h"


def configurations():
    """18 distinct mechanisms, including 3 primaries; no duplicate trials."""
    result = []
    for threshold in (None, *ROOMS):
        for anchor in ANCHORS:
            primary_arm = next((a for a, v in THRESHOLDS.items()
                                if threshold == v and anchor == 8), None)
            result.append(Config(primary_arm or "sensitivity", threshold, anchor,
                                 primary_arm is not None))
    return result


def confirmed_schedule(feat, start, end, anchor_hours=8):
    """Oldest anchor; confirm at ages 1..N inclusive; consume all terminals.

    The eight-hour case is checked against the original C implementation.
    A later pullback never replaces pending state, and a terminal hour cannot
    start a replacement, whether a subsequent entry passes room or not.
    """
    if anchor_hours not in ANCHORS:
        raise ValueError("Unregistered confirmation window")
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    if feat.index.tz is None or not feat.index.is_unique or not feat.index.is_monotonic_increasing:
        raise ValueError("Require unique increasing availability times")
    events, traces, pending = [], [], None
    for t, row in feat.loc[(feat.index >= start) & (feat.index < end)].iterrows():
        d, p = int(row.direction), int(row.pullback)
        signal, status, ignored, anchor = 0, "", False, None
        if pending is not None:
            age = (t-pending["setup_time"]).total_seconds()/3600
            if d != pending["direction"]:
                status, pending = "invalidated-direction", None
            elif age > anchor_hours:
                status, pending = "expired", None
            elif age > 0 and (row.Close > pending["anchor_high"] if d > 0
                              else row.Close < pending["anchor_low"]):
                signal, anchor, pending, status = d, pending, None, "confirmed"
            elif age >= anchor_hours:
                status, pending = "expired", None
            ignored = bool(p)
        elif p:
            pending = dict(setup_time=t, setup_id=t.isoformat()+"_"+str(p), direction=p,
                           anchor_high=float(row.High), anchor_low=float(row.Low))
            status = "created"
        if signal:
            events.append(dict(entry=t, setup_time=anchor["setup_time"], setup_id=anchor["setup_id"],
                direction=signal, signal_atr=float(row.atr), anchor_high=anchor["anchor_high"],
                anchor_low=anchor["anchor_low"], wait_hours=(t-anchor["setup_time"]).total_seconds()/3600,
                regime=str(row.regime) if pd.notna(row.regime) else "unknown",
                vol_percentile=float(row.vol_percentile), adx=float(row.adx),
                ema_fast=float(row.ema_fast), ema_slow=float(row.ema_slow),
                slope3=float(row.slope3), signal_close=float(row.Close)))
        traces.append(dict(available_at=t, direction=d, pullback=p, signal=signal, status=status,
            ignored_pullback=ignored, pending_id=pending["setup_id"] if pending else "",
            pending_direction=pending["direction"] if pending else 0))
    return pd.DataFrame(events, columns=EVENT_COLUMNS), pd.DataFrame(traces)


def room_gate(events, raw_opens, threshold):
    """Exact next-open admission, with no close-price or nearest-time fallback.

    Equality passes. A failed/missing open consumes this impulse; it cannot
    retry next minute. Filtering does not feed back into the pending machine.
    The caller must authenticate market identity before economic evaluation.
    """
    if threshold is not None and (not math.isfinite(threshold) or threshold < 0):
        raise ValueError("Invalid room threshold")
    if raw_opens.index.tz is None or not raw_opens.index.is_unique:
        raise ValueError("Require unique timezone-aware raw opens")
    out = events.copy()
    values = raw_opens.reindex(pd.DatetimeIndex(out.entry)).to_numpy(float)
    valid = np.isfinite(values) & (values > 0)
    atr = out.signal_atr.to_numpy(float)
    if not (np.isfinite(atr) & (atr > 0)).all():
        raise ValueError("Invalid confirmation ATR")
    ratio = np.divide(3*atr, values, out=np.full(len(values), np.nan), where=valid)
    out["next_raw_open"], out["target_room"] = values, ratio
    out["room_threshold"] = threshold
    out["open_known"] = valid
    out["room_pass"] = valid & (True if threshold is None else ratio >= threshold)
    out["room_reason"] = np.where(~valid, "missing-raw-open",
                                  np.where(out.room_pass, "accepted", "room-rejected-consumed"))
    return out.loc[out.room_pass].reset_index(drop=True), out


def numerical_verdict(rows, *, evidence_verified):
    """The evidence gate precedes event/economic gates; unknown is never zero."""
    if not evidence_verified:
        return dict(verdict="BLOCKED", passed=False, event_floor_pass=None,
                    base_active_closes=None, stress_active_closes=None,
                    median_base_fold_pf=None, stress_folds_pf_gt_one=None)
    x = pd.DataFrame(rows)
    required = {"fold", "scenario", "trades", "profit_factor"}
    if not required.issubset(x.columns):
        return dict(verdict="INVALID", passed=False, event_floor_pass=False)
    base, stress = x.loc[x.scenario.eq("base")], x.loc[x.scenario.eq("stress")]
    complete = (len(x) == 6 and not x.duplicated(["fold", "scenario"]).any() and
                set(base.fold) == set(stress.fold) == {"F1", "F2", "F3"})
    counts = pd.to_numeric(x.trades, errors="coerce")
    valid_counts = bool(counts.notna().all() and np.isfinite(counts).all() and
                        counts.ge(0).all() and counts.mod(1).eq(0).all())
    if not valid_counts:
        return dict(verdict="FAIL/INSUFFICIENT-EVENTS", passed=False,
                    event_floor_pass=False, base_active_closes=None,
                    stress_active_closes=None, median_base_fold_pf=None,
                    stress_folds_pf_gt_one=None)
    x["trades"] = counts
    base, stress = x.loc[x.scenario.eq("base")], x.loc[x.scenario.eq("stress")]
    event = bool(complete and valid_counts and (counts >= 1).all() and
                 base.trades.sum() >= 20 and stress.trades.sum() >= 20)
    known = bool(complete and x.profit_factor.notna().all())
    median = float(np.median(base.profit_factor)) if known else np.nan
    wins = int((stress.profit_factor > 1).sum())
    passed = bool(event and known and median > 1 and wins >= 2)
    return dict(verdict="RESEARCH-PASS" if passed else
                ("FAIL/INSUFFICIENT-EVENTS" if not event else "FAIL"), passed=passed,
                event_floor_pass=event, all_pf_known=known,
                base_active_closes=int(base.trades.sum()), stress_active_closes=int(stress.trades.sum()),
                median_base_fold_pf=median, stress_folds_pf_gt_one=wins)
