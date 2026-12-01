"""Causal C11-EC1 intents; these are not fills or funded account observations."""
from __future__ import annotations

from dataclasses import replace
import math

import numpy as np
import pandas as pd

from portfolio.small_account import quantize_step, scenario_model
from strategies.class11_range_escape_variants import Parameters, build_signal


def build_intents(frame, config, *, regime=None, diagnostics=None, health=None,
                  frequency=None, round_trip_cost=.003, decision_start=None,
                  decision_end=None):
    """Warm features on context, but reset the pending machine at OOS availability.

    A confirmation candle is consumed exactly once, even after cap rejection.
    Account-flat/occupancy and maker execution remain separate replay prerequisites.
    """
    if config["mode"] not in {"whole", "accept"}:
        raise ValueError("Unknown acceptance mode")
    cap = config["extension_cap_atr"]
    if cap is not None and (not math.isfinite(cap) or cap <= 0):
        raise ValueError("Cap must be positive and finite")
    p = Parameters(**config["parameters"])
    out = build_signal(frame, p, regime=regime, diagnostics=diagnostics, health=health,
                       frequency=frequency, round_trip_cost=round_trip_cost)
    out["original_b_impulse"] = out.signal.copy()
    out["signal"] = 0
    out["pending_started"] = False
    out["confirmation_due"] = False
    out["acceptance_condition_met"] = False
    out["stored_boundary"] = np.nan
    out["setup_direction"] = 0
    out["setup_bar_open"] = pd.Series(pd.NaT, index=frame.index, dtype="datetime64[ns, UTC]")
    out["decision_available_at"] = frame.index + pd.Timedelta(hours=1)
    out["confirmation_extension_atr"] = np.nan
    out["pending_result"] = "none"
    start = pd.Timestamp(decision_start) if decision_start is not None else None
    end = pd.Timestamp(decision_end) if decision_end is not None else None
    if any(x is not None and x.tzinfo is None for x in (start, end)):
        raise ValueError("Timezone-aware OOS boundaries required")
    if not frame.index.is_unique or not frame.index.is_monotonic_increasing:
        raise ValueError("Unique chronological hourly bars required")
    ready = out.atr.notna() & out.atr.gt(0) & out.channel_upper.notna() & out.channel_lower.notna()
    pending = None
    for stamp, bar in frame.iterrows():
        available = stamp + pd.Timedelta(hours=1)
        if (start is not None and available < start) or (end is not None and available >= end):
            pending = None
            continue
        label = out.regime.loc[stamp]
        known_highvol = bool(ready.loc[stamp] and pd.notna(label) and label == "chop_highvol")
        if pending is None:
            if not known_highvol:
                continue
            side = 1 if bar.Close > out.channel_upper.loc[stamp] else -1 if bar.Close < out.channel_lower.loc[stamp] else 0
            if side:
                boundary = float(out.channel_upper.loc[stamp] if side > 0 else out.channel_lower.loc[stamp])
                pending = (stamp, boundary, side)
                out.loc[stamp, ["pending_started", "stored_boundary", "setup_direction", "setup_bar_open", "pending_result"]] = [True, boundary, side, stamp, "pending_one_hour"]
            continue
        origin, boundary, side = pending
        pending = None
        out.loc[stamp, ["confirmation_due", "stored_boundary", "setup_direction", "setup_bar_open"]] = [True, boundary, side, origin]
        if stamp != origin + pd.Timedelta(hours=1):
            reason = "cancel_missing_next_hour"
        elif not known_highvol:
            reason = "cancel_confirmation_regime_or_readiness"
        elif side * (float(bar.Close) - boundary) <= 0:
            reason = "cancel_boundary_not_strictly_held"
        elif config["mode"] == "whole" and not (bar.Low > boundary if side > 0 else bar.High < boundary):
            reason = "cancel_whole_candle_not_strictly_held"
        else:
            extension = side * (float(bar.Close) - boundary) / float(out.atr.loc[stamp])
            out.loc[stamp, "confirmation_extension_atr"] = extension
            if cap is not None and extension > cap:
                reason = "cancel_extension_exceeds_cap"
            else:
                out.loc[stamp, "acceptance_condition_met"] = True
                reason = "accepted"
                if not out.entry_ok.loc[stamp]:
                    reason = "accepted_but_evidence_off"
                elif not out.room.loc[stamp]:
                    reason = "accepted_but_room_rejected"
                else:
                    out.loc[stamp, "signal"] = side
        out.loc[stamp, "pending_result"] = reason
    return out


def maker_model(tier):
    """Carry strategy-11 budgets, with no accidental spot-filter inheritance."""
    return replace(scenario_model("11", tier), rules=None)


def passive_quote(close, side, tick):
    if side not in {-1, 1} or not all(math.isfinite(v) and v > 0 for v in (close, tick)):
        raise ValueError("Positive price/tick and a valid side required")
    return quantize_step(close, tick, up=side < 0)


def conditional_maker_fill(quote, side, open_price, low, high, tier):
    """One already-eligible minute, conditional path only; never queue evidence."""
    if tier not in {"base", "stress"} or side not in {-1, 1}:
        raise ValueError("Unknown scenario or side")
    if not all(math.isfinite(v) and v > 0 for v in (quote, open_price, low, high)):
        raise ValueError("Finite positive OHLC required")
    if not low <= open_price <= high:
        raise ValueError("Invalid candle")
    buffer = .0001 if tier == "stress" else 0.
    return bool((open_price > quote and low < quote * (1 - buffer)) if side > 0
                else (open_price < quote and high > quote * (1 + buffer)))
