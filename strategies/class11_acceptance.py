"""C11-N1 fixed one-hour acceptance intents; never an execution ledger.

The unchanged H11B builder supplies the control. Pending setups consume their
next hour even when rejected; that hour cannot renew or replace the setup.
Economic replay must enforce flat-at-setup and flat-at-confirmation separately
in each account. This module's conditional diagnostics have no account state.
"""
from dataclasses import asdict, replace

import numpy as np
import pandas as pd

from strategies.class11_range_escape_variants import (
    GRIDS, VARIANTS, Parameters, build_signal as original_build_signal,
)

B = VARIANTS["H11B_day24"]
ARMS = {
    "B_control": {"role": "primary_control", "mode": "immediate", "trailing": True},
    "B_accept1": {"role": "primary_treatment", "mode": "accept", "trailing": True},
    "D_delay1": {"role": "diagnostic", "mode": "delay", "trailing": True},
    "D_accept1_no_trailing": {"role": "diagnostic", "mode": "accept", "trailing": False},
}
ABLATIONS = ("no_confirmation", "no_trailing", "no_regime_departure", "no_time_limit")


def configurations():
    configs = []
    for arm, spec in ARMS.items():
        configs.append(dict(variant=arm, setting="primary", kind=(
            "primary" if spec["role"].startswith("primary_") else "diagnostic"),
            axis="primary", value=None, parameters=asdict(B), ablation=None, **spec))
        for axis, values in GRIDS["H11B_day24"].items():
            for value in values:
                if value == getattr(B, axis):
                    continue
                configs.append(dict(variant=arm, setting=f"{axis}_{value:g}",
                    kind="sensitivity", axis=axis, value=value,
                    parameters=asdict(replace(B, **{axis: value})), ablation=None, **spec))
    for ablation in ABLATIONS:
        configs.append(dict(variant="B_accept1", setting=ablation, kind="ablation",
            axis=ablation, value=None, parameters=asdict(B), ablation=ablation,
            **ARMS["B_accept1"]))
    return configs


def build_intents(frame, config, *, regime=None, diagnostics=None, health=None,
                  frequency=None, round_trip_cost=.003):
    """Completed-hour hypothetical intents; health defaults to unavailable.

    Only the acceptance test changes the primary treatment's entry schedule.
    Setup formation is independent of target room; room is checked at decision
    close and must be checked again by an eligible engine at the actual fill.
    """
    p = Parameters(**config["parameters"])
    out = original_build_signal(frame, p, regime=regime, diagnostics=diagnostics,
        health=health, frequency=frequency, round_trip_cost=round_trip_cost)
    control_columns = list(out.columns)
    mode = "immediate" if config["ablation"] == "no_confirmation" else config["mode"]
    n = len(frame)
    pending_start = np.zeros(n, dtype=bool)
    confirmation_due = np.zeros(n, dtype=bool)
    accepted = np.zeros(n, dtype=bool)
    stored_boundary = np.full(n, np.nan)
    setup_direction = np.zeros(n, dtype=int)
    setup_open = pd.Series(pd.NaT, index=frame.index, dtype="datetime64[ns, UTC]")
    reason = np.full(n, "none", dtype=object)
    original_impulse = out.signal.copy()
    if mode != "immediate":
        close = frame.Close.to_numpy()
        upper, lower = out.channel_upper.to_numpy(), out.channel_lower.to_numpy()
        ready = (out.atr.notna() & out.atr.gt(0) & out.channel_upper.notna()
                 & out.channel_lower.notna()).to_numpy()
        highvol = out.regime.eq("chop_highvol").fillna(False).to_numpy(dtype=bool)
        entry_ok, room = out.entry_ok.to_numpy(dtype=bool), out.room.to_numpy(dtype=bool)
        signals = np.zeros(n, dtype=int)
        pending = None
        for i, stamp in enumerate(frame.index):
            if pending is not None:
                origin, boundary, side = pending
                pending = None
                confirmation_due[i] = True
                stored_boundary[i], setup_direction[i] = boundary, side
                setup_open.iloc[i] = origin
                if stamp != origin + pd.Timedelta(hours=1):
                    reason[i] = "cancel_missing_next_hour"
                elif not (ready[i] and highvol[i]):
                    reason[i] = "cancel_confirmation_regime_or_readiness"
                elif mode == "accept" and not side * (close[i] - boundary) > 0:
                    reason[i] = "cancel_boundary_not_strictly_held"
                else:
                    accepted[i] = True
                    reason[i] = "accepted"
                    if not entry_ok[i]:
                        reason[i] = "accepted_but_evidence_off"
                    elif not room[i]:
                        reason[i] = "accepted_but_room_rejected"
                    else:
                        signals[i] = side
                # Consumed confirmation bars never seed or renew a pending setup.
                continue
            if ready[i] and highvol[i]:
                side = 1 if close[i] > upper[i] else (-1 if close[i] < lower[i] else 0)
                if side:
                    boundary = upper[i] if side > 0 else lower[i]
                    pending = (stamp, boundary, side)
                    pending_start[i] = True
                    stored_boundary[i], setup_direction[i] = boundary, side
                    setup_open.iloc[i] = stamp
                    reason[i] = "pending_one_hour"
        out["signal"] = signals
    if config["ablation"] == "no_regime_departure":
        # Entry still requires chop_highvol; unknown evidence remains off.
        known = (out.atr.notna() & out.atr.gt(0) & out.channel_upper.notna()
                 & out.channel_lower.notna() & out.regime.notna())
        h = pd.Series(health, index=frame.index).fillna(False).astype(bool)
        f = pd.Series(frequency, index=frame.index).fillna(False).astype(bool)
        out["eligible_long"] = out["eligible_short"] = known & h & f
    if config["ablation"] == "no_time_limit":
        out["max_hold_minutes"] = 1_000_000
    # Preserve the original B opposing-impulse exit, independently of delayed entries.
    out["original_b_impulse"] = original_impulse
    out["pending_started"] = pending_start
    out["confirmation_due"] = confirmation_due
    out["acceptance_condition_met"] = accepted
    out["stored_boundary"] = stored_boundary
    out["setup_direction"] = setup_direction
    out["setup_bar_open"] = setup_open
    out["decision_available_at"] = frame.index + pd.Timedelta(hours=1)
    out["pending_result"] = reason
    out.attrs["control_columns"] = control_columns
    return out
