"""Class 10-N2 completed-hour first-escape clock; no market replay here.

Input rows are completed UTC hours, labelled at open. A decision row becomes
known at open+1h. Synthetic tests are mechanics evidence, never market evidence.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from strategies.w29_delayed_acceptance import build_features as w29_features
from strategies.w29_delayed_acceptance import decision_stream as w29_decisions

VARIANTS = ("A_event_time", "A_fixed_clock", "D_event_volume")
BUFFERS = (0., .05, .10, .15, .20)
G = 2


def setup_features(hourly, variant):
    """Freeze at 08:00 and consume the first *above* close even if invalid.

The reference displacement uses C[07]-C[previous day 16], exactly W29.
Only the clock differs for A_event_time. D's volume gate is at decision time.
"""
    if variant not in VARIANTS:
        raise ValueError("Unknown registered arm")
    f = w29_features(hourly)
    f["session_at"] = f.index.normalize() + pd.Timedelta(hours=8)
    f["session_open"] = np.nan
    f["first_above"] = False
    f["first_above_invalid"] = False
    f["escape_hour"] = np.nan
    if variant == "A_fixed_clock":
        # Do not change the inherited setup or its feature columns.
        f.loc[f.index.hour == 8, "session_open"] = f.loc[f.index.hour == 8, "Open"]
        f.loc[f.setup, "escape_hour"] = 8.
        return f
    f["setup"] = False
    # Each iteration touches only current or earlier rows; an incomplete day
    # is legitimate in prefix tests. Missing whole hours fail in w29_features.
    for j in np.flatnonzero(f.index.hour == 8):
        frozen = f.iloc[j]
        a0 = frozen.reference_atr
        if not (np.isfinite(a0) and a0 > 0 and np.isfinite(frozen.overnight_high)
                and np.isfinite(frozen.overnight_low) and frozen.displacement >= .50):
            continue
        for k in range(j, min(j + 4, len(f))):
            t = f.index[k]
            f.loc[t, ["reference_atr", "overnight_high", "overnight_low", "displacement",
                      "session_open"]] = [a0, frozen.overnight_high, frozen.overnight_low,
                                          frozen.displacement, frozen.Open]
            # The first close strictly above H consumes the day's opportunity,
            # regardless of body, preceding close, readiness or later prices.
            if f.Close.iloc[k] > frozen.overnight_high:
                valid = bool(f.ready.iloc[k] and (f.Close.iloc[k] - f.Open.iloc[k]) >= .25*a0
                             and f.Close.iloc[k] > f.Close.iloc[k-1])
                f.loc[t, "first_above"] = True
                f.loc[t, "first_above_invalid"] = not valid
                f.loc[t, "escape_hour"] = t.hour
                f.loc[t, "setup"] = valid
                break
    return f


def decision_stream(features, variant, buffer=.10, *, delay=G, acceptance=True):
    if variant not in VARIANTS:
        raise ValueError("Unknown registered arm")
    if delay not in (0, G):
        raise ValueError("G=2 only; G=0 is a named non-graduating ablation")
    # Reuse W29's acceptance, decision ATR, regime and lagged volume reference.
    mapped = "C_volume" if variant == "D_event_volume" else "A_delayed"
    out = w29_decisions(features, mapped, delay, buffer, acceptance=acceptance)
    out["session_at"] = features.session_at.shift(delay)
    if variant != "A_fixed_clock":
        out["session_open"] = features.session_open.shift(delay)
    out["escape_hour"] = features.escape_hour.shift(delay)
    return out


def require_oos_session(decisions, start, end):
    """A pre-fold session or pending escape cannot enter a reset fold."""
    out = decisions.copy()
    mask = out.session_at.ge(pd.Timestamp(start)) & out.session_at.lt(pd.Timestamp(end))
    out["candidate"] &= mask
    out["signal"] = out.signal.where(mask, 0)
    return out
