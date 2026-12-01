"""Fixed second-minute cancellation on the inherited class-11 quote clock.

Conditional quote observations are implementation behavior, not funded trades.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import math

import numpy as np

from strategies.c11n3_quote_lifetime import (
    MINUTE, TERMINAL, Quote, _minute, advance_quote as parent_advance,
    build_intents as parent_intents, submit_quote as parent_submit,
)

ARMS = {'A_unchanged_ttl2': False, 'B_second_minute_drift': True}
FIXED_DRIFT_CAP_ATR = .5


def build_intents(frame, config, **kwargs):
    """The paired arms retain identical parent signal intent and availability."""
    if config.get('variant') not in ARMS or config.get('ttl_minutes') != 2:
        raise ValueError('Only the two preregistered two-minute arms are allowed')
    if config.get('drift_cap_atr') != FIXED_DRIFT_CAP_ATR:
        raise ValueError('The 0.5 ATR threshold is fixed, not a tunable axis')
    return parent_intents(frame, config, **kwargs)


@dataclass(frozen=True)
class DriftQuote:
    quote: Quote
    confirmation_atr: float
    arm: str


def submit_quote(available_at, side, confirmation_close, tick, confirmation_atr, arm, tier):
    if arm not in ARMS:
        raise ValueError('Unknown preregistered arm')
    if not math.isfinite(confirmation_atr) or confirmation_atr <= 0:
        raise ValueError('Finite positive completed-confirmation ATR required')
    quote = parent_submit(available_at, side, confirmation_close, tick, 2, tier)
    return DriftQuote(quote, float(confirmation_atr), arm)


def advance_quote(order, minute_at, bar, *, eligible, fold_end=None):
    """Cancel using the second Open before accessing that minute's H/L/C.

    Shared timestamp/eligibility checks run before the treatment predicate.
    Parent trade-through is observed at the minute close if the quote survives.
    """
    q = order.quote
    if q.status in TERMINAL:
        return order
    stamp = _minute(minute_at)
    end = _minute(fold_end) if fold_end is not None else None
    expected = q.available_at + q.processed_minutes*MINUTE
    # Parent preconditions require no bar payload, and retain its exact reasons.
    if (stamp < q.available_at or (end is not None and stamp >= end)
            or stamp >= q.expires_at or stamp != expected
            or not isinstance(eligible, (bool, np.bool_)) or not bool(eligible)):
        return replace(order, quote=parent_advance(q, stamp, None, eligible=eligible, fold_end=fold_end))
    if ARMS[order.arm] and q.processed_minutes == 1:
        try:
            opening = float(bar['Open'])
        except (KeyError, TypeError, ValueError):
            opening = math.nan
        if not math.isfinite(opening) or opening <= 0:
            return replace(order, quote=replace(q, status='CANCELLED', reason='unknown_second_minute_open',
                                               state_available_at=stamp))
        if q.side*(opening-q.price) > FIXED_DRIFT_CAP_ATR*order.confirmation_atr:
            return replace(order, quote=replace(q, status='CANCELLED', reason='second_minute_drift_exceeds_half_confirmation_atr',
                                               state_available_at=stamp))
    return replace(order, quote=parent_advance(q,stamp,bar,eligible=eligible,fold_end=fold_end))
