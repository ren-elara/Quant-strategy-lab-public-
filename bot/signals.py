"""Paper-cycle signal records derived from the existing strategy signal engine."""
from __future__ import annotations

from collections.abc import Mapping
import math

import pandas as pd

from portfolio.capability import CapabilityCard, check_capability, normalize_capability_cards

DECISION_MINUTES = {"06": 60, "07": 15, "08": 60}
REGIME_GATES = {
    "06": {1: {"trend_up"}, -1: {"trend_down"}},
    "07": {1: {"chop_lowvol"}, -1: {"chop_lowvol"}},
    "08": {1: {"trend_up", "chop_lowvol", "chop_highvol"},
          -1: {"trend_down", "chop_lowvol", "chop_highvol"}},
}
RISK_FRACTION = .01
MAX_SIGNAL_NOTIONAL_USD = 100_000.


def _utc(value):
    stamp = pd.Timestamp(value)
    if pd.isna(stamp) or stamp.tzinfo is None:
        raise ValueError("Signal timestamps must be timezone-aware")
    return stamp.tz_convert("UTC")


def _finite_positive(value):
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) and result > 0 else None


def _entry_price(strategy, decision_at, row, price_frames):
    if "Close" in row.index:
        value = _finite_positive(row["Close"])
        if value is not None:
            return value
    source = (price_frames or {}).get(strategy)
    if source is None:
        return None
    if isinstance(source, Mapping):
        source = source.get("Close")
    try:
        return _finite_positive(source.loc[decision_at, "Close"] if hasattr(source, "columns")
                                else source.loc[decision_at])
    except (KeyError, TypeError, AttributeError):
        return None


def evaluate_signals(signal_frames, *, timestamp, decision_minutes=None, balance_usd=100_000.,
                     capability_cards=None, price_frames=None):
    """Turn current strategy entry impulses into structured, capability-checked records.

    ``signal_frames`` are the output of the existing plugins. Each strategy must
    have a nonzero entry impulse, a true direction-specific eligibility flag,
    and a compatible shared regime. Only an impulse still within its decision
    interval is considered current. Stop risk uses the plugin's ``stop_distance``.
    """
    now = _utc(timestamp)
    balance = _finite_positive(balance_usd)
    if balance is None:
        raise ValueError("balance_usd must be finite and positive")
    cards = normalize_capability_cards(capability_cards)
    durations = {**DECISION_MINUTES, **(decision_minutes or {})}
    records = []
    for strategy, frame in signal_frames.items():
        if strategy not in REGIME_GATES or frame is None or frame.empty:
            continue
        if strategy not in durations:
            continue
        duration_minutes = durations[strategy]
        if type(duration_minutes) is not int or duration_minutes <= 0:
            continue
        row = frame.iloc[-1]
        raw_direction = row.get("signal", 0)
        if isinstance(raw_direction, bool):
            continue
        try:
            numeric_direction = float(raw_direction)
        except (TypeError, ValueError):
            continue
        if not math.isfinite(numeric_direction) or numeric_direction not in (-1., 1.):
            continue
        direction = int(numeric_direction)
        decision_at = _utc(frame.index[-1])
        available_at = decision_at + pd.Timedelta(minutes=duration_minutes)
        if available_at > now or now >= available_at + pd.Timedelta(minutes=duration_minutes):
            continue
        regime = row.get("regime")
        if pd.isna(regime):
            continue
        regime = str(regime)
        side = "long" if direction > 0 else "short"
        eligible = row.get(f"eligible_{side}", False)
        if pd.isna(eligible) or not bool(eligible):
            continue
        if regime not in REGIME_GATES[strategy][direction]:
            continue
        stop_distance = _finite_positive(row.get("stop_distance"))
        price = _entry_price(strategy, decision_at, row, price_frames)
        if stop_distance is None or price is None:
            continue
        risk_budget = balance * RISK_FRACTION
        quantity = risk_budget / stop_distance
        notional = min(balance, MAX_SIGNAL_NOTIONAL_USD, quantity * price)
        card = cards.get(strategy)
        if isinstance(card, CapabilityCard):
            notional = min(notional, card.capacity_ceiling)
        quantity = notional / price
        invalidation = price - direction * stop_distance
        if invalidation <= 0:
            continue
        capability_check = check_capability(strategy, cards, balance=balance,
                                             regime=regime, size_usd=notional)
        records.append({
            "signal_id": f"{strategy}:{decision_at.isoformat()}:{direction}",
            "strategy": strategy,
            "direction": side,
            "direction_code": direction,
            "regime": regime,
            "configured_balance_usd": balance,
            "suggested_size_usd": notional,
            "suggested_quantity": quantity,
            "reference_price": price,
            "invalidation_level": invalidation,
            "stop_distance": stop_distance,
            "capability_card_check": capability_check,
            "decision_available_at": available_at.isoformat(),
            "timestamp": now.isoformat(),
        })
    return records
