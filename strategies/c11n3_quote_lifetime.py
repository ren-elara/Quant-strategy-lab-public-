"""Causal class-11 intents and an unrepriced conditional maker quote lifecycle.

Quote observations are software/model evidence, not funded account trades.
There is intentionally no exchange client or spot/perpetual proxy adapter here.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import math

import numpy as np
import pandas as pd

from strategies.c11ec1_confirmation_cap import (
    build_intents as capped_intents,
    conditional_maker_fill,
    passive_quote,
)

MINUTE = pd.Timedelta(minutes=1)
TERMINAL = {"FILLED", "CANCELLED", "EXPIRED"}


def _minute(value):
    stamp = pd.Timestamp(value)
    if pd.isna(stamp) or stamp.tzinfo is None or stamp != stamp.floor("min"):
        raise ValueError("Timezone-aware minute boundary required")
    return stamp.tz_convert("UTC")


def build_intents(frame, config, **kwargs):
    """All TTL arms have exactly the parent's capped whole-candle intentions."""
    if config.get("mode") != "whole" or config.get("extension_cap_atr") != 1.:
        raise ValueError("Frozen whole-candle mode and one-ATR cap required")
    if type(config.get("ttl_minutes")) is not int or config["ttl_minutes"] not in {1, 2, 3}:
        raise ValueError("Only preregistered quote lifetimes are allowed")
    return capped_intents(frame, config, **kwargs)


@dataclass(frozen=True)
class Quote:
    available_at: pd.Timestamp
    side: int
    price: float
    ttl_minutes: int
    tier: str
    status: str = "PENDING"
    reason: str = "submitted"
    processed_minutes: int = 0
    last_minute: pd.Timestamp | None = None
    fill_minute: pd.Timestamp | None = None
    fill_available_at: pd.Timestamp | None = None
    state_available_at: pd.Timestamp | None = None

    @property
    def expires_at(self):
        return self.available_at + self.ttl_minutes * MINUTE


def submit_quote(available_at, side, confirmation_close, tick, ttl_minutes, tier):
    """Create one immutable quote; no prior-hour payload is read here."""
    available_at = _minute(available_at)
    if type(ttl_minutes) is not int or ttl_minutes not in {1, 2, 3}:
        raise ValueError("TTL must be one of the three frozen elapsed-minute lifetimes")
    if type(side) is not int or side not in {-1, 1} or tier not in {"base", "stress"}:
        raise ValueError("Valid side and cost tier required")
    quote = passive_quote(confirmation_close, side, tick)
    if quote <= 0:
        raise ValueError("Passive tick rounding cannot create a zero quote")
    return Quote(available_at, side, quote, ttl_minutes, tier, state_available_at=available_at)


def advance_quote(quote, minute_at, bar, *, eligible, fold_end=None):
    """Consume at most one completed minute, preserving all earlier decisions.

    Eligibility must be known at minute open. OHLC trade-through becomes known
    at minute close. Unknown future minutes cannot change a terminal outcome.
    """
    if quote.status in TERMINAL:
        return quote
    stamp = _minute(minute_at)
    if stamp < quote.available_at:
        raise ValueError("Cannot inspect a minute before quote submission")
    end = _minute(fold_end) if fold_end is not None else None
    if end is not None and stamp >= end:
        return replace(quote, status="CANCELLED", reason="fold_end", state_available_at=end)
    if stamp >= quote.expires_at:
        return replace(quote, status="EXPIRED", reason="ttl_expired", state_available_at=quote.expires_at)
    expected = quote.available_at + quote.processed_minutes * MINUTE
    if stamp != expected:
        return replace(quote, status="CANCELLED", reason="missing_or_out_of_order_execution_minute", state_available_at=stamp)
    if not isinstance(eligible, (bool, np.bool_)) or not bool(eligible):
        return replace(quote, status="CANCELLED", reason="eligibility_lost_or_unknown", state_available_at=stamp)

    values = {}
    for name in ("Open", "High", "Low", "Close"):
        try:
            values[name] = float(bar[name])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("A complete genuine minute OHLC observation is required") from exc
    if not all(math.isfinite(value) and value > 0 for value in values.values()):
        raise ValueError("Finite positive minute prices required")
    if not values["Low"] <= min(values["Open"], values["Close"]) <= max(values["Open"], values["Close"]) <= values["High"]:
        raise ValueError("Inconsistent minute OHLC")
    if quote.side * (values["Open"] - quote.price) <= 0:
        return replace(quote, status="CANCELLED", reason="marketable_or_gap_through_quote", state_available_at=stamp)

    changed = dict(processed_minutes=quote.processed_minutes + 1, last_minute=stamp,
                   state_available_at=stamp + MINUTE)
    if conditional_maker_fill(quote.price, quote.side, values["Open"], values["Low"], values["High"], quote.tier):
        return replace(quote, **changed, status="FILLED", reason="conditional_strict_trade_through",
                       fill_minute=stamp, fill_available_at=stamp + MINUTE)
    if changed["processed_minutes"] == quote.ttl_minutes:
        return replace(quote, **changed, status="EXPIRED", reason="ttl_expired")
    return replace(quote, **changed, reason="waiting_same_quote")
