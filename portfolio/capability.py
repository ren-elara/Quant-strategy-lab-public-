"""Validated strategy capability cards used by signal and auto modes.

Cards describe operational limits. They do not establish research graduation.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Mapping

import yaml

REGIMES = frozenset({"trend_up", "trend_down", "chop_lowvol", "chop_highvol"})
MAX_CAPACITY_USD = 100_000.
CARD_FIELDS = frozenset({"min_balance", "regime", "expected_trades_per_month",
                         "capacity_ceiling", "cost_sensitivity"})


def _positive(name, value, *, high=None, allow_zero=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    lower_bad = value < 0 if allow_zero else value <= 0
    if lower_bad or (high is not None and value > high):
        raise ValueError(f"{name} out of range")
    return float(value)


@dataclass(frozen=True)
class CapabilityCard:
    min_balance: float
    regime: tuple[str, ...]
    expected_trades_per_month: float
    capacity_ceiling: float
    cost_sensitivity: float | str

    def __post_init__(self):
        _positive("min_balance", self.min_balance)
        _positive("expected_trades_per_month", self.expected_trades_per_month, allow_zero=True)
        _positive("capacity_ceiling", self.capacity_ceiling, high=MAX_CAPACITY_USD)
        if (not isinstance(self.regime, tuple) or not self.regime or
                any(not isinstance(r, str) or r not in REGIMES for r in self.regime) or
                len(set(self.regime)) != len(self.regime)):
            raise ValueError("regime must be a nonempty list of distinct supported regimes")
        sensitivity = self.cost_sensitivity
        if isinstance(sensitivity, bool):
            raise ValueError("cost_sensitivity must be a nonnegative PF gap or a known label")
        if isinstance(sensitivity, (int, float)):
            _positive("cost_sensitivity", sensitivity, allow_zero=True)
        elif not isinstance(sensitivity, str) or sensitivity.lower() not in (
                "low", "moderate", "high", "unknown"):
            raise ValueError("cost_sensitivity must be a nonnegative PF gap or low/moderate/high/unknown")

    @classmethod
    def from_mapping(cls, values):
        if not isinstance(values, Mapping) or set(values) != CARD_FIELDS:
            raise ValueError(f"Capability card fields must be exactly {sorted(CARD_FIELDS)}")
        regimes = values["regime"]
        if isinstance(regimes, str):
            regimes = (regimes,)
        elif isinstance(regimes, list):
            regimes = tuple(regimes)
        else:
            raise ValueError("regime must be a regime name or list of regime names")
        return cls(values["min_balance"], regimes, values["expected_trades_per_month"],
                   values["capacity_ceiling"], values["cost_sensitivity"])


def load_capability_cards(source):
    """Load ``schema_version: 1`` cards from YAML or an already parsed mapping."""
    if isinstance(source, (str, Path)):
        try:
            payload = yaml.safe_load(Path(source).expanduser().read_text(encoding="utf-8"))
        except (OSError, UnicodeError, yaml.YAMLError) as exc:
            raise ValueError(f"Cannot load capability cards: {exc}") from exc
    else:
        payload = source
    if (not isinstance(payload, Mapping) or set(payload) != {"schema_version", "strategies"}
            or type(payload.get("schema_version")) is not int or payload.get("schema_version") != 1):
        raise ValueError("Capability cards require schema_version: 1 and a strategies mapping")
    strategies = payload["strategies"]
    if not isinstance(strategies, Mapping):
        raise ValueError("Capability strategies must be a mapping")
    cards = {}
    for strategy, values in strategies.items():
        if not isinstance(strategy, str) or not strategy.strip():
            raise ValueError("Capability strategy ids must be nonempty strings")
        if strategy in cards:
            raise ValueError(f"Duplicate capability card: {strategy}")
        cards[strategy] = CapabilityCard.from_mapping(values)
    return cards


def normalize_capability_cards(cards=None):
    """Accept validated card objects or the strategy subsection of a YAML file."""
    if cards is None:
        return {}
    if not isinstance(cards, Mapping):
        raise ValueError("Capability cards must be a strategy mapping")
    if all(isinstance(card, CapabilityCard) for card in cards.values()):
        return dict(cards)
    if set(cards) == {"schema_version", "strategies"}:
        return load_capability_cards(cards)
    return load_capability_cards({"schema_version": 1, "strategies": cards})


def check_capability(strategy, cards, *, balance, regime, size_usd):
    """Return a stable pass/fail result; missing or invalid card data fails closed."""
    reasons = []
    try:
        card = (cards or {}).get(strategy)
    except TypeError:
        card = None
    if not isinstance(card, CapabilityCard):
        reasons.append("missing-capability-card")
        return {"passed": False, "status": "FAIL", "reasons": reasons}
    try:
        balance = _positive("balance", balance)
        size_usd = _positive("size_usd", size_usd, allow_zero=True)
    except ValueError:
        reasons.append("invalid-balance-or-size")
        return {"passed": False, "status": "FAIL", "reasons": reasons,
                "min_balance": card.min_balance, "capacity_ceiling": card.capacity_ceiling}
    if balance < card.min_balance:
        reasons.append("below-minimum-balance")
    if regime not in card.regime:
        reasons.append("unsupported-regime")
    if size_usd > card.capacity_ceiling + 1e-9:
        reasons.append("capacity-ceiling-exceeded")
    return {"passed": not reasons, "status": "PASS" if not reasons else "FAIL",
            "reasons": reasons, "min_balance": card.min_balance,
            "capacity_ceiling": card.capacity_ceiling}
