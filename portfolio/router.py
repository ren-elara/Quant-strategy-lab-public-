"""Causal PLAN09 target controller; no alpha or independent portfolio P&L.

Default policy is the exact original 06/07/08 registry. ``extended=True`` is
Task20's separately preregistered 11/16/21 extension (RESEARCH_LOG 2026-11-27).
Targets are executable at the supplied next-open time. This module does not
book fills: portfolio.accounting remains authoritative for separate sleeves,
net exchange fills and costs. Opposing sleeve risk is counted before netting.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math

import pandas as pd

from backtest.health import RouterHealthGate
from portfolio.small_account import SmallAccountModel, VenueRules, _utc, quantize_step

PRIORITY = ("06", "07", "08", "11", "16", "21")
REGIMES = ("trend_up", "trend_down", "chop_lowvol", "chop_highvol")


def ny_session(at):
    local = _utc(at).tz_convert("America/New_York")
    minute = local.hour*60 + local.minute
    return local.day_of_week < 5 and 570 <= minute < 960


def regime_weights(regime, at, *, extended=False):
    weights = dict.fromkeys(PRIORITY, 0.)
    if regime in ("trend_up", "trend_down"):
        weights.update({"06": .60, "08": .20})
    elif regime == "chop_lowvol":
        weights.update({"07": .40, "08": .20})
    elif regime == "chop_highvol":
        weights["08"] = .10
    if extended and regime in REGIMES:
        weights["11"] = .10 if regime == "chop_highvol" else 0.
        weights["16"] = .10 if ny_session(at) else 0.
        weights["21"] = .03
    return weights


@dataclass(frozen=True)
class Leg:
    symbol: str
    price: float
    ratio: float  # signed units of this instrument / sleeve unit
    rules: VenueRules
    asset: str = "BTC"

    def __post_init__(self):
        if not self.symbol or not math.isfinite(self.price) or self.price <= 0 or not math.isfinite(self.ratio) or self.ratio == 0:
            raise ValueError("Invalid sleeve leg")
        if self.rules.symbol != self.symbol:
            raise ValueError("Leg/filter symbol mismatch")


@dataclass(frozen=True)
class Intent:
    strategy: str
    legs: tuple[Leg, ...]
    stop_distance: float  # conservative per-sleeve-unit loss; never net opposing stops
    available_at: str
    expires_at: str
    direction: int = 1
    data_ready: bool = False  # includes real perp/funding/margin/venue support
    premium: bool = False
    close: bool = False
    stop_price: float | None = None
    target_price: float | None = None

    def __post_init__(self):
        if self.strategy not in PRIORITY:
            raise ValueError("Unknown child or recursive router")
        if (not self.legs or len({(l.rules.venue, l.symbol) for l in self.legs}) != len(self.legs) or
                self.direction not in (-1, 1) or not math.isfinite(self.stop_distance) or self.stop_distance <= 0 or
                _utc(self.expires_at) <= _utc(self.available_at)):
            raise ValueError("Invalid completed child intent")
        if len(self.legs) == 1 and (self.legs[0].ratio > 0) != (self.direction > 0):
            raise ValueError("Child direction must match signed leg")
        for value in (self.stop_price, self.target_price):
            if value is not None and (not math.isfinite(value) or value <= 0):
                raise ValueError("Invalid child stop/target")

    @property
    def unit_gross(self):
        return sum(abs(l.ratio)*l.price for l in self.legs)


@dataclass(frozen=True)
class Position:
    intent: Intent
    units: float
    # Remaining stop-risk per unit can only shrink after fill.
    stop_distance: float

    def __post_init__(self):
        if not math.isfinite(self.units) or self.units <= 0 or not 0 < self.stop_distance <= self.intent.stop_distance:
            raise ValueError("Invalid existing sleeve")


@dataclass
class Decision:
    targets: dict = field(default_factory=dict)
    net_orders: dict = field(default_factory=dict)
    reasons: dict = field(default_factory=dict)
    gross_notional: float = 0.
    open_stop_risk: float = 0.
    position_slots: int = 0
    halted: bool = False
    incident: str | None = None
    cash_weight: float = 1.
    cancel_entries: bool = False


class RegimeRouter:
    def __init__(self, *, extended=False, model=None, paper=False):
        self.extended, self.paper = extended, paper
        self.model = model or SmallAccountModel()
        self.health = {s: RouterHealthGate(24 if s == "07" else 6) for s in PRIORITY}
        self.halted = False
        self.high_water = self.day_equity = None
        self.day = self.last_at = None

    def decide(self, at, *, regime, regime_available_at, intents=(), positions=(), equity,
               account_at, minute_close_at, reconciled, health_records=None,
               sleeve_equities=None, portfolio_records=(), correlations=None,
               correlations_at=None):
        """Return next-open targets; caller reconciles actual fills before reuse.

        Missing/unknown correlations are one; supplied observations may only
        reduce that conservative bound if causal and <=1 day old. Existing
        positions use current marked leg prices supplied by the caller.
        """
        at = _utc(at)
        if self.last_at is not None and at < self.last_at:
            raise ValueError("Router clock cannot run backward")
        self.last_at = at
        health_records, sleeve_equities = health_records or {}, sleeve_equities or {}
        positions, intents = tuple(positions), tuple(intents)
        active = {p.intent.strategy: p for p in positions}
        requests = {i.strategy: i for i in intents}
        if len(active) != len(positions) or len(requests) != len(intents):
            raise ValueError("One position/intent per child required")
        incident = None
        if equity is None or not math.isfinite(equity) or equity <= 0:
            incident = "missing-or-invalid-account"
        else:
            self.high_water = max(self.high_water or equity, equity)
            if self.day != at.normalize():
                self.day, self.day_equity = at.normalize(), equity
            if equity <= self.day_equity*.98+1e-12 or equity <= self.high_water*.92+1e-12:
                self.halted = True
        for value, maximum, reason in ((account_at, pd.Timedelta("2min"), "missing-stale-account"),
                                       (minute_close_at, pd.Timedelta("2min"), "stale-market"),
                                       (regime_available_at, pd.Timedelta("1h")-pd.Timedelta("1ns"), "missing-stale-regime")):
            if value is None:
                incident = incident or reason
            else:
                age = at-_utc(value)
                if age < pd.Timedelta(0) or age > maximum:
                    incident = incident or reason
        if regime not in REGIMES:
            incident = incident or "missing-stale-regime"
        if not reconciled:
            incident = incident or "reconciliation-failed"
        weights = regime_weights(regime, at, extended=self.extended)
        result = Decision(halted=self.halted, incident=incident,
                          cash_weight=1-sum(weights.values()), cancel_entries=bool(incident or self.halted))
        portfolio_ids = set()
        for r in portfolio_records:
            exit_at, available = _utc(r["exit"]), _utc(r["available_at"])
            if available < exit_at:
                raise ValueError("Portfolio exit unavailable")
            if at.normalize()-pd.Timedelta(days=90) <= exit_at and available < at.normalize():
                portfolio_ids.add((r["strategy"], r["trade_id"]))
        evidence_ready = self.paper or len(portfolio_ids) >= 20
        # Cap slots using minimum notional among supplied instruments, not a
        # universal $5 assumption. Bundles consume their actual number of legs.
        all_legs = [l for i in (*requests.values(), *(p.intent for p in positions)) for l in i.legs]
        minimum = min((l.rules.minimum_order(l.price)[1] for l in all_legs), default=math.inf)
        slot_cap = min(5, math.floor(equity*.99/(minimum*(1+self.model.maker_fee_bps/10000)))) if incident != "missing-or-invalid-account" else 0
        live_rules_ok = lambda l: self.paper or l.rules.verified(at)
        fee_ok = (self.paper or (self.model.fee_verified_at is not None and
                  pd.Timedelta(0) <= at-_utc(self.model.fee_verified_at) <= pd.Timedelta("1D")))
        accepted = []
        # Process existing positions first to avoid unnecessary churn/reallocation.
        order = [s for s in PRIORITY if s in active] + [s for s in PRIORITY if s not in active]
        for s in order:
            old = active.get(s)
            # Existing child rules remain active even when no fresh entry signal.
            intent = requests.get(s) or (old.intent if old else None)
            if intent is None:
                continue
            reason = None
            if old and s in requests and ([(l.rules.venue, l.symbol, l.ratio) for l in intent.legs] !=
                                          [(l.rules.venue, l.symbol, l.ratio) for l in old.intent.legs] or intent.direction != old.intent.direction):
                reason = "no-same-open-reversal"
            report = self.health[s].evaluate(health_records.get(s, ()), at,
                                             sleeve_equity=sleeve_equities.get(s))
            if incident or self.halted:
                reason = incident or "portfolio-risk-latch"
            elif not evidence_ready:
                reason = "portfolio-evidence-floor"
            elif not report["healthy"]:
                reason = report["reason"]
            elif old and s not in sleeve_equities:
                reason = "missing-sleeve-equity"
            elif not intent.data_ready:
                reason = "missing-required-child-data"
            elif s == "08" and (len(intent.legs) != 1 or intent.legs[0].rules.venue != "perpetual"):
                reason = "requires-real-perpetual-child"
            elif not all(live_rules_ok(l) for l in intent.legs) or not fee_ok:
                reason = "unverified-current-rules-or-fees"
            elif not (_utc(intent.available_at) <= at < _utc(intent.expires_at)):
                reason = "unavailable-or-expired-intent"
            elif intent.close:
                reason = "child-close"
            elif not weights[s]:
                reason = "zero-regime-weight"
            elif s == "06" and regime != ("trend_up" if intent.direction > 0 else "trend_down"):
                reason = "direction-incompatible"
            elif s in ("08", "16") and regime == ("trend_down" if intent.direction > 0 else "trend_up"):
                reason = "direction-incompatible"
            elif s == "21" and not (intent.premium and len(intent.legs) == 2 and
                intent.legs[0].rules.venue == "spot" and intent.legs[0].ratio > 0 and
                intent.legs[1].rules.venue == "perpetual" and
                intent.legs[1].ratio == -intent.legs[0].ratio and
                intent.legs[1].asset == intent.legs[0].asset):
                reason = "basis-premium-two-leg-required"
            elif any(l.rules.venue == "spot" and l.ratio < 0 for l in intent.legs):
                reason = "spot-short-no-borrow"
            risk = old.stop_distance if old else intent.stop_distance
            units = 0.
            if reason is None:
                friction = sum(abs(l.ratio)*l.price for l in intent.legs)*self.model.round_trip_fraction
                if self.model.round_trip_fraction > .15 or friction/risk > .15+1e-12:
                    reason = "cost-stop-risk-ceiling"
                else:
                    budget = min(equity*weights[s], equity-result.gross_notional,
                                 equity*.99-result.gross_notional)
                    units = min(budget / (intent.unit_gross*(1+self.model.maker_fee_bps/10000)),
                                equity*.0025/risk, max(0., equity*.0075-result.open_stop_risk)/risk)
                    if old:
                        units = min(units, old.units)  # no pyramiding on larger caps
                    # Ratios must share an executable lot grid. Floor iteratively;
                    # if no common grid found, reject instead of rounding upward.
                    for _ in range(16):
                        rounded = min(quantize_step(units*abs(l.ratio), l.rules.quantity_step)/abs(l.ratio)
                                      for l in intent.legs)
                        if abs(rounded-units) < 1e-12:
                            break
                        units = rounded
                    if units <= 0 or any(abs(units*l.ratio) < l.rules.min_quantity or
                        abs(units*l.ratio)*l.price + 1e-10 < l.rules.min_notional or
                        abs(units*l.ratio) > l.rules.max_quantity or
                        abs(units*l.ratio)*l.price > l.rules.max_notional or
                        abs(quantize_step(units*abs(l.ratio), l.rules.quantity_step)-units*abs(l.ratio)) > 1e-10
                        for l in intent.legs):
                        reason = "minimum-order-exceeds-risk-or-cap"
                    elif result.position_slots+len(intent.legs) > slot_cap:
                        reason = "account-position-cap"
                    elif self._correlated_gross(accepted, intent, units, correlations, correlations_at, at) > equity*.60+1e-10:
                        reason = "correlation-cap"
            if reason is not None:
                units = 0.
                result.reasons[s] = reason
            # Preserve original targets and never widen price stops. Targets are
            # child-owned; a changed target cannot replace an existing target.
            stop = intent.stop_price
            target = intent.target_price
            if old:
                before = old.intent.stop_price
                if before is not None:
                    stop = before if stop is None else (max(before, stop) if intent.direction > 0 else min(before, stop))
                target = old.intent.target_price
            result.targets[s] = dict(units=units, stop_distance=risk, stop_price=stop, target_price=target)
            if units:
                accepted.append((intent, units))
                result.gross_notional += units*intent.unit_gross
                result.open_stop_risk += units*risk
                result.position_slots += len(intent.legs)
        # Actual exchange order deltas net only after gross risk/caps. Per-symbol
        # fees belong to actual fills, never charge opposing internal transfers.
        for intent, units in accepted:
            for leg in intent.legs:
                key = f"{leg.rules.venue}:{leg.symbol}"
                result.net_orders[key] = result.net_orders.get(key, 0.)+units*leg.ratio
        for pos in positions:
            for leg in pos.intent.legs:
                key = f"{leg.rules.venue}:{leg.symbol}"
                result.net_orders[key] = result.net_orders.get(key, 0.)-pos.units*leg.ratio
        result.net_orders = {s: q for s, q in result.net_orders.items() if abs(q) > 1e-12}
        result.cash_weight = 1-result.gross_notional/equity if equity and equity > 0 else 1.
        return result

    @staticmethod
    def _correlated_gross(accepted, candidate, units, correlations, published, at):
        valid = published is not None and pd.Timedelta(0) <= at-_utc(published) <= pd.Timedelta("1D")
        values = correlations if valid and correlations else {}
        if any(not math.isfinite(v) or not -1 <= v <= 1 for v in values.values()):
            raise ValueError("Finite bounded correlations required")
        gross = {}
        for intent, n in [*accepted, (candidate, units)]:
            for leg in intent.legs:
                gross[leg.asset] = gross.get(leg.asset, 0.)+abs(leg.ratio)*leg.price*n
        groups = []
        for asset in gross:
            group = {asset}
            while True:
                extra = {b for b in gross if any(b == a or abs(values.get(tuple(sorted((a, b))), 1.)) >= .8 for a in group)}
                if extra <= group:
                    break
                group |= extra
            groups.append(sum(gross[a] for a in group))
        return max(groups, default=0.)
