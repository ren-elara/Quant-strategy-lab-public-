"""Minimum-order, collateral and friction gates, independent of alpha.

Verification attempted 2026-11-27: all official hosts failed DNS. DO NOT label
CONDITIONAL_SPOT or fee examples current exchange facts. Official sources:
https://api.binance.com/api/v3/exchangeInfo?symbol=BTCUSDT
https://fapi.binance.com/fapi/v1/exchangeInfo
https://www.binance.com/en/fee/trading
https://developers.binance.com/docs/binance-spot-api-docs/filters

User's indicative 5–6 USDT spot / ~5 perp minimums are not universal symbol
rules. LOT_SIZE/minQty can dominate MIN_NOTIONAL, particularly on BTC perps.
VIP0 examples 10*(1-.25)=7.5 bps spot, 2*(1-.10)=1.8 bps perp are UNVERIFIED
conditional discounts, not account commission quotes. No perp default exists.
Research assumptions and thresholds frozen in RESEARCH_LOG Task20, 2026-11-27.
"""
from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR
import math

import pandas as pd

VERIFICATION_DATE = "2026-11-27"
VERIFICATION_STATUS = "unverified: official hosts failed DNS on 2026-11-27"
SOURCE_URLS = (
    "https://api.binance.com/api/v3/exchangeInfo?symbol=BTCUSDT",
    "https://fapi.binance.com/fapi/v1/exchangeInfo",
    "https://www.binance.com/en/fee/trading",
    "https://developers.binance.com/docs/binance-spot-api-docs/filters",
)
STRATEGY_CAPS = {"06": .60, "07": .40, "08": .20, "11": .10, "16": .10, "21": .03}
CROSS_ASSET_CAP = .20


def positive(value):
    return not isinstance(value, bool) and math.isfinite(float(value)) and float(value) > 0


def quantize_step(value, step, *, up=False):
    return float((Decimal(str(value)) / Decimal(str(step))).to_integral_value(
        rounding=ROUND_CEILING if up else ROUND_FLOOR) * Decimal(str(step)))


@dataclass(frozen=True)
class VenueRules:
    venue: str
    symbol: str
    min_notional: float
    min_quantity: float
    quantity_step: float
    tick_size: float
    max_quantity: float = math.inf
    max_notional: float = math.inf
    verified_at: str | None = None
    source: str = "explicit research assumption; not exchange verified"

    def __post_init__(self):
        if self.venue not in ("spot", "perpetual") or not self.symbol:
            raise ValueError("Require venue and symbol")
        if not all(positive(v) for v in (self.min_notional, self.min_quantity,
                                         self.quantity_step, self.tick_size)):
            raise ValueError("Positive exchange filters required")
        if (math.isnan(self.max_quantity) or self.max_quantity < self.min_quantity or
                math.isnan(self.max_notional) or self.max_notional < self.min_notional):
            raise ValueError("Invalid exchange maxima")
        if self.verified_at is not None:
            _utc(self.verified_at)

    @classmethod
    def from_exchange_info(cls, payload, symbol, venue, *, retrieved_at, source):
        """Parse actual limit-order filters; missing/disabled essentials fail closed.

        Retrieved_at must be the receipt time of an authentic response, not a
        backdated label added to an assumption. Retain raw response separately.
        """
        matches = [s for s in payload.get("symbols", []) if s.get("symbol") == symbol]
        if len(matches) != 1 or matches[0].get("status") != "TRADING":
            raise ValueError("Unique trading symbol required")
        f = {v["filterType"]: v for v in matches[0]["filters"]}
        try:
            lot, price = f["LOT_SIZE"], f["PRICE_FILTER"]
            notionals = [float(v.get("minNotional", v.get("notional", 0)))
                         for k, v in f.items() if k in ("NOTIONAL", "MIN_NOTIONAL")]
            return cls(venue, symbol, max(notionals), float(lot["minQty"]),
                       float(lot["stepSize"]), float(price["tickSize"]),
                       float(lot["maxQty"]), float(f.get("NOTIONAL", {}).get("maxNotional", math.inf)),
                       _utc(retrieved_at).isoformat(), source)
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("Missing/invalid limit-order exchange filters") from exc

    def minimum_order(self, price):
        if not positive(price):
            raise ValueError("Positive price required")
        qty = quantize_step(max(self.min_quantity, self.min_notional / price), self.quantity_step, up=True)
        return qty, qty * price

    def verified(self, at, max_age="1D"):
        if self.verified_at is None:
            return False
        age = _utc(at) - _utc(self.verified_at)
        return pd.Timedelta(0) <= age <= pd.Timedelta(max_age)


def _utc(value):
    t = pd.Timestamp(value)
    if pd.isna(t) or t.tzinfo is None:
        raise ValueError("Timezone-aware timestamp required")
    return t.tz_convert("UTC")


# Conservative scenario from the user's notional range, NOT fetched symbol data.
CONDITIONAL_SPOT = VenueRules("spot", "BTCUSDT", 6., .00001, .00001, .01)


@dataclass(frozen=True)
class Feasibility:
    feasible: bool
    reason: str
    quantity: float = 0.
    notional: float = 0.
    expected_cost_usd: float = 0.
    cost_position_pct: float = 0.
    cost_stop_risk_pct: float = 0.
    conditional: bool = True


@dataclass(frozen=True)
class SmallAccountModel:
    rules: VenueRules | None = CONDITIONAL_SPOT
    maker_fee_bps: float = 7.5
    exit_fee_bps: float = 7.5
    exit_slippage_bps: float = 5.
    max_cost_fraction: float = .15
    risk_fraction: float = .0025
    notional_cap: float = .60
    reserve_fraction: float = .01
    maker_only: bool = True
    fee_verified_at: str | None = None

    def __post_init__(self):
        if not self.maker_only:
            raise ValueError("Small account entries must be post-only maker")
        if not all(math.isfinite(x) and x >= 0 for x in
                   (self.maker_fee_bps, self.exit_fee_bps, self.exit_slippage_bps)):
            raise ValueError("Finite nonnegative friction required")
        if max(self.maker_fee_bps, self.exit_fee_bps, self.exit_slippage_bps) >= 10000:
            raise ValueError("Friction must be below 100% per fill")
        if not all(0 < x <= 1 for x in (self.max_cost_fraction, self.risk_fraction, self.notional_cap)):
            raise ValueError("Invalid risk/cost/capital bounds")
        if not 0 <= self.reserve_fraction < 1:
            raise ValueError("Invalid reserve")
        if self.fee_verified_at is not None:
            _utc(self.fee_verified_at)
        if self.round_trip_fraction > self.max_cost_fraction:
            raise ValueError("Expected round-trip cost exceeds position-cost ceiling")

    @property
    def round_trip_fraction(self):
        return (self.maker_fee_bps + self.exit_fee_bps + self.exit_slippage_bps) / 10000

    def quote(self, prior_close, direction):
        if self.rules is None:
            return None
        return quantize_step(prior_close, self.rules.tick_size, up=direction < 0)

    def maker_fill(self, quote, direction, open_price, low, high):
        """One-minute TTL; passive at open AND strict trade-through, no touch fills."""
        return (quote is not None and positive(quote) and
                ((open_price > quote and low < quote) if direction > 0 else
                 (open_price < quote and high > quote)))

    def size(self, equity, price, stop_distance, *, direction=1, at=None,
             available_cash=None, research=False):
        if self.rules is None:
            return Feasibility(False, "missing-symbol-filters")
        if not all(positive(v) for v in (equity, price, stop_distance)) or direction not in (-1, 1):
            return Feasibility(False, "invalid-account-or-risk")
        if self.rules.venue == "spot" and direction < 0:
            return Feasibility(False, "spot-short-no-borrow")
        # Perpetual fee discounts are not a substitute for margin/funding accounting.
        if self.rules.venue == "perpetual":
            return Feasibility(False, "requires-perpetual-accounting")
        verified = (at is not None and self.rules.verified(at) and self.fee_verified_at is not None
                    and pd.Timedelta(0) <= _utc(at) - _utc(self.fee_verified_at) <= pd.Timedelta("1D"))
        if not research and not verified:
            return Feasibility(False, "unverified-current-rules-or-fees")
        if direction > 0 and stop_distance >= price:
            return Feasibility(False, "invalid-stop-price")
        ratio = self.round_trip_fraction * price / stop_distance
        if ratio > self.max_cost_fraction + 1e-12:
            return Feasibility(False, "cost-stop-risk-ceiling", cost_position_pct=100*self.round_trip_fraction,
                               cost_stop_risk_pct=100*ratio, conditional=not verified)
        cash = equity if available_cash is None else available_cash
        if not math.isfinite(cash) or cash < 0:
            return Feasibility(False, "invalid-cash")
        units = min(equity * self.risk_fraction / stop_distance,
                    min(cash, equity*(1-self.reserve_fraction), equity*self.notional_cap) /
                    (price * (1+self.maker_fee_bps/10000)), self.rules.max_quantity,
                    self.rules.max_notional / price)
        units = quantize_step(units, self.rules.quantity_step)
        notional = units * price
        if units < self.rules.min_quantity or notional + 1e-10 < self.rules.min_notional:
            return Feasibility(False, "minimum-order-exceeds-risk-or-cap", cost_position_pct=100*self.round_trip_fraction,
                               cost_stop_risk_pct=100*ratio, conditional=not verified)
        stop_fill = (price-stop_distance)*(1-self.exit_slippage_bps/10000)
        if not self.exit_valid(units, stop_fill):
            return Feasibility(False, "minimum-exit-dust-at-stop", cost_position_pct=100*self.round_trip_fraction,
                               cost_stop_risk_pct=100*ratio, conditional=not verified)
        return Feasibility(True, "conditional-research" if not verified else "feasible", units, notional,
                           notional*self.round_trip_fraction, 100*self.round_trip_fraction, 100*ratio, not verified)

    def exit_valid(self, quantity, fill_price):
        r = self.rules
        return (r is not None and positive(fill_price) and
                r.min_quantity <= abs(quantity) <= r.max_quantity and
                r.min_notional-1e-10 <= abs(quantity)*fill_price <= r.max_notional and
                abs(quantize_step(abs(quantity), r.quantity_step)-abs(quantity)) < 1e-10)

    def position_cap(self, equity, price, hard_cap=5):
        if self.rules is None or not positive(equity):
            return 0
        _, minimum = self.rules.minimum_order(price)
        return max(0, min(hard_cap, math.floor(equity*(1-self.reserve_fraction) /
                                             (minimum*(1+self.maker_fee_bps/10000)))))


def scenario_model(strategy, scenario):
    if strategy not in STRATEGY_CAPS or scenario not in ("base", "stress"):
        raise ValueError("Unknown frozen strategy/scenario")
    return SmallAccountModel(notional_cap=STRATEGY_CAPS[strategy], **(
        {} if scenario == "base" else dict(maker_fee_bps=10., exit_fee_bps=10., exit_slippage_bps=10.)))


def cross_asset_scenario_model(scenario, symbol):
    """Conditional $1k BTC/PAXG spot research model; never live verified.

    PAXG's assumed lot and price filters are explicit research placeholders.
    They must not be represented as current Binance exchange rules.
    """
    if scenario not in ("base", "stress"):
        raise ValueError("Unknown cross-asset cost scenario")
    if symbol == "BTC-USDT":
        rules = CONDITIONAL_SPOT
    elif symbol == "PAXG-USDT":
        rules = VenueRules("spot", "PAXGUSDT", 6., .001, .001, .01,
                           source="conditional Swarm3 research assumption; unverified")
    else:
        raise ValueError("Cross-asset research supports BTC-USDT or PAXG-USDT only")
    bps = 10. if scenario == "base" else 20.
    return SmallAccountModel(rules=rules, maker_fee_bps=bps, exit_fee_bps=bps,
                             exit_slippage_bps=bps, risk_fraction=.0025,
                             notional_cap=CROSS_ASSET_CAP, reserve_fraction=.01,
                             max_cost_fraction=.15)


def cross_asset_feasibility(account=1000.):
    """Fixed pre-replay sizing illustration using SmallAccountModel.size."""
    from dataclasses import asdict
    cases = (("BTC-USDT", 100000.), ("PAXG-USDT", 2500.))
    rows = []
    for symbol, price in cases:
        for scenario in ("base", "stress"):
            model = cross_asset_scenario_model(scenario, symbol)
            verdict = model.size(account, price, price * .05, research=True)
            rows.append({"symbol": symbol, "account_usd": account,
                         "scenario": scenario, "reference_price": price,
                         "stop_fraction": .05, "live_feasible": False,
                         **asdict(verdict)})
    return rows


def feasibility_table(accounts=(10., 100., 1000.), price=100000., stop_fraction=.02):
    """Illustration at fixed price/stop, never use OOS statistics to pick these."""
    from dataclasses import asdict
    rows = []
    for strategy in ("06", "07", "11", "16", "21"):
        for account in accounts:
            for scenario in ("base", "stress"):
                model = scenario_model(strategy, scenario)
                verdict = model.size(account, price, price*stop_fraction, research=True)
                if strategy == "21":
                    verdict = Feasibility(False, "two-leg-perp-filters-accounting-required")
                rows.append(dict(strategy=strategy, account_usd=account, scenario=scenario,
                                 price_assumption=price, stop_fraction_assumption=stop_fraction,
                                 physical_position_cap=model.position_cap(account, price),
                                 venue_verification=VERIFICATION_STATUS, live_feasible=False,
                                 **asdict(verdict)))
    return rows


# Swarm slot 5 assumptions, deliberately separate from BTC single-leg policy.
# These filters and commissions were preregistered; they are not venue quotes.
CONDITIONAL_PAXG_SPOT = VenueRules("spot", "PAXGUSDT", 6., .001, .001, .01)
CONDITIONAL_PAXG_PERP = VenueRules("perpetual", "PAXGUSDT", 5., .001, .001, .01)


@dataclass(frozen=True)
class CarryPairFeasibility:
    feasible: bool
    reason: str
    quantity: float = 0.
    notional: float = 0.
    expected_cost_usd: float = 0.
    cost_position_pct: float = 0.
    cost_stop_risk_pct: float = 0.
    conditional: bool = True
    spot_notional: float = 0.
    perp_notional: float = 0.
    entry_fees_usd: float = 0.
    expected_borrow_usd: float = 0.
    stop_risk_usd: float = 0.
    reserved_cash_usd: float = 0.


@dataclass(frozen=True)
class CarryPairModel:
    """Equal-PAXG-unit pair gates; never grants leverage or short-proceeds cash.

    Direction +1 means long spot / short perpetual, financed at 50% of the
    spot reference notional. Direction -1 borrows all short PAXG units. The
    forecast borrow reserve is a 72-hour assumption; replay must still book
    actual elapsed quote interest or conservative token High-based interest.
    Sizing's 5% distances are risk illustrations, not simulated stop fills.
    """
    spot_rules: VenueRules | None = CONDITIONAL_PAXG_SPOT
    perp_rules: VenueRules | None = CONDITIONAL_PAXG_PERP
    spot_taker_fee_bps: float = 10.
    perp_taker_fee_bps: float = 5.
    slippage_bps: float = 2.
    borrow_apr: float = .10
    spot_maker_fee_bps: float = 8.
    perp_maker_fee_bps: float = 2.
    notional_cap: float = .03
    reserve_fraction: float = .01
    risk_fraction: float = .01
    stop_fraction: float = .05
    max_cost_fraction: float = .15
    fee_verified_at: str | None = None

    def __post_init__(self):
        for value in (self.spot_taker_fee_bps, self.perp_taker_fee_bps,
                      self.slippage_bps, self.spot_maker_fee_bps,
                      self.perp_maker_fee_bps):
            if not math.isfinite(value) or not 0 <= value < 10000:
                raise ValueError("Finite nonnegative fees/slippage below 100% required")
        if not math.isfinite(self.borrow_apr) or self.borrow_apr < 0:
            raise ValueError("Finite nonnegative borrow APR required")
        if not all(math.isfinite(v) and 0 < v <= 1 for v in
                   (self.notional_cap, self.risk_fraction,
                    self.stop_fraction, self.max_cost_fraction)):
            raise ValueError("Invalid pair risk/cost/capital bounds")
        if not math.isfinite(self.reserve_fraction) or not 0 <= self.reserve_fraction < 1:
            raise ValueError("Invalid pair cash reserve")
        for rules, venue in ((self.spot_rules, "spot"), (self.perp_rules, "perpetual")):
            if rules is not None and (rules.symbol != "PAXGUSDT" or rules.venue != venue):
                raise ValueError("Pair rules must identify the explicit PAXG venue")
        if self.fee_verified_at is not None:
            _utc(self.fee_verified_at)

    @property
    def round_trip_one_leg_fraction(self):
        """Fee/slippage hurdle per one-leg reference, excluding borrow."""
        return (2 * (self.spot_taker_fee_bps + self.perp_taker_fee_bps)
                + 4 * self.slippage_bps) / 10000

    def forecast_borrow_fraction(self, direction, hours=72):
        if direction not in (-1, 1) or not math.isfinite(hours) or hours < 0:
            raise ValueError("Pair direction and nonnegative finite hours required")
        return self.borrow_apr * (.5 if direction == 1 else 1.) * hours / (365 * 24)

    def _verified(self, at):
        if (at is None or self.spot_rules is None or self.perp_rules is None
                or self.fee_verified_at is None):
            return False
        age = _utc(at) - _utc(self.fee_verified_at)
        return (self.spot_rules.verified(at) and self.perp_rules.verified(at)
                and pd.Timedelta(0) <= age <= pd.Timedelta("1D"))

    @staticmethod
    def _order_valid(rules, quantity, price):
        return (positive(price) and rules.min_quantity <= quantity <= rules.max_quantity
                and rules.min_notional - 1e-10 <= quantity * price <= rules.max_notional
                and abs(quantize_step(quantity, rules.quantity_step) - quantity) < 1e-10)

    def size(self, equity, spot, perp, *, direction=1, at=None,
             research=False, borrow_available=None):
        """Return a conditional research quote or reject both legs atomically.

        ``spot`` and ``perp`` are already adverse actual entry fill prices;
        callers must apply the frozen slip once before requesting a size.
        ``borrow_available=None`` is the preregistered research assumption,
        never proof of live lending access. An explicitly unavailable loan
        rejects research too. No minimum is met by rounding size upwards.
        """
        if self.spot_rules is None or self.perp_rules is None:
            return CarryPairFeasibility(False, "missing-pair-symbol-filters")
        if (not all(positive(v) for v in (equity, spot, perp))
                or direction not in (-1, 1)):
            return CarryPairFeasibility(False, "invalid-pair-account-or-prices")
        if self.spot_rules.quantity_step != self.perp_rules.quantity_step:
            return CarryPairFeasibility(False, "incompatible-pair-quantity-steps")
        verified = self._verified(at)
        if not research and not verified:
            return CarryPairFeasibility(False, "unverified-current-pair-rules-or-fees")
        if borrow_available is False or (not research and borrow_available is not True):
            return CarryPairFeasibility(False, "pair-borrow-unavailable")

        slip = self.slippage_bps / 10000
        spot_fill, perp_fill = spot, perp
        gross_per_unit = spot_fill + perp_fill
        entry_fee_per_unit = (spot_fill * self.spot_taker_fee_bps
                              + perp_fill * self.perp_taker_fee_bps) / 10000
        borrow_per_unit = spot * self.forecast_borrow_fraction(direction)
        # Reserve both transactions' fees at entry fill notionals and both
        # adverse entry/exit slips. Real exit fees remain replay accounting.
        friction_per_unit = (2 * entry_fee_per_unit + 2 * (spot + perp) * slip)
        cost_per_unit = friction_per_unit + borrow_per_unit
        stop_per_unit = self.stop_fraction * gross_per_unit
        position_pct = 100 * cost_per_unit / gross_per_unit
        stop_pct = 100 * cost_per_unit / stop_per_unit
        if cost_per_unit > self.max_cost_fraction * gross_per_unit + 1e-12:
            return CarryPairFeasibility(False, "pair-cost-position-ceiling",
                cost_position_pct=position_pct, cost_stop_risk_pct=stop_pct)
        if cost_per_unit > self.max_cost_fraction * stop_per_unit + 1e-12:
            return CarryPairFeasibility(False, "pair-cost-stop-risk-ceiling",
                cost_position_pct=position_pct, cost_stop_risk_pct=stop_pct)

        # Full spot and full perp collateral are independently reserved.
        # Neither quote financing nor segregated short proceeds expands size.
        quantity = min(
            equity * self.notional_cap / (gross_per_unit + entry_fee_per_unit),
            equity * (1 - self.reserve_fraction) / (gross_per_unit + entry_fee_per_unit),
            equity * self.risk_fraction / stop_per_unit,
            self.spot_rules.max_quantity, self.perp_rules.max_quantity,
            self.spot_rules.max_notional / spot_fill,
            self.perp_rules.max_notional / perp_fill)
        quantity = quantize_step(quantity, self.spot_rules.quantity_step)
        common = dict(cost_position_pct=position_pct, cost_stop_risk_pct=stop_pct,
                      conditional=not verified or borrow_available is not True)
        if (not self._order_valid(self.spot_rules, quantity, spot_fill)
                or not self._order_valid(self.perp_rules, quantity, perp_fill)):
            return CarryPairFeasibility(False, "pair-minimum-order-exceeds-risk-or-cap", **common)
        # Lower spot AND perp fills are a conservative exit-minimum screen.
        # Reserve adverse slippage even for the buying leg's minimum check.
        exit_spot = spot * (1 - self.stop_fraction) * (1 - slip)
        exit_perp = perp * (1 - self.stop_fraction) * (1 - slip)
        if (not self._order_valid(self.spot_rules, quantity, exit_spot)
                or not self._order_valid(self.perp_rules, quantity, exit_perp)):
            return CarryPairFeasibility(False, "pair-minimum-exit-dust-at-stop", **common)
        gross = quantity * gross_per_unit
        entry_fees = quantity * entry_fee_per_unit
        return CarryPairFeasibility(True, "conditional-research" if common["conditional"] else "feasible",
            quantity=quantity, notional=gross, expected_cost_usd=quantity * cost_per_unit,
            spot_notional=quantity * spot_fill, perp_notional=quantity * perp_fill,
            entry_fees_usd=entry_fees, expected_borrow_usd=quantity * borrow_per_unit,
            stop_risk_usd=quantity * stop_per_unit,
            reserved_cash_usd=gross + entry_fees + equity * self.reserve_fraction,
            **common)


def carry_pair_model(scenario):
    """Frozen Swarm5 taker/borrow scenarios; maker fees are metadata only."""
    if scenario not in ("base", "stress"):
        raise ValueError("Unknown carry pair scenario")
    return CarryPairModel(**({} if scenario == "base" else dict(
        spot_taker_fee_bps=20., perp_taker_fee_bps=10., slippage_bps=5.,
        borrow_apr=.20, spot_maker_fee_bps=16., perp_maker_fee_bps=4.)))
