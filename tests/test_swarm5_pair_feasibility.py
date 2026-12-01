"""Analytical sizing examples only; these are not market observations."""
from dataclasses import replace

import pytest

from portfolio.small_account import (CarryPairModel, SmallAccountModel,
                                      VenueRules, carry_pair_model)


@pytest.mark.parametrize("scenario,friction,apr,spot_maker,perp_maker", [
    ("base", .0038, .10, 8., 2.),
    ("stress", .008, .20, 16., 4.),
])
def test_frozen_pair_cost_hurdles_and_borrow_principal(
        scenario, friction, apr, spot_maker, perp_maker):
    model = carry_pair_model(scenario)
    assert model.round_trip_one_leg_fraction == pytest.approx(friction)
    assert model.spot_maker_fee_bps == spot_maker
    assert model.perp_maker_fee_bps == perp_maker
    assert model.forecast_borrow_fraction(1) == pytest.approx(apr * .5 * 72 / 8760)
    assert model.forecast_borrow_fraction(-1) == pytest.approx(apr * 72 / 8760)
    assert model.forecast_borrow_fraction(1, hours=0) == 0


@pytest.mark.parametrize("scenario", ["base", "stress"])
@pytest.mark.parametrize("direction", [1, -1])
def test_both_legs_full_cost_cash_and_risk_reconcile(scenario, direction):
    model = carry_pair_model(scenario)
    # Inputs represent already adverse entry fills; sizing must not slip twice.
    result = model.size(100000., 2000., 2002., direction=direction, research=True)
    assert result.feasible and result.conditional
    q = result.quantity
    assert q / .001 == pytest.approx(round(q / .001))
    assert result.spot_notional == pytest.approx(q * 2000.)
    assert result.perp_notional == pytest.approx(q * 2002.)
    assert result.notional == pytest.approx(q * 4002.)
    fees = q * (2000 * model.spot_taker_fee_bps + 2002 * model.perp_taker_fee_bps) / 10000
    interest = q * 2000 * model.forecast_borrow_fraction(direction)
    cost = 2 * fees + 2 * q * 4002 * model.slippage_bps / 10000 + interest
    assert result.entry_fees_usd == pytest.approx(fees)
    assert result.expected_borrow_usd == pytest.approx(interest)
    assert result.expected_cost_usd == pytest.approx(cost)
    assert result.stop_risk_usd == pytest.approx(.05 * result.notional)
    assert result.notional + fees <= .03 * 100000
    assert result.reserved_cash_usd == pytest.approx(result.notional + fees + 1000)
    assert result.reserved_cash_usd <= 100000
    assert cost <= .15 * result.notional
    assert cost <= .15 * result.stop_risk_usd
    assert result.stop_risk_usd <= .01 * 100000
    assert result.cost_position_pct == pytest.approx(100 * cost / result.notional)
    assert result.cost_stop_risk_pct == pytest.approx(100 * cost / result.stop_risk_usd)


def test_reverse_pair_borrows_every_short_token_without_proceeds_sizing_benefit():
    model = carry_pair_model("base")
    long = model.size(100000., 2000., 2000., direction=1, research=True)
    short = model.size(100000., 2000., 2000., direction=-1, research=True)
    assert short.feasible and long.feasible
    assert short.quantity == long.quantity
    assert short.expected_borrow_usd == pytest.approx(2 * long.expected_borrow_usd)
    assert short.reserved_cash_usd == long.reserved_cash_usd


@pytest.mark.parametrize("equity", [10., 100.])
def test_minimums_never_round_pair_up_through_cap(equity):
    result = carry_pair_model("base").size(equity, 2000., 2000., research=True)
    assert not result.feasible
    assert result.reason == "pair-minimum-order-exceeds-risk-or-cap"
    assert result.quantity == 0


def test_exit_minimum_rejects_pair_that_only_meets_entry_minimum():
    # .003 units fits the cap and $6 spot entry but not the lower exit.
    result = carry_pair_model("base").size(450., 2000., 2000., research=True)
    assert not result.feasible
    assert result.reason == "pair-minimum-exit-dust-at-stop"


def test_risk_budget_reduces_quantity_and_reserve_never_credits_financing():
    model = replace(carry_pair_model("base"), risk_fraction=.0001)
    result = model.size(100000., 2000., 2000., research=True)
    assert result.feasible
    assert result.quantity == pytest.approx(.05)
    assert result.stop_risk_usd <= 10.
    assert result.reserved_cash_usd > result.spot_notional + result.perp_notional


def test_fee_metadata_has_no_execution_discount_and_friction_gates_both_denominators():
    base = carry_pair_model("base")
    changed_metadata = replace(base, spot_maker_fee_bps=0., perp_maker_fee_bps=0.)
    assert changed_metadata.size(100000., 2000., 2000., research=True) == base.size(
        100000., 2000., 2000., research=True)
    stop_fail = replace(base, spot_taker_fee_bps=100.)
    assert stop_fail.size(100000., 2000., 2000., research=True).reason == "pair-cost-stop-risk-ceiling"
    position_fail = replace(base, spot_taker_fee_bps=2000.)
    assert position_fail.size(100000., 2000., 2000., research=True).reason == "pair-cost-position-ceiling"


def test_live_requires_current_pair_filters_fees_and_explicit_borrow_access():
    at = "2026-11-27T08:00:00Z"
    model = carry_pair_model("base")
    assert model.size(100000., 2000., 2000., at=at).reason == "unverified-current-pair-rules-or-fees"
    model = replace(model,
        spot_rules=replace(model.spot_rules, verified_at=at),
        perp_rules=replace(model.perp_rules, verified_at=at), fee_verified_at=at)
    assert model.size(100000., 2000., 2000., at=at).reason == "pair-borrow-unavailable"
    assert model.size(100000., 2000., 2000., at=at, borrow_available=False).reason == "pair-borrow-unavailable"
    assert model.size(100000., 2000., 2000., at="2026-11-29T08:00:00Z",
                      borrow_available=True).reason == "unverified-current-pair-rules-or-fees"
    assert model.size(100000., 2000., 2000., research=True,
                      borrow_available=False).reason == "pair-borrow-unavailable"


def test_missing_filters_incompatible_lots_and_invalid_prices_fail_closed():
    model = carry_pair_model("base")
    assert replace(model, spot_rules=None).size(100000., 2000., 2000., research=True).reason == "missing-pair-symbol-filters"
    different = replace(model, perp_rules=replace(model.perp_rules, quantity_step=.002))
    assert different.size(100000., 2000., 2000., research=True).reason == "incompatible-pair-quantity-steps"
    for spot, perp, direction in ((0, 2000, 1), (2000, float("nan"), 1), (2000, 2000, 0)):
        assert model.size(100000., spot, perp, direction=direction, research=True).reason == "invalid-pair-account-or-prices"
    with pytest.raises(ValueError, match="explicit PAXG"):
        CarryPairModel(spot_rules=VenueRules("spot", "BTCUSDT", 6, .001, .001, .01))
    with pytest.raises(ValueError):
        model.forecast_borrow_fraction(0)
    with pytest.raises(ValueError):
        carry_pair_model("unknown")


def test_existing_single_leg_perpetual_guard_is_preserved():
    rules = carry_pair_model("base").perp_rules
    assert SmallAccountModel(rules=rules).size(100000., 2000., 100., research=True).reason == "requires-perpetual-accounting"
