from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from backtest.runner import simulate
from portfolio.small_account import (CONDITIONAL_SPOT, SmallAccountModel, VenueRules,
                                      feasibility_table, quantize_step, scenario_model)


def test_filters_are_conditional_and_live_fails_closed():
    model = SmallAccountModel()
    assert not model.size(1000, 100000, 2000, at="2026-11-27T00:00Z").feasible
    assert model.size(1000, 100000, 2000, research=True).feasible
    assert not SmallAccountModel(rules=None).size(1000, 100000, 2000, research=True).feasible


def test_exact_lot_floor_min_qty_notional_and_no_risk_roundup():
    assert quantize_step(.000099999, .00001) == .00009
    assert CONDITIONAL_SPOT.minimum_order(110000) == pytest.approx((.00006, 6.6))
    model = SmallAccountModel()
    assert not model.size(10, 100000, 2000, research=True).feasible
    sized = model.size(100, 100000, 2000, research=True)
    assert sized.feasible and sized.quantity == .00012
    assert sized.notional == 12 and sized.cost_position_pct == .2
    assert sized.cost_stop_risk_pct == 10
    assert sized.quantity*2000 <= 100*.0025
    capped = replace(model, notional_cap=.005)
    assert not capped.size(1000, 100000, 2000, research=True).feasible


def test_cost_fraction_position_and_stop_risk_are_distinct():
    with pytest.raises(ValueError, match="position-cost"):
        SmallAccountModel(maker_fee_bps=1000, exit_fee_bps=1000)
    model = SmallAccountModel()
    assert model.size(1000, 100000, 1000, research=True).reason == "cost-stop-risk-ceiling"
    assert model.size(1000, 100000, 100000*.002/.15, research=True).feasible
    assert scenario_model("06", "stress").round_trip_fraction == .003
    assert not model.size(1000, 100000, 2000, direction=-1, research=True).feasible
    assert not model.size(1000, 100000, 2000, available_cash=-1, research=True).feasible


def test_maker_only_passive_strict_fill_and_tick():
    m = SmallAccountModel()
    with pytest.raises(ValueError, match="maker"):
        SmallAccountModel(maker_only=False)
    assert m.quote(100.019, 1) == 100.01
    assert m.quote(100.019, -1) == 100.02
    assert m.maker_fill(100, 1, 101, 99, 102)
    assert not m.maker_fill(100, 1, 99, 98, 102)  # marketable
    assert not m.maker_fill(100, 1, 101, 100, 102)  # touch, no queue evidence
    assert m.maker_fill(100, -1, 99, 98, 101)
    assert not m.maker_fill(100, -1, 101, 98, 102)


def test_position_slots_and_feasibility_table():
    m = SmallAccountModel()
    assert m.position_cap(10, 100000) == 1
    assert m.position_cap(100, 100000) == 5
    assert m.position_cap(5, 100000) == 0
    rows = pd.DataFrame(feasibility_table())
    assert len(rows) == 30
    assert not rows.loc[rows.account_usd == 10, "feasible"].any()
    assert not rows.live_feasible.any()
    assert not rows.loc[rows.strategy == "21", "feasible"].any()


def test_parse_real_filter_shapes_and_freshness_without_universal_perp_minimum():
    def payload(venue):
        return {"symbols": [{"symbol": "BTCUSDT", "status": "TRADING", "filters": [
            {"filterType": "LOT_SIZE", "minQty": ".001", "maxQty": "100", "stepSize": ".001"},
            {"filterType": "PRICE_FILTER", "tickSize": ".1"},
            {"filterType": "MIN_NOTIONAL", **({"notional": "100"} if venue == "perpetual" else {"minNotional": "5"})}]}]}
    for venue in ("spot", "perpetual"):
        r = VenueRules.from_exchange_info(payload(venue), "BTCUSDT", venue,
                                        retrieved_at="2026-11-27T00:00Z", source="fixture, not actual venue data")
        assert r.minimum_order(100000) == (.001, 100)
        assert r.verified("2026-11-27T01:00Z")
        assert not r.verified("2026-11-26T23:59Z")
        assert not r.verified("2026-11-29T00:00Z")
        if venue == "perpetual":
            assert SmallAccountModel(rules=r).size(1000, 100000, 2000, research=True).reason == "requires-perpetual-accounting"
    with pytest.raises(ValueError):
        VenueRules.from_exchange_info({"symbols": []}, "BTCUSDT", "spot", retrieved_at="2026-11-27T00:00Z", source="fixture")
    bad = payload("spot")
    bad["symbols"][0]["filters"].pop()
    with pytest.raises(ValueError):
        VenueRules.from_exchange_info(bad, "BTCUSDT", "spot", retrieved_at="2026-11-27T00:00Z", source="fixture")


def replay_fixture():
    idx = pd.date_range("2026-01-01", periods=4, freq="min", tz="UTC")
    df = pd.DataFrame(dict(Open=[100, 101, 102, 102], High=[101, 106, 103, 103],
                           Low=[99, 99, 101, 101], Close=[100, 102, 102, 102], Volume=1), index=idx)
    sig = pd.DataFrame(dict(signal=[1, 0, 0, 0], stop_distance=2., target_distance=4.,
        eligible_long=True, eligible_short=False, close_long=False, close_short=False,
        max_hold_minutes=60), index=idx)
    return df, sig


def test_native_replay_uses_account_lots_fees_and_defers_entry_bar_target():
    df, sig = replay_fixture()
    model = replace(SmallAccountModel(), rules=VenueRules("spot", "BTCUSDT", 6, .01, .01, .01))
    metrics, records, _ = simulate(df, sig, initial_equity=100, account_model=model)
    assert len(records) == 1
    assert records[0]["reason"] == "window-end"  # high106 may predate passive fill100
    assert records[0]["entry_notional"] == 12
    assert records[0]["cost_stop_risk_pct"] > 0
    assert records[0]["friction_usd"] > 0
    assert metrics["Net Return %"] == pytest.approx(records[0]["pnl"])
    _, tiny, _ = simulate(df, sig, initial_equity=10, account_model=model)
    assert tiny == []


def test_entry_bar_stop_and_future_perturbation_no_maker_signal_lookahead():
    df, sig = replay_fixture()
    df.loc[df.index[1], "Low"] = 97
    model = replace(SmallAccountModel(), rules=VenueRules("spot", "BTCUSDT", 6, .01, .01, .01))
    _, records, _ = simulate(df, sig, initial_equity=100, account_model=model)
    assert records[0]["reason"] == "stop"
    assert records[0]["pnl"] < 0
    changed = df.copy()
    changed.iloc[2:, :4] *= 100
    _, future, _ = simulate(changed, sig, initial_equity=100, account_model=model)
    assert records == future


@pytest.mark.parametrize("kwargs", [{"risk_fraction": 0}, {"notional_cap": 2},
    {"maker_fee_bps": float("nan")}, {"reserve_fraction": 1}])
def test_invalid_config_rejected(kwargs):
    with pytest.raises(ValueError):
        SmallAccountModel(**kwargs)


def test_minimum_exit_dust_rejects_entry_without_rounding_up():
    m = SmallAccountModel(rules=VenueRules("spot", "BTCUSDT", 6, .01, .01, .01))
    # At $50, 0.25% risk / $2 stop = .0625 units, below $6. At $96
    # exactly .12 units can enter but stop below $50 strands <$6.
    assert m.size(96, 50, 2, research=True).reason == "minimum-exit-dust-at-stop"
    assert not m.exit_valid(.12, 49)
    assert m.exit_valid(.13, 49)


def test_gap_dust_is_not_a_fictional_close_or_cash_profit():
    df, sig = replay_fixture()
    m = SmallAccountModel(rules=VenueRules("spot", "BTCUSDT", 6, .01, .01, .01))
    # Entry12 passes planned stop, but a deep gap makes liquidation invalid.
    df.loc[df.index[2]:, ["Open", "High", "Low", "Close"]] = [40, 41, 39, 40]
    metrics, records, equity = simulate(df, sig, initial_equity=100, account_model=m)
    assert not records
    assert np.isnan(metrics["Net Return %"]) and np.isnan(metrics["Profit Factor"])
    assert metrics["Unliquidated Notional"] > 0
    assert metrics["Entry Rejections"]["exit-minimum-dust"] > 0
    assert equity.iloc[-1] < 100
