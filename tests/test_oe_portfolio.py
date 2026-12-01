"""Offline shared-capital accounting, causal execution, and journal recovery."""
import copy
import csv
import json

import pandas as pd
import pytest

from backtest.margin import MarginEngine, simulate_portfolio
from config.schema import AssetConfig, Config, ExecutionConfig, RiskConfig
from portfolio import Portfolio, liquidation_price

T = pd.Timestamp("2025-01-01T07:58Z")
M = pd.Timedelta(minutes=1)


def config(*, fee=0, slip=0, participation=1., leverage=5., **risk):
    return Config(risk=RiskConfig(initial_equity=1000., max_gross_exposure=10.,
                                  max_asset_exposure=10., max_strategy_exposure=10.,
                                  max_correlated_exposure=10., **risk),
                  execution=ExecutionConfig(fee_bps=fee, slippage_bps=slip, participation_rate=participation),
                  assets=(AssetConfig("BTC", "perpetual", leverage, quantity_step=.01, min_quantity=.01),
                          AssetConfig("ETH", "perpetual", leverage, quantity_step=.01, min_quantity=.01),
                          AssetConfig("SOL", "spot", quantity_step=.01, min_quantity=.01)))


def bar(price=100., *, high=None, low=None, close=None, volume=100.):
    return {"Open": price, "High": price if high is None else high,
            "Low": price if low is None else low, "Close": price if close is None else close,
            "Volume": volume}


def boot(tmp_path, **kwargs):
    book = Portfolio(tmp_path, config(**kwargs))
    return book, MarginEngine(book)


def submit(engine, oid="entry", symbol="BTC", strategy="s1", qty=2., at=T, **kwargs):
    return engine.submit(oid, symbol, strategy, qty, at, **kwargs)


def test_shared_capital_multiple_assets_strategies_and_exact_exports(tmp_path):
    book, e = boot(tmp_path, fee=10)
    submit(e, "btc-a", qty=2.)
    submit(e, "btc-b", strategy="s2", qty=-1.)
    submit(e, "eth", symbol="ETH", qty=3.)
    e.step(T, {"BTC": bar(), "ETH": bar(50.)})
    assert not book.positions  # next-open causality
    e.step(T + M, {"BTC": bar(close=105., high=105.), "ETH": bar(50., close=48., low=48.)})
    assert len([p for p in book.positions.values() if p["quantity"]]) == 3
    assert book.cash == pytest.approx(999.55)
    assert book.equity == pytest.approx(998.55)  # +10 -5 -6 minus fees
    assert book.available_margin == pytest.approx(909.55)
    assert book.reconcile(T + 2 * M)["ok"]
    assert sum(p["quantity"] for p in book.positions.values() if p["symbol"] == "BTC") == 1
    with (tmp_path / "portfolio_equity.csv").open() as f:
        assert next(csv.reader(f)) == ["timestamp", "equity"]
    with (tmp_path / "executed_trades.csv").open() as f:
        assert next(csv.reader(f)) == ["Symbol", "Interval", "Scenario", "Strategy", "exit", "available_at", "pnl", "reason"]
    assert len(book.position_curve) == 3


@pytest.mark.parametrize("side", [1., -1.])
def test_liquidation_trigger_is_isolated_maintenance_solution(tmp_path, side):
    book, e = boot(tmp_path)
    submit(e, qty=side * 5.)
    liq = liquidation_price(100., side * 5., 100., .005, 50.)
    assert 100 + side * 5 * (liq - 100) == pytest.approx(5 * liq * .01)
    e.step(T + M, {"BTC": bar(high=130. if side < 0 else 100., low=70. if side > 0 else 100.)})
    assert book.trades[0]["reason"] == "liquidation"
    assert book.trades[0]["price"] == pytest.approx(liq)
    assert book.positions["entry"]["quantity"] == 0
    assert book.reconcile(T + 2 * M)["ok"]


def test_gap_liquidation_uses_actual_open_and_can_exceed_initial_margin(tmp_path):
    book, e = boot(tmp_path)
    submit(e, qty=5.)
    e.step(T + M, {"BTC": bar()})
    e.step(T + 2 * M, {"BTC": bar(60.)}, funding={"BTC": 0.})
    assert book.trades[0]["price"] == 60.
    assert book.trades[0]["pnl"] < -100
    assert book.reconcile(T + 3 * M)["ok"]


@pytest.mark.parametrize("stop,reason", [(90., "stop"), (70., "liquidation")])
def test_stop_vs_liquidation_price_order_and_stop_target_ambiguity(tmp_path, stop, reason):
    book, e = boot(tmp_path)
    submit(e, stop=stop, target=110.)
    e.step(T + M, {"BTC": bar(high=120., low=60.)})
    assert book.trades[0]["reason"] == reason
    assert pd.Timestamp(book.trades[0]["available_at"]) == T + 2 * M


def test_funding_8h_sign_cash_margin_and_replay_idempotence(tmp_path):
    book, e = boot(tmp_path, fee=10)
    submit(e, "long", qty=2.)
    submit(e, "short", symbol="ETH", qty=-3.)
    e.step(T + M, {"BTC": bar(), "ETH": bar()})
    before = book.cash
    at = T + 2 * M
    e.step(at, {"BTC": bar(), "ETH": bar()}, funding={"BTC": .01, "ETH": .02})
    assert book.cash == pytest.approx(before - 2 + 6)
    assert book.positions["long"]["margin"] == 38.
    assert book.positions["short"]["margin"] == 66.
    assert book.reconcile(at)["ok"]
    recovered = Portfolio(tmp_path, book.config)
    before = recovered.cash
    recovered.settle_funding("long", at, .01, 100.)
    assert recovered.cash == before
    assert recovered.positions == book.positions
    assert recovered.trades == book.trades
    assert recovered.curve == book.curve
    assert recovered.orders == book.orders
    assert len(recovered.funding_ids) == 2


def test_missing_funding_fails_before_mutation_and_boundary_entries_pay_next_time(tmp_path):
    book, e = boot(tmp_path)
    submit(e)
    e.step(T + M, {"BTC": bar()})
    before = copy.deepcopy(book.events)
    with pytest.raises(ValueError, match="funding"):
        e.step(T + 2 * M, {"BTC": bar()})
    assert before == book.events
    book2 = Portfolio(tmp_path / "new", config())
    e2 = MarginEngine(book2)
    submit(e2, at=T + M)
    e2.step(T + 2 * M, {"BTC": bar()})
    assert not book2.funding_ids


def test_partial_fills_share_asset_volume_and_resume_exactly(tmp_path):
    book, e = boot(tmp_path, participation=.25)
    submit(e, "first", qty=3.)
    submit(e, "second", strategy="s2", qty=3.)
    e.step(T + M, {"BTC": bar(volume=8.)})
    assert book.positions["first"]["quantity"] == 2
    assert "second" not in book.positions
    assert book.orders["first"]["status"] == "PARTIAL"
    recovered = Portfolio(tmp_path, book.config)
    e2 = MarginEngine(recovered)
    e2.step(T + 2 * M, {"BTC": bar(volume=8.)}, funding={"BTC": 0.})
    assert recovered.positions["first"]["quantity"] == 3
    assert recovered.positions["second"]["quantity"] == 1
    count = len(recovered.events)
    e2.step(T + 2 * M, {"BTC": bar(volume=8.)}, funding={"BTC": 0.})
    assert len(recovered.events) == count
    assert recovered.reconcile(T + 3 * M)["ok"]


def test_partial_closes_allocate_fees_funding_and_margin(tmp_path):
    book, e = boot(tmp_path, fee=10, participation=.5)
    submit(e, qty=4.)
    e.step(T + M, {"BTC": bar()})
    submit(e, "exit", qty=4., at=T + M, position_id="entry", reduce_only=True)
    e.step(T + 2 * M, {"BTC": bar(110., volume=4.)}, funding={"BTC": .01})
    assert book.positions["entry"]["quantity"] == 2
    assert book.trades[0]["pnl"] == pytest.approx(20 - .2 - .22 - 2.2)
    assert book.orders["exit"]["status"] == "PARTIAL"
    e.step(T + 3 * M, {"BTC": bar(110., volume=4.)})
    assert book.positions["entry"]["quantity"] == 0
    assert sum(t["pnl"] for t in book.trades) == pytest.approx(book.cash - 1000.)
    assert book.reconcile(T + 4 * M)["ok"]


def test_margin_caps_fills_and_spot_is_fully_funded(tmp_path):
    book, e = boot(tmp_path)
    submit(e, symbol="SOL", qty=20.)
    e.step(T + M, {"SOL": bar()})
    assert book.positions["entry"]["quantity"] == 10
    assert book.available_margin == 0.
    assert book.orders["entry"]["status"] == "PARTIAL"
    with pytest.raises(ValueError, match="Spot"):
        submit(e, "short", symbol="SOL", qty=-1.)


def test_kill_switch_cancels_entry_remainders_flattens_all_and_latches(tmp_path):
    book, e = boot(tmp_path, participation=.1)
    submit(e, "one", qty=3.)
    submit(e, "two", symbol="ETH", qty=-3.)
    e.step(T + M, {"BTC": bar(volume=10.), "ETH": bar(volume=10.)})
    book.kill_switch_path.touch()
    e.step(T + 2 * M, {"BTC": bar(volume=0.), "ETH": bar(volume=0.)}, funding={"BTC": 0., "ETH": 0.})
    assert book.halted and all(not p["quantity"] for p in book.positions.values())
    assert {t["reason"] for t in book.trades} == {"kill-switch"}
    assert {o["status"] for o in book.orders.values()} == {"CANCELLED"}
    book.kill_switch_path.unlink()  # disk latch is not the only persisted latch
    recovered = Portfolio(tmp_path, book.config)
    e2 = MarginEngine(recovered)
    assert recovered.halted
    assert submit(e2, "blocked", at=T + 2 * M)["status"] == "REJECTED"


@pytest.mark.parametrize("rho,expected", [(.95, "correlation-cap"), (-.95, "correlation-cap"), (.1, None), (None, "correlation-cap")])
def test_absolute_correlation_caps_and_unknown_fail_closed(tmp_path, rho, expected):
    cfg = Config(risk=RiskConfig(initial_equity=1000., max_gross_exposure=3., max_correlated_exposure=.3),
                 execution=ExecutionConfig(fee_bps=0., slippage_bps=0.), assets=config().assets)
    correlations = {} if rho is None else {("BTC", "ETH"): rho}
    book = Portfolio(tmp_path, cfg, correlations=correlations)
    e = MarginEngine(book)
    submit(e, qty=2.)
    e.step(T + M, {"BTC": bar()})
    assert book.risk_reason("ETH", "s2", 200.) == expected
    assert book.risk_reason("BTC", "s2", 200.) == "correlation-cap"


def test_correlation_caps_transitive_groups_and_pending_gate_cancel(tmp_path):
    cfg = Config(risk=RiskConfig(initial_equity=1000., max_correlated_exposure=.5),
                 execution=ExecutionConfig(fee_bps=0., slippage_bps=0.), assets=config().assets)
    book = Portfolio(tmp_path, cfg, correlations={("BTC", "ETH"): .9, ("ETH", "SOL"): .9, ("BTC", "SOL"): 0.})
    e = MarginEngine(book)
    submit(e, "btc", qty=2.)
    submit(e, "eth", symbol="ETH", qty=2.)
    e.step(T + M, {"BTC": bar(), "ETH": bar()})
    assert book.risk_reason("SOL", "s2", 200.) == "correlation-cap"
    submit(e, "benched", at=T + M)
    e.step(T + 2 * M, {"BTC": bar(), "ETH": bar()}, funding={"BTC": 0., "ETH": 0.}, gates={})
    assert book.orders["benched"]["status"] == "CANCELLED"


def test_mid_cycle_crash_fill_replays_once(tmp_path, monkeypatch):
    book, e = boot(tmp_path, participation=.1)
    submit(e, qty=3.)
    original = book.mark
    monkeypatch.setattr(book, "mark", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("power loss")))
    with pytest.raises(RuntimeError, match="power loss"):
        e.step(T + M, {"BTC": bar(volume=10.)})
    assert book.positions["entry"]["quantity"] == 1.
    recovered = Portfolio(tmp_path, book.config)
    e2 = MarginEngine(recovered)
    e2.step(T + M, {"BTC": bar(volume=10.)})
    assert recovered.positions["entry"]["quantity"] == 1.
    assert len([x for x in recovered.events if x["kind"] == "fill"]) == 1
    assert recovered.reconcile(T + 2 * M)["ok"]


@pytest.mark.parametrize("damage", ["truncated", "changed", "reordered"])
def test_corrupt_journal_fails_closed(tmp_path, damage):
    book, e = boot(tmp_path)
    submit(e)
    lines = book.path.read_text().splitlines(keepends=True)
    if damage == "truncated":
        lines[-1] = lines[-1][:-5]
    elif damage == "changed":
        lines[-1] = lines[-1].replace('"quantity": 2.0', '"quantity": 9.0')
    else:
        lines = lines[::-1]
    book.path.write_text("".join(lines))
    with pytest.raises(ValueError):
        Portfolio(tmp_path)


def test_restart_rejects_changed_configuration_and_reused_order_intent(tmp_path):
    book, e = boot(tmp_path)
    submit(e)
    assert submit(e)["id"] == "entry"
    with pytest.raises(ValueError, match="different intent"):
        submit(e, qty=3.)
    with pytest.raises(ValueError, match="config differs"):
        Portfolio(tmp_path, config(fee=1.))


def test_simulate_portfolio_restart_and_future_invariance(tmp_path):
    index = pd.date_range(T, periods=5, freq="min")
    frames = {"BTC": pd.DataFrame([bar()] * len(index), index=index)}
    intents = [{"order_id": "a", "symbol": "BTC", "strategy": "s", "quantity": 2., "at": T}]
    funding = {"BTC": pd.Series([.01], index=[T + 2 * M])}
    book = simulate_portfolio(frames, intents, tmp_path / "first", config=config(), funding=funding)
    count, cash = len(book.events), book.cash
    again = simulate_portfolio(frames, intents, tmp_path / "first", config=config(), funding=funding)
    assert len(again.events) == count and again.cash == cash
    changed = copy.deepcopy(frames)
    changed["BTC"].loc[index[-1], ["High", "Close"]] = 120.
    other = simulate_portfolio(changed, intents, tmp_path / "second", config=config(), funding=funding)
    assert book.curve[:-1] == other.curve[:-1]
    assert book.equity != other.equity
    assert json.loads((tmp_path / "first" / "metrics.json").read_text())["equity"] == book.equity


@pytest.mark.parametrize("bad", [bar(volume=-1.), bar(low=101.), bar(high=float("nan"))])
def test_bad_bars_never_mutate_portfolio(tmp_path, bad):
    book, e = boot(tmp_path)
    before = len(book.events)
    with pytest.raises(ValueError):
        e.step(T, {"BTC": bad})
    assert len(book.events) == before


@pytest.mark.parametrize("stage", ["quotes", "funding", "open-protection", "orders", "intrabar-protection"])
def test_restart_at_every_cycle_checkpoint_matches_uninterrupted_run(tmp_path, monkeypatch, stage):
    reference, ref_engine = boot(tmp_path / "reference", participation=.5, fee=10)
    interrupted, engine = boot(tmp_path / "interrupted", participation=.5, fee=10)
    for e in (ref_engine, engine):
        submit(e, "stopped", qty=2., stop=95.)
        submit(e, "pending", qty=100.)
    bars = {"BTC": bar(low=90., volume=4.)}
    ref_engine.step(T + M, bars)
    original = interrupted._event
    def fail_after(kind, at, **payload):
        result = original(kind, at, **payload)
        if kind == "decision" and payload.get("stage") == stage:
            raise RuntimeError("crash after checkpoint")
        return result
    monkeypatch.setattr(interrupted, "_event", fail_after)
    with pytest.raises(RuntimeError):
        engine.step(T + M, bars)
    recovered = Portfolio(tmp_path / "interrupted", interrupted.config)
    resumed = MarginEngine(recovered)
    resumed.step(T + M, bars)
    assert recovered.cash == reference.cash
    assert recovered.positions == reference.positions
    assert recovered.orders == reference.orders
    assert recovered.trades == reference.trades
    assert recovered.curve == reference.curve


def test_recovery_wont_reconsider_rejected_orders_after_intrabar_margin_release(tmp_path, monkeypatch):
    book, engine = boot(tmp_path)
    submit(engine, "a", symbol="SOL", qty=10., stop=95.)
    submit(engine, "b", symbol="SOL", qty=1.)
    original = book._event
    def crash(kind, at, **payload):
        if kind == "decision" and payload.get("phase") == "completed":
            raise RuntimeError("power loss")
        return original(kind, at, **payload)
    monkeypatch.setattr(book, "_event", crash)
    bars = {"SOL": bar(low=90.)}
    with pytest.raises(RuntimeError):
        engine.step(T + M, bars)
    recovered = Portfolio(tmp_path, book.config)
    resumed = MarginEngine(recovered)
    resumed.step(T + M, bars)
    assert "b" not in recovered.positions
    assert recovered.orders["b"]["status"] == "PENDING"
    assert len(recovered.trades) == 1
    assert recovered.trades[0]["reason"] == "stop"


def test_crash_after_funding_event_does_not_settle_twice(tmp_path, monkeypatch):
    book, engine = boot(tmp_path)
    submit(engine)
    engine.step(T + M, {"BTC": bar()})
    original = book._event
    def crash(kind, at, **payload):
        result = original(kind, at, **payload)
        if kind == "funding":
            raise RuntimeError("power loss")
        return result
    monkeypatch.setattr(book, "_event", crash)
    with pytest.raises(RuntimeError):
        engine.step(T + 2 * M, {"BTC": bar()}, funding={"BTC": .01})
    recovered = Portfolio(tmp_path, book.config)
    resumed = MarginEngine(recovered)
    with pytest.raises(ValueError, match="inputs differ"):
        resumed.step(T + 2 * M, {"BTC": bar(101.)}, funding={"BTC": .01})
    with pytest.raises(ValueError, match="interrupted|contiguous"):
        resumed.step(T + 3 * M, {"BTC": bar()})
    resumed.step(T + 2 * M, {"BTC": bar()}, funding={"BTC": .01})
    assert len(recovered.funding_ids) == 1 and recovered.cash == 998.


def test_restart_rebuilds_missing_dashboard_exports_and_reduce_only_order_idempotence(tmp_path):
    book, engine = boot(tmp_path)
    submit(engine)
    engine.step(T + M, {"BTC": bar()})
    submit(engine, "close", qty=2., at=T + M, position_id="entry", reduce_only=True)
    engine.step(T + 2 * M, {"BTC": bar()}, funding={"BTC": 0.})
    assert submit(engine, "close", qty=2., at=T + M, position_id="entry", reduce_only=True)["status"] == "FILLED"
    curve = (tmp_path / "portfolio_equity.csv").read_bytes()
    trades = (tmp_path / "executed_trades.csv").read_bytes()
    (tmp_path / "portfolio_equity.csv").unlink()
    (tmp_path / "executed_trades.csv").write_text("damaged projection")
    Portfolio(tmp_path, book.config)
    assert (tmp_path / "portfolio_equity.csv").read_bytes() == curve
    assert (tmp_path / "executed_trades.csv").read_bytes() == trades


@pytest.mark.parametrize("limit,reason", [("max_gross_exposure", "gross-cap"),
                                         ("max_asset_exposure", "asset-cap"),
                                         ("max_strategy_exposure", "strategy-cap")])
def test_each_exposure_cap_is_independently_enforced(tmp_path, limit, reason):
    values = {"max_gross_exposure": 10., "max_asset_exposure": 10.,
              "max_strategy_exposure": 10., "max_correlated_exposure": 10., limit: .1}
    cfg = Config(risk=RiskConfig(initial_equity=1000., **values), assets=config().assets)
    book = Portfolio(tmp_path, cfg)
    assert book.risk_reason("BTC", "s", 101.) == reason


def test_spot_and_perpetual_legs_share_underlying_asset_cap(tmp_path):
    cfg = Config(risk=RiskConfig(initial_equity=1000., max_gross_exposure=3., max_asset_exposure=.3,
                                 max_correlated_exposure=3.),
                 execution=ExecutionConfig(fee_bps=0., slippage_bps=0.),
                 assets=(AssetConfig("BTC:spot", risk_asset="BTC"),
                         AssetConfig("BTC:perp", "perpetual", 3., risk_asset="BTC")))
    book = Portfolio(tmp_path, cfg)
    engine = MarginEngine(book)
    submit(engine, symbol="BTC:spot", qty=2.)
    engine.step(T + M, {"BTC:spot": bar()})
    assert book.exposure()["by_asset"] == {"BTC": 200.}
    assert book.risk_reason("BTC:perp", "hedge", 200.) == "asset-cap"


def test_entry_cap_uses_equity_after_fees_and_adverse_slippage(tmp_path):
    cfg = Config(risk=RiskConfig(initial_equity=1000., max_gross_exposure=1.,
                                 max_asset_exposure=10., max_strategy_exposure=10., max_correlated_exposure=10.),
                 execution=ExecutionConfig(fee_bps=10., slippage_bps=10., participation_rate=1.),
                 assets=config().assets)
    book = Portfolio(tmp_path, cfg)
    engine = MarginEngine(book)
    submit(engine, qty=10.)
    engine.step(T + M, {"BTC": bar()})
    assert not book.positions
    assert any(e["payload"].get("reason") == "gross-cap" for e in book.events)


def test_fills_preserve_market_mark_instead_of_repricing_other_positions_to_slippage(tmp_path):
    book, engine = boot(tmp_path, slip=10.)
    submit(engine, "long", qty=1.)
    submit(engine, "short", qty=-1.)
    engine.step(T + M, {"BTC": bar()})
    assert book.marks["BTC"] == 100.
    assert book.equity == pytest.approx(999.8)
    assert book.reconcile(T + 2 * M)["ok"]


def test_portfolio_single_writer_lock(tmp_path):
    from portfolio import portfolio_lock
    with portfolio_lock(tmp_path):
        with pytest.raises(RuntimeError, match="Another portfolio writer"):
            with portfolio_lock(tmp_path):
                pytest.fail("Concurrent writer acquired the same portfolio")


@pytest.mark.parametrize("side,stop,target", [(1., 110., None), (1., None, 90.),
                                              (-1., 90., None), (-1., None, 110.)])
def test_crossed_entry_protection_cancels_instead_of_filling_at_impossible_stop(tmp_path, side, stop, target):
    book, engine = boot(tmp_path)
    submit(engine, qty=side, stop=stop, target=target)
    engine.step(T + M, {"BTC": bar()})
    assert not book.positions and not book.trades
    assert book.orders["entry"]["reason"] == "protective-level-crossed"
