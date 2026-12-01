import numpy as np
import pandas as pd

from backtest.runner import simulate


def fixture():
    index = pd.date_range("2020-03-01", periods=40, freq="min", tz="UTC")
    prices = np.linspace(100.0, 100.5, len(index))
    minute = pd.DataFrame({
        "Open": prices,
        "High": prices + 0.05,
        "Low": prices - 0.05,
        "Close": prices,
        "Volume": 1.0,
    }, index=index)
    signals = pd.DataFrame({
        "signal": 0.0,
        "stop_distance": 10.0,
        "target_distance": 20.0,
        "eligible_long": True,
        "eligible_short": True,
        "close_long": False,
        "close_short": False,
        "max_hold_minutes": 10.0,
    }, index=index)
    signals.iloc[1, signals.columns.get_loc("signal")] = 1.0
    return minute, signals


def test_public_runner_risk_fraction_and_detailed_fee_identity():
    minute, signals = fixture()
    metrics, trades, _ = simulate(
        minute, signals, start=1, fee_bps=10, slippage_bps=5,
        initial_equity=100_000, risk_fraction=0.01,
        conservative_marks=True, record_details=True,
    )
    smaller_metrics, smaller_trades, _ = simulate(
        minute, signals, start=1, fee_bps=10, slippage_bps=5,
        initial_equity=100_000, risk_fraction=0.005,
        conservative_marks=True, record_details=True,
    )
    assert len(trades) == len(smaller_trades) == 1
    trade = trades[0]
    net_from_receipts = (trade["gross_pnl"] - trade["entry_slippage_usd"] -
                         trade["exit_slippage_usd"] - trade["entry_fee_usd"] -
                         trade["exit_fee_usd"])
    assert np.isclose(net_from_receipts, trade["pnl"], atol=1e-8)
    assert np.isclose(metrics["Net PnL"], trade["pnl"], atol=1e-8)
    assert abs(smaller_trades[0]["quantity"]) < abs(trade["quantity"])
    assert abs(smaller_metrics["Net PnL"]) < abs(metrics["Net PnL"])


def test_public_runner_can_mark_open_positions_after_estimated_exit_costs():
    minute, signals = fixture()
    _, _, conservative = simulate(
        minute, signals, start=1, fee_bps=10, slippage_bps=5,
        initial_equity=100_000, conservative_marks=True,
    )
    _, _, gross_mark = simulate(
        minute, signals, start=1, fee_bps=10, slippage_bps=5,
        initial_equity=100_000, conservative_marks=False,
    )
    assert (conservative.loc[minute.index[5]] < gross_mark.loc[minute.index[5]])
