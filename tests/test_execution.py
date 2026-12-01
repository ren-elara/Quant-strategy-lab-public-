import numpy as np
import pandas as pd
import pytest
from backtest.runner import simulate


def fixture():
    df = pd.DataFrame({"Open": [100., 110., 110.], "High": [101., 111., 111.],
                       "Low": [99., 109., 109.], "Close": [100., 110., 110.]},
                      index=pd.date_range("2025-01-01", periods=3, freq="D", tz="UTC"))
    sig = pd.DataFrame({"signal": [1, 0, 0], "stop_distance": [10., 10., 10.], "target_distance": [20., 20., 20.]}, index=df.index)
    return df, sig


def test_next_open_and_no_next_bar_atr():
    df, sig = fixture()
    sig.loc[sig.index[1], "stop_distance"] = 1000
    stats, trades, curve = simulate(df, sig, fee_bps=0, slippage_bps=0)
    assert stats["Trade Count"] == 1
    assert stats["Net Return %"] == 0  # next open 110, not signal close 100
    assert curve.min() == 100000


def test_stop_wins_collision_and_uses_prior_distance():
    df, sig = fixture()
    df.loc[df.index[1], ["High", "Low"]] = [140, 90]
    sig.loc[sig.index[1], "stop_distance"] = 1000
    stats, trades, _ = simulate(df, sig, fee_bps=0, slippage_bps=0)
    assert trades[0]["reason"] == "stop"
    assert stats["Net Return %"] == pytest.approx(-1)


def test_gap_stop_and_cost_stress():
    df, sig = fixture()
    df.loc[df.index[2], ["Open", "High", "Low", "Close"]] = [80., 81., 79., 80.]
    stats, trades, _ = simulate(df, sig, fee_bps=0, slippage_bps=0)
    assert trades[0]["reason"] == "stop-gap"
    assert stats["Net Return %"] == pytest.approx(-3)
    df, sig = fixture()
    base, _, _ = simulate(df, sig)
    stress, _, _ = simulate(df, sig, fee_bps=20, slippage_bps=10)
    assert stress["Net Return %"] < base["Net Return %"] < 0


def test_oos_starts_flat():
    df, sig = fixture()
    stats, trades, _ = simulate(df, sig, start=2)
    assert stats["Trade Count"] == 0


def test_no_trade_profit_factor_undefined():
    df, sig = fixture()
    sig.signal = 0
    stats, _, _ = simulate(df, sig)
    assert np.isnan(stats["Profit Factor"])