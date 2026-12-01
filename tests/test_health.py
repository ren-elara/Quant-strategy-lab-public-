import numpy as np
import pandas as pd
import pytest

from backtest.health import daily_health, health_at
from backtest.runner import simulate, simulate_with_health


def trade(time, pnl, available_at=None):
    return {"exit": time, "available_at": available_at or time, "pnl": pnl}


def test_daily_gate_strict_availability_frequency_pf_and_future_invariance():
    records = [trade("2025-01-01 12:00Z", 20), trade("2025-01-01 13:00Z", -10),
               trade("2025-01-02 00:00Z", -30), trade("2025-01-03 12:00Z", 30)]
    gates = daily_health(records, "2025-01-01 00:00Z", "2025-01-06 00:00Z", 2)
    assert gates.healthy.tolist() == [False, True, False, True, True]
    assert gates.reason.tolist() == ["insufficient-frequency", "healthy", "pf-below-one", "healthy", "healthy"]
    assert gates.profit_factor_90d.iloc[3] == 1.25
    assert gates.trade_count_90d.iloc[1] == 2  # midnight exit first counts tomorrow
    altered = records + [trade("2025-01-05 01:00Z", -10000)]
    pd.testing.assert_frame_equal(daily_health(altered, gates.index[0], "2025-01-05 00:00Z", 2), gates.iloc[:4])
    too_few = daily_health(records, gates.index[0], "2025-01-06 00:00Z", 6)
    assert not too_few.healthy.any()


def test_90_calendar_day_expiry_unknown_pf_and_no_is_seed():
    records = [trade("2024-12-31 12:00Z", 100), trade("2025-01-01 12:00Z", 10)]
    gates = daily_health(records, "2025-01-01 00:00Z", "2025-04-03 00:00Z", 1)
    assert not gates.healthy.iloc[0]  # IS evidence is excluded
    assert gates.healthy.iloc[1]
    assert not gates.healthy.iloc[-1]  # old count expires
    zero = daily_health([trade("2025-01-01 12:00Z", 0)], gates.index[0], gates.index[2], 1)
    assert zero.reason.iloc[-1] == "unknown-pf"
    timestamps = pd.date_range("2024-12-31", periods=5, freq="12h", tz="UTC")
    assert health_at(gates, timestamps).tolist() == [False, False, False, False, True]


@pytest.mark.parametrize("bad", [trade(None, 1, "2025-01-01 12:00Z"),
                                  trade("2025-01-01 12:00Z", np.nan),
                                  trade("2025-01-01 12:00Z", 1, "2025-01-01 11:00Z")])
def test_invalid_evidence_rejected(bad):
    with pytest.raises(ValueError):
        daily_health([bad], "2025-01-01 00:00Z", "2025-01-03 00:00Z", 1)


def replay(periods=3 * 24 * 60):
    index = pd.date_range("2025-01-01", periods=periods, freq="min", tz="UTC")
    df = pd.DataFrame({"Open": 100., "High": 100.1, "Low": 99.9, "Close": 100.}, index=index)
    signals = pd.DataFrame({"signal": 1, "stop_distance": 10., "target_distance": 1.}, index=index)
    return df, signals


def test_shadow_records_while_benched_and_health_recovers_without_is():
    df, signals = replay()
    df.High = 102.  # each entry hits its target on its entry bar
    metrics, records, _, shadow, gates = simulate_with_health(df, signals, 0, 6, fee_bps=0, slippage_bps=0)
    assert len(shadow) == len(df) - 1
    assert gates.healthy.tolist() == [False, True, True]
    assert metrics["Trade Count"] == len(records) == 2 * 24 * 60
    assert pd.Timestamp(records[0]["exit"]) == df.index[24 * 60]
    assert pd.Timestamp(shadow[0]["available_at"]) == df.index[2]
    # Starting a fresh OOS lane discards all the profitable IS trades.
    _, _, _, oos_shadow, oos_gates = simulate_with_health(df, signals, 24 * 60, 6, fee_bps=0, slippage_bps=0)
    assert oos_gates.healthy.tolist() == [False, True]
    assert pd.Timestamp(oos_shadow[0]["exit"]) == df.index[24 * 60]


def test_losing_shadow_stays_active_but_gate_benches():
    df, signals = replay()
    df.Low = 80.
    metrics, records, _, shadow, gates = simulate_with_health(df, signals, 0, 6)
    assert shadow and all(t["pnl"] < 0 for t in shadow)
    assert not records and metrics["Trade Count"] == 0
    assert not gates.healthy.any()
    assert gates.reason.iloc[-1] == "pf-below-one"


def test_health_loss_flattens_at_midnight_open_and_blocks_reentry():
    df, signals = replay(24 * 60 + 3)
    health = pd.Series(df.index < df.index[24 * 60], index=df.index)
    _, records, _ = simulate(df, signals, health=health, fee_bps=0, slippage_bps=0)
    assert len(records) == 1
    assert records[0]["reason"] == "health-off"
    assert pd.Timestamp(records[0]["exit"]) == df.index[24 * 60]
    assert records[0]["available_at"] == records[0]["exit"]


def test_intrabar_exit_at_midnight_not_yet_usable():
    df, signals = replay(24 * 60)
    signals.signal = 0
    signals.iloc[-2, signals.columns.get_loc("signal")] = 1
    df.iloc[-1, df.columns.get_loc("High")] = 102.
    _, records, _ = simulate(df, signals, fee_bps=0, slippage_bps=0)
    assert records[0]["available_at"] == "2025-01-02 00:00:00+00:00"
    gates = daily_health(records, df.index[0], "2025-01-04 00:00Z", 1)
    assert gates.healthy.tolist() == [False, False, True]
