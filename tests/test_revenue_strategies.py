import importlib

import numpy as np
import pandas as pd
import pytest

from backtest.runner import execution_signals, simulate
from strategies.multitimeframe import available

s06 = importlib.import_module("strategies.06_hourly_donchian_atr_breakout")
s07 = importlib.import_module("strategies.07_fifteen_min_rsi_chop")


def candles(periods=900, freq="h"):
    price = pd.Series(1000 + np.arange(periods, dtype=float),
                      index=pd.date_range("2025-01-01", periods=periods, freq=freq, tz="UTC"))
    return pd.DataFrame({"Open": price, "High": price + 1, "Low": price - 1,
                         "Close": price, "Volume": 1.})


def context(df, label):
    index = pd.date_range(df.index[0].floor("h"), df.index[-1].ceil("h"), freq="h")
    return dict(regime=pd.Series(label, index=index, dtype="string"), health=True, frequency=True)


def test_availability_boundary_missing_value_and_staleness():
    index = pd.date_range("2025-01-01", periods=2, freq="h", tz="UTC")
    regimes = pd.Series(["trend_up", pd.NA], index=index, dtype="string")
    decisions = pd.DatetimeIndex([index[0] + pd.Timedelta(minutes=m) for m in [59, 60, 119, 120, 180]])
    aligned = available(regimes, 60, decisions)
    assert aligned.iloc[1] == aligned.iloc[2] == "trend_up"
    assert aligned.iloc[[0, 3, 4]].isna().all()


def test_06_strict_entry_prior_channels_and_slow_confirmation():
    df = candles()
    slow = candles(226, "4h")
    # Isolate channel/confirmation rules: this low-ATR fixture fails base costs.
    kwargs = context(df, "trend_up") | {"timeframes": {"4h": slow}, "round_trip_cost": 0.}
    # Close == prior high: no entry. Current high must not enter the channel.
    assert s06.build_signal(df, **kwargs).signal.iloc[-1] == 0
    df.iloc[-1, df.columns.get_indexer(["Close", "High"])] += 5
    out = s06.build_signal(df, **kwargs)
    assert out.signal.iloc[-1] == 1
    assert out.stop_distance.iloc[-1] == 2 * out.atr.iloc[-1]
    assert out.target_distance.iloc[-1] == 4 * out.atr.iloc[-1]
    assert out.trail_stop_long.iloc[-1] == df.Close.iloc[-1] - 2 * out.atr.iloc[-1]
    assert out.max_hold_minutes.iloc[-1] == 4320
    for change in [{"health": None}, {"frequency": None}, {"timeframes": {}},
                   {"timeframes": {"4h": slow.iloc[:50]}},
                   {"regime": pd.Series("chop_lowvol", index=df.index)},
                   {"round_trip_cost": .003}, {"round_trip_cost": 1.}]:
        blocked = s06.build_signal(df, **(kwargs | change))
        assert blocked.signal.iloc[-1] == 0


def test_06_short_and_exit_thresholds():
    df = candles()
    # Mirror prices to exercise symmetric strict short and 20-bar exits.
    df[["Open", "Close"]] = 4000 - df[["Open", "Close"]]
    old_high = df.High.copy()
    df.High, df.Low = 4000 - df.Low, 4000 - old_high
    slow = candles(226, "4h")
    old_high = slow.High.copy()
    slow[["Open", "Close"]] = 4000 - slow[["Open", "Close"]]
    slow.High, slow.Low = 4000 - slow.Low, 4000 - old_high
    kwargs = context(df, "trend_down") | {"timeframes": {"4h": slow}, "round_trip_cost": 0.}
    assert s06.build_signal(df, **kwargs).signal.iloc[-1] == 0
    df.iloc[-1, df.columns.get_indexer(["Close", "Low"])] -= 5
    out = s06.build_signal(df, **kwargs)
    assert out.signal.iloc[-1] == -1
    assert out.close_long.iloc[-1]
    assert not out.close_short.iloc[-1]
    assert s06.build_signal(df, **(kwargs | {"round_trip_cost": .003})).signal.iloc[-1] == 0


@pytest.mark.parametrize("direction", [1, -1])
@pytest.mark.parametrize("slow_direction", [-1, 0, 1])
def test_06_completed_slow_ema_strict_direction(direction, slow_direction):
    df = candles()
    if direction < 0:
        df[["Open", "Close"]] = 4000 - df[["Open", "Close"]]
        old_high = df.High.copy()
        df.High, df.Low = 4000 - df.Low, 4000 - old_high
    column = "High" if direction > 0 else "Low"
    df.iloc[-1, df.columns.get_indexer(["Close", column])] += direction * 5
    slow = candles(226, "4h")
    slow.Open = slow.Close = 1000. + slow_direction * np.arange(len(slow))
    slow.High, slow.Low = slow.Close + 1, slow.Close - 1
    kwargs = context(df, "trend_up" if direction > 0 else "trend_down")
    out = s06.build_signal(df, **kwargs, timeframes={"4h": slow}, round_trip_cost=0.)
    assert out.signal.iloc[-1] == (direction if slow_direction == direction else 0)


@pytest.mark.parametrize("direction", [1, -1])
@pytest.mark.parametrize("offset", [-1., 0., 1.])
def test_06_prior_twenty_bar_exit_strict_threshold(direction, offset):
    df = candles()
    boundary = df.Low.iloc[-21:-1].min() if direction > 0 else df.High.iloc[-21:-1].max()
    df.loc[df.index[-1], "Close"] = boundary + offset
    # Current extrema and the 21st prior candle must not affect the exit channel.
    df.loc[df.index[-1], "Low"] = boundary - 100
    df.loc[df.index[-1], "High"] = boundary + 100
    df.loc[df.index[-22], "Low"] = boundary - 100
    df.loc[df.index[-22], "High"] = boundary + 100
    out = s06.build_signal(df)
    actual = out.close_long.iloc[-1] if direction > 0 else out.close_short.iloc[-1]
    assert actual == (offset * direction < 0)


@pytest.mark.parametrize("r,z,expected", [(29., -2.1, 1), (71., 2.1, -1),
                                               (30., -2.1, 0), (29., -2., 0),
                                               (70., 2.1, 0), (71., 2., 0)])
def test_07_exact_entries_and_fee_room(monkeypatch, r, z, expected):
    df = candles(96, "15min")
    df.iloc[-1, df.columns.get_indexer(["Close", "Low"])] -= 100
    monkeypatch.setattr(s07, "rsi", lambda x, n: pd.Series(r, index=x.index))
    monkeypatch.setattr(s07, "zscore", lambda x, n: pd.Series(z, index=x.index))
    kwargs = context(df, "chop_lowvol")
    out = s07.build_signal(df, **kwargs)
    assert out.signal.iloc[-1] == expected
    assert out.stop_distance.iloc[-1] == 1.5 * out.atr.iloc[-1]
    assert out.target_distance.iloc[-1] == 2 * out.atr.iloc[-1]
    assert out.max_hold_minutes.iloc[-1] == 120
    assert s07.build_signal(df, **(kwargs | {"round_trip_cost": 1.})).signal.eq(0).all()
    for label in ["trend_up", "trend_down", "chop_highvol", pd.NA]:
        assert s07.build_signal(df, **context(df, label)).signal.eq(0).all()
    for missing in ["health", "frequency", "regime"]:
        assert s07.build_signal(df, **(kwargs | {missing: None})).signal.eq(0).all()


def test_07_exit_inclusive_thresholds(monkeypatch):
    df = candles(96, "15min")
    for r, z, long, short in [(50., -1., True, True), (40., 0., True, True),
                              (40., -1., False, True), (60., 1., True, False)]:
        monkeypatch.setattr(s07, "rsi", lambda x, n: pd.Series(r, index=x.index))
        monkeypatch.setattr(s07, "zscore", lambda x, n: pd.Series(z, index=x.index))
        out = s07.build_signal(df, **context(df, "chop_lowvol"))
        assert out.close_long.iloc[-1] == long
        assert out.close_short.iloc[-1] == short


def test_07_hourly_regime_only_available_at_hour_close(monkeypatch):
    df = candles(96, "15min")
    monkeypatch.setattr(s07, "rsi", lambda x, n: pd.Series(29., index=x.index))
    monkeypatch.setattr(s07, "zscore", lambda x, n: pd.Series(-3., index=x.index))
    hourly = pd.Series("chop_lowvol", index=pd.date_range(df.index[0], periods=24, freq="h"))
    hourly.iloc[-1] = "trend_up"
    out = s07.build_signal(df, regime=hourly, health=True, frequency=True, round_trip_cost=0)
    assert out.regime.iloc[-2] == "chop_lowvol"  # decision 23:45
    assert out.regime.iloc[-1] == "trend_up"     # decision 24:00
    assert not out.eligible_long.iloc[-1]


@pytest.mark.parametrize("variant", tuple(s07.VARIANTS))
def test_07_explicit_session_research_keeps_entries_and_causality(variant):
    df = candles(160, "15min")
    df.loc[:, ["Open", "Close"]] = 1000.
    df.High, df.Low = 1001., 999.
    if s07.VARIANTS[variant]["pattern"] == "two_bar":
        df.loc[df.index[109], ["Open", "High", "Low", "Close"]] = [1000., 1001., 994., 997.]
        df.loc[df.index[110], ["Open", "High", "Low", "Close"]] = [997., 1003., 996., 1002.]
    else:
        df.loc[df.index[110], ["Open", "High", "Low", "Close", "Volume"]] = [1000., 1002., 990., 1001., 100.]
    kwargs = context(df, "chop_lowvol") | {"round_trip_cost": 0.}
    full = s07.build_signal_variant(df, variant=variant, **kwargs)
    assert full.signal.iloc[110] == 1
    pd.testing.assert_frame_equal(full, s07.research_module(variant).build_signal(df, **kwargs))
    pd.testing.assert_frame_equal(full, s07.build_signal(df, variant=variant, **kwargs))
    for n in (94, 110, 111, 159):
        pd.testing.assert_frame_equal(s07.build_signal_variant(df.iloc[:n], variant=variant, **kwargs),
                                      full.iloc[:n])
    changed = df.copy()
    changed.iloc[111:] *= 10
    pd.testing.assert_frame_equal(s07.build_signal_variant(changed, variant=variant, **kwargs).iloc[:111],
                                  full.iloc[:111])


@pytest.mark.parametrize("module,freq", [(s06, "h"), (s07, "15min")])
def test_multitimeframe_causality_with_live_context(module, freq):
    df = candles(900, freq)
    slow = candles(226, "4h")
    hourly = candles()
    kwargs = {"timeframes": {"4h": slow, "1h": hourly}, "health": True, "frequency": True}
    full = module.build_signal(df, **kwargs)
    n = 850
    decision_time = df.index[n - 1] + pd.Timedelta(hours=1 if freq == "h" else .25)
    past = {k: v.loc[v.index + pd.Timedelta(hours=4 if k == "4h" else 1) <= decision_time]
            for k, v in kwargs["timeframes"].items()}
    prefix = module.build_signal(df.iloc[:n], **(kwargs | {"timeframes": past}))
    pd.testing.assert_frame_equal(prefix, full.iloc[:n])
    altered = {k: v.copy() for k, v in kwargs["timeframes"].items()}
    for key, frame in altered.items():
        frame.loc[frame.index + pd.Timedelta(hours=4 if key == "4h" else 1) > decision_time] *= 3
    pd.testing.assert_frame_equal(module.build_signal(df, **(kwargs | {"timeframes": altered})).iloc[:n], full.iloc[:n])


def replay_fixture(periods=125):
    df = candles(periods, "min") * 0 + 100.
    df.High, df.Low = 100.1, 99.9
    sig = pd.DataFrame({"signal": [1, 0, 0], "stop_distance": 10., "target_distance": 20.,
                        "eligible_long": True, "eligible_short": True,
                        "close_long": False, "close_short": False,
                        "trail_stop_long": 90., "trail_stop_short": 110.,
                        "max_hold_minutes": 60},
                       index=pd.date_range(df.index[0], periods=3, freq="h"))
    return df, sig


def test_replay_next_open_time_exit_and_entry_impulse():
    df, sig = replay_fixture()
    expanded = execution_signals(df, sig, 60)
    assert expanded.signal.iloc[:59].eq(0).all()
    assert expanded.signal.iloc[59] == 1
    assert expanded.signal.sum() == 1
    _, trades, _ = simulate(df, expanded, fee_bps=0, slippage_bps=0)
    assert len(trades) == 1
    assert trades[0]["exit"] == str(df.index[120])
    assert trades[0]["reason"] == "time-exit"


@pytest.mark.parametrize("kind,reason", [("close_long", "rule-exit"), ("eligible_long", "ineligible")])
def test_explicit_exit_and_no_same_bar_reversal(kind, reason):
    df, sig = replay_fixture()
    sig.loc[sig.index[1], kind] = kind == "close_long"
    sig.loc[sig.index[1], "signal"] = -1
    _, trades, _ = simulate(df, execution_signals(df, sig, 60), fee_bps=0, slippage_bps=0)
    assert len(trades) == 1
    assert trades[0]["reason"] == reason
    assert trades[0]["exit"] == str(df.index[120])


def test_extended_trailing_updates_only_after_close_and_cannot_widen():
    df, sig = replay_fixture(185)
    sig.max_hold_minutes = 1000
    sig.trail_stop_long = [90., 99., 80.]
    df.loc[df.index[119], "Low"] = 98.  # 2nd hourly bar has not closed yet
    df.loc[df.index[181], "Low"] = 98.
    _, trades, _ = simulate(df, execution_signals(df, sig, 60), fee_bps=0, slippage_bps=0, trailing=True)
    assert trades[0]["exit"] == str(df.index[181])
    assert trades[0]["reason"] == "stop"


def test_entry_target_room_rechecked_at_actual_gap_fill():
    df, sig = replay_fixture()
    df.iloc[60:] = 10000.
    _, trades, _ = simulate(df, execution_signals(df, sig, 60))
    assert trades == []
