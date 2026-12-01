"""C06-N3 failure-oriented causal and maker-execution controls."""
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from backtest.health import daily_health
from backtest.runner import execution_signals, simulate
from strategies.c06n3_maker_acceptance import (
    VARIANTS, acceptance, account_model, build_signal, features,
)


def state_frame(n=12):
    index = pd.date_range("2025-11-01", periods=n, freq="h", tz="UTC")
    f = pd.DataFrame(dict(Low=103., Close=104., atr=4., boundary_upper=100.,
                          regime="trend_up", origin=False), index=index)
    f.loc[index[0], "origin"] = True
    return f


def test_no_origin_self_retest_and_first_retest_only():
    f = state_frame()
    f.loc[f.index[0], "Low"] = 99.
    f.loc[f.index[2:4], "Low"] = 100.
    s = acceptance(f, "B_retest_maker", f.index[0])
    assert s.index[s.signal.eq(1)].tolist() == [f.index[2]]
    assert s.loc[f.index[2], "origin_index"] == 0


@pytest.mark.parametrize("age,expected", [(1, True), (6, True), (7, False)])
def test_six_hour_boundary(age, expected):
    f = state_frame()
    f.loc[f.index[age], "Low"] = 100.
    s = acceptance(f, "B_retest_maker", f.index[0])
    assert bool(s.signal.any()) == expected


def test_hold_age_seven_allowed_but_no_retry():
    f = state_frame()
    f.loc[f.index[6], "Low"] = 100.
    s = acceptance(f, "C_retest_hold_maker", f.index[0])
    assert s.index[s.signal.eq(1)].tolist() == [f.index[7]]
    f.loc[f.index[7], "Close"] = 100.
    s = acceptance(f, "C_retest_hold_maker", f.index[0])
    assert not s.signal.any()
    assert s.loc[f.index[7], "state"] == "hold_failed"


def test_origin_first_hour_after_six_unsuccessful_retest_hours_is_allowed():
    f = state_frame()
    f.loc[f.index[7], "origin"] = True
    f.loc[f.index[8], "Low"] = 100.
    for variant in ("B_retest_maker", "C_retest_hold_maker"):
        s = acceptance(f, variant, f.index[0])
        assert s.loc[f.index[6], "state"] == "expired"
        assert s.loc[f.index[7], "origin_index"] == 7
        expected = 8 if variant == "B_retest_maker" else 9
        assert s.index[s.signal.eq(1)].tolist() == [f.index[expected]]


@pytest.mark.parametrize("change", ["regime", "close"])
def test_cancel_before_retest(change):
    f = state_frame()
    f.loc[f.index[1], "Low"] = 98.
    f.loc[f.index[1], "regime" if change == "regime" else "Close"] = (
        "chop_lowvol" if change == "regime" else 97.)
    assert not acceptance(f, "B_retest_maker", f.index[0]).signal.any()


def test_context_cannot_seed_and_new_origins_ignored_while_pending():
    f = state_frame()
    f.loc[f.index[2], "origin"] = True
    f.loc[f.index[3], "Low"] = 100.
    s = acceptance(f, "B_retest_maker", f.index[1])
    assert s.loc[f.index[3], "origin_index"] == 2
    s = acceptance(f, "B_retest_maker", f.index[0])
    assert s.loc[f.index[3], "origin_index"] == 0


def synthetic_hourly(n=1100):
    rng = np.random.default_rng(60603)
    close = 100 * np.exp(np.cumsum(rng.normal(.0002, .007, n)))
    index = pd.date_range("2024-01-01", periods=n, freq="h", tz="UTC")
    return pd.DataFrame(dict(Open=close, High=close*1.01, Low=close*.99,
                             Close=close, Volume=rng.uniform(1, 20, n)), index=index)


@pytest.mark.parametrize("variant", VARIANTS)
def test_prefix_and_suffix_perturbation(variant):
    h = synthetic_hourly()
    end = 975
    full = build_signal(h, variant, score_start=h.index[800])
    prefix = build_signal(h.iloc[:end], variant, score_start=h.index[800])
    altered = h.copy()
    altered.iloc[end:] *= 1.7
    future = build_signal(altered, variant, score_start=h.index[800])
    pd.testing.assert_frame_equal(full.iloc[:end], prefix, check_exact=True)
    pd.testing.assert_frame_equal(full.iloc[:end], future.iloc[:end], check_exact=True)


def test_prior_channels_and_volume_exclude_current_bar():
    h = synthetic_hourly()
    f = features(h)
    t = h.index[-1]
    assert f.loc[t, "boundary_upper"] == h.High.iloc[-56:-1].max()
    assert f.loc[t, "volume_reference"] == h.Volume.iloc[-25:-1].median()


def test_maker_touch_marketable_gap_and_stress_buffer():
    base, stress = account_model("base"), account_model("stress")
    assert not base.maker_fill(100., 1, 101., 100., 102.)
    assert not base.maker_fill(100., 1, 99., 98., 102.)
    assert base.maker_fill(100., 1, 101., 99.995, 102.)
    assert not stress.maker_fill(100., 1, 101., 99.995, 102.)
    assert stress.maker_fill(100., 1, 101., 99.98, 102.)


def test_feasibility_respects_cost_minimum_and_risk():
    m = account_model("base")
    assert m.size(1000, 100, .1, research=True).reason == "cost-stop-risk-ceiling"
    assert not m.size(1., 100, 3., research=True).feasible
    s = m.size(1000., 100., 3., research=True)
    assert s.feasible and s.quantity * 3 <= 2.5 + 1e-12
    assert s.notional * (1 + m.maker_fee_bps/10000) <= 600
    assert not m.size(1000, 100, 3, direction=-1, research=True).feasible


def replay_fixture():
    ix = pd.date_range("2025-11-01T00:59:00Z", periods=4, freq="min")
    bars = pd.DataFrame(dict(Open=[100., 101., 100., 100.], High=[100.5, 105., 105., 101.],
                             Low=[99.5, 99., 95., 99.], Close=[100., 100., 100., 100.], Volume=1.), index=ix)
    s = pd.DataFrame(dict(signal=[1,0,0,0], stop_distance=3., target_distance=4.,
                          eligible_long=True, eligible_short=False, close_long=False,
                          close_short=False, trail_stop_long=97., trail_stop_short=np.nan,
                          max_hold_minutes=4320.), index=ix)
    return bars, s


def test_entry_minute_target_suppressed_and_next_collision_stop_first():
    bars, s = replay_fixture()
    m = account_model("base", quote_offset_bps=0.)
    metrics, records, curve = simulate(bars, s, start=1, account_model=m, initial_equity=1000., trailing=True)
    assert len(records) == 1
    assert records[0]["reason"] == "stop"
    assert pd.Timestamp(records[0]["exit"]) == bars.index[2]
    assert pd.Timestamp(records[0]["available_at"]) == bars.index[2] + pd.Timedelta(minutes=1)
    assert np.isclose(curve.iloc[-1]-1000, records[0]["pnl"])
    assert metrics["Unliquidated Notional"] == 0


def test_ambiguity_entry_minute_stops_still_count():
    bars, s = replay_fixture()
    bars.loc[bars.index[1], "Low"] = 95.
    _, records, _ = simulate(bars, s, start=1, account_model=account_model("base",0), initial_equity=1000.)
    assert records[0]["reason"] == "stop"
    assert pd.Timestamp(records[0]["exit"]) == bars.index[1]


def test_signal_available_only_at_hour_close():
    bars, s = replay_fixture()
    h = s.iloc[[0]].copy()
    h.index = pd.DatetimeIndex(["2025-11-01T00:00:00Z"])
    x = execution_signals(bars, h, 60)
    assert x.signal.tolist() == [1,0,0,0]
    # Native execution consumes this previous row at 01:00, never at 00:59.
    assert bars.index[1] == h.index[0] + pd.Timedelta(hours=1)


def test_health_strictly_excludes_midnight_availability():
    records = [dict(exit="2025-11-01T23:59:00Z", available_at="2025-11-02T00:00:00Z", pnl=1.)]
    gates = daily_health(records, "2025-11-01T00:00:00Z", "2025-11-04T00:00:00Z", 1)
    assert not gates.loc["2025-11-02", "healthy"]
    assert gates.loc["2025-11-03", "healthy"]
