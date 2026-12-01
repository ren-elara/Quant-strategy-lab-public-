"""Explicitly synthetic contract fixtures, never empirical strategy results."""
from dataclasses import replace
import numpy as np
import pandas as pd
import pytest

from backtest.health import daily_health
from strategies import c07n3_session_vwap as s


@pytest.fixture
def minutes():
    idx = pd.date_range("2025-01-01", periods=60 * 80, freq="min", tz="UTC")
    t = np.arange(len(idx))
    p = 100 + .006 * t + .6 * np.sin(t / 50)
    v = 1 + (t % 31) / 10
    return pd.DataFrame(dict(Open=p, High=p + .1, Low=p - .1,
                             Close=p, Volume=v, QuoteVolume=p * v), index=idx)


def build(m, p=s.PRIMARY[0]):
    return s.hourly_features(m, p, as_of=m.index[-1] + pd.Timedelta(minutes=1))


def test_schedule_complete_and_deduplicated():
    labels, configs = s.schedule()
    assert len(labels) == 105 and len(configs) == 87
    assert pd.DataFrame(labels).groupby("phase").size().to_dict() == {"primary": 3, "sensitivity": 90, "ablation": 12}
    for p in s.PRIMARY:
        for name, values in s.GRIDS.items():
            assert len(set(values)) == 5 and getattr(p, name) in values


def test_true_minute_vwap_and_available_clock(minutes):
    h = build(minutes)
    at = h.index[30]
    tail = minutes.loc[(minutes.index >= at - pd.Timedelta(hours=24)) & (minutes.index < at)]
    assert h.loc[at, "vwap"] == pytest.approx(tail.QuoteVolume.sum() / tail.Volume.sum())
    assert h.loc[at, "last_source_minute_open"] == at - pd.Timedelta(minutes=1)
    assert h.vwap.iloc[:23].isna().all()


def test_prefix_and_future_perturbation(minutes):
    full = build(minutes)
    cut = minutes.index[60 * 53]
    prefix = minutes.loc[minutes.index < cut]
    a = s.hourly_features(prefix, s.PRIMARY[0], as_of=cut)
    pd.testing.assert_frame_equal(a, full.loc[full.index <= cut], check_freq=False)
    changed = minutes.copy()
    changed.loc[changed.index >= cut, ["Open", "High", "Low", "Close", "QuoteVolume"]] *= 3
    b = build(changed)
    pd.testing.assert_frame_equal(a, b.loc[b.index <= cut], check_freq=False)


def test_direction_contrast_and_tightband_nested(minutes):
    a, b, c = [build(minutes, p) for p in s.PRIMARY]
    np.testing.assert_array_equal(a.signal, -c.signal)
    assert (a.signal.ne(0) <= b.signal.ne(0)).all()
    assert a.signal.eq(-1).any()


def test_mirror_short_long(minutes):
    mirror = minutes.copy()
    for col in ("Open", "Close"):
        mirror[col] = 300 - minutes[col]
    mirror.High, mirror.Low = 300 - minutes.Low, 300 - minutes.High
    mirror.QuoteVolume = 300 * minutes.Volume - minutes.QuoteVolume
    a, b = build(minutes), build(mirror)
    np.testing.assert_array_equal(a.signal, -b.signal)


def test_strict_threshold(minutes):
    p = s.PRIMARY[0]
    h = build(minutes, p)
    value = abs(h.deviation_atr.iloc[-1])
    assert build(minutes, replace(p, threshold_atr=value)).signal.iloc[-1] == 0
    assert build(minutes, replace(p, threshold_atr=value - 1e-10)).signal.iloc[-1] != 0


def test_unfinished_hour_omitted(minutes):
    cut = minutes.index[60 * 31 + 17]
    h = s.hourly_features(minutes, s.PRIMARY[0], as_of=cut)
    assert h.index.max() == cut.floor("h")


@pytest.mark.parametrize("bad", ["gap", "duplicate", "noquote", "zeroquote", "envelope", "nan", "offgrid"])
def test_minute_validation_fail_closed(minutes, bad):
    m = minutes.copy()
    if bad == "gap": m = m.drop(m.index[10])
    if bad == "duplicate": m = pd.concat([m.iloc[:10], m.iloc[9:]])
    if bad == "noquote": m = m.drop(columns="QuoteVolume")
    if bad == "zeroquote": m.iloc[0, m.columns.get_loc("QuoteVolume")] = 0
    if bad == "envelope": m.iloc[0, m.columns.get_loc("High")] = 1
    if bad == "nan": m.iloc[0, 0] = np.nan
    if bad == "offgrid": m.index = m.index + pd.Timedelta(seconds=1)
    with pytest.raises(ValueError): build(m)


def test_zero_volume_window_unknown(minutes):
    minutes[["Volume", "QuoteVolume"]] = 0
    h = build(minutes)
    assert not h.ready.any() and h.signal.eq(0).all()


@pytest.mark.parametrize("rejection", ["health", "position", "data"])
def test_rejected_opportunity_consumed(rejection):
    clock = s.AdmissionClock()
    at = pd.Timestamp("2025-01-01T01:00Z")
    kw = dict(signal=1, healthy=rejection != "health", flat=rejection != "position", data_ok=rejection != "data")
    assert clock.consume(at, at, **kw).startswith("REJECTED")
    assert clock.consume(at, at + pd.Timedelta(minutes=1), signal=1, healthy=True, flat=True) == "ALREADY_CONSUMED"
    later = at + pd.Timedelta(hours=1)
    assert clock.consume(later, later, signal=1, healthy=True, flat=True) == "ADMITTED"


def test_late_event_expires():
    at = pd.Timestamp("2025-01-01T01:00Z")
    assert s.AdmissionClock().consume(at, at + pd.Timedelta(minutes=1), signal=1, healthy=True, flat=True) == "EXPIRED"


@pytest.mark.parametrize("fee", [10, 20])
def test_risk_and_notional_caps(fee):
    for distance in (1, 100, 10000):
        q = s.quantity(100000, 50000, distance, fee)
        assert q * distance <= 1000 + 1e-9
        assert q * 50000 * (1 + fee / 10000) <= 100000 + 1e-9


@pytest.mark.parametrize("side,rate", [(1,.0001), (-1,.0001), (1,-.0001), (-1,-.0001)])
def test_signed_funding(side, rate):
    assert s.funding_cashflow(side, 2, 50000, rate) == pytest.approx(-side * 100000 * rate)


def test_health_strict_availability_and_empty_start():
    start = pd.Timestamp("2025-01-01T00:00Z")
    at = start + pd.Timedelta(days=2)
    records = [dict(exit=start + pd.Timedelta(hours=i + 1), available_at=at, pnl=1) for i in range(24)]
    h = daily_health(records, start, at + pd.Timedelta(days=2), s.HEALTH_MINIMUM)
    assert not h.loc[at, "healthy"] and h.loc[at + pd.Timedelta(days=1), "healthy"]
    future = records + [dict(exit=at + pd.Timedelta(days=1), available_at=at + pd.Timedelta(days=1), pnl=-1000)]
    h2 = daily_health(future, start, at + pd.Timedelta(days=2), s.HEALTH_MINIMUM)
    pd.testing.assert_frame_equal(h.loc[:at], h2.loc[:at])


def good_rows():
    return [dict(fold=f, scenario=c, status="VALID", active_closes=7, profit_factor=1.1)
            for f in ("F1", "F2", "F3") for c in ("base", "stress")]


@pytest.mark.parametrize("change,expected", [("none", "RESEARCH_PASS_NOT_PROMOTION"), ("blocked", "BLOCKED"), ("missing", "BLOCKED"), ("duplicate", "BLOCKED"), ("empty", "INSUFFICIENT_EVENTS"), ("pooled", "INSUFFICIENT_EVENTS"), ("pfbase", "FAIL"), ("pfstress", "FAIL")])
def test_frozen_verdict(change, expected):
    rows = good_rows()
    if change == "blocked": rows[0]["status"] = "BLOCKED"
    if change == "missing": rows.pop()
    if change == "duplicate": rows[0] = rows[1]
    if change == "empty": rows[0]["active_closes"] = 0
    if change == "pooled":
        for r in rows: r["active_closes"] = 6
    if change == "pfbase":
        for r in rows:
            if r["scenario"] == "base": r["profit_factor"] = 1.0
    if change == "pfstress":
        for r in rows:
            if r["scenario"] == "stress": r["profit_factor"] = 1.0
    assert s.numerical_verdict(rows)[0] == expected


def test_bootstrap_missing_and_reproducible():
    assert s.descriptive_bootstrap(None, 0)["status"] == "NOT_ESTIMABLE"
    assert s.descriptive_bootstrap(np.zeros(90), 100)["status"] == "NOT_ESTIMABLE"
    r = np.array([.002, -.001] * 45)
    assert s.descriptive_bootstrap(r, 40) == s.descriptive_bootstrap(r, 40)


def test_ablations_change_only_registered_dimension(minutes):
    for p in s.PRIMARY:
        base = build(minutes, p)
        for name in s.ABLATIONS:
            q = replace(p, ablation=name)
            h = build(minutes, q)
            assert h.atr.equals(base.atr)
            if name in ("remove_health", "remove_timeout"):
                assert h.signal.equals(base.signal)
            if name == "remove_band":
                assert (base.signal.ne(0) <= h.signal.ne(0)).all()
