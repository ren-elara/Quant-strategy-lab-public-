"""Synthetic mechanics/causality only: never score the historical BTC cache."""
import numpy as np
import pandas as pd
import pytest

import strategies.class10n2_event_time as s
from strategies.w29_delayed_acceptance import build_features, decision_stream


def fixture(monkeypatch, closes=(99., 101., 102., 103.)):
    idx = pd.date_range("2025-11-01T00:00Z", periods=24, freq="h")
    f = pd.DataFrame(dict(Open=98., High=104., Low=97., Close=99., Volume=110., atr=3.,
        regime="trend_up", broad_regime="trend", vol_bucket="high_vol", vol_percentile=.8,
        ready=True, reference_atr=2., overnight_high=100., overnight_low=90.,
        displacement=.5, body_atr=1., volume_reference=100., setup=False), index=idx)
    f.loc[idx[8:12], "Close"] = list(closes)
    f.loc[idx[12:], "Close"] = 102.
    # Rolling later-hour references deliberately disagree with the 08 freeze.
    f.loc[idx[9:], ["reference_atr", "overnight_high", "overnight_low", "displacement"]] = [50., 150., 80., -2.]
    f.loc[idx[9:], "Open"] = 100.
    monkeypatch.setattr(s, "w29_features", lambda hourly: f.loc[hourly.index].copy())
    return f


@pytest.mark.parametrize("hour", [8, 9, 10, 11])
def test_each_registered_first_escape_and_exact_two_completed_hours(monkeypatch, hour):
    closes = [99.] * 4
    closes[hour-8] = 101.
    f = fixture(monkeypatch, closes)
    got = s.setup_features(f, "A_event_time")
    assert got.index[got.setup].hour.tolist() == [hour]
    row = got.loc[got.setup].iloc[0]
    assert (row.overnight_high, row.overnight_low, row.reference_atr, row.displacement) == (100., 90., 2., .5)
    assert row.session_open == 98.
    # Acceptance only at G=2, independently of intermediate dips.
    got.loc[got.index[hour+2], "Close"] = 101.
    d = s.decision_stream(got, "A_event_time")
    assert d.index[d.candidate].hour.tolist() == [hour+2]
    assert d.index[d.signal.eq(1)].hour.tolist() == [hour+2]
    assert d.loc[d.candidate, "session_open"].iloc[0] == 98.
    assert d.loc[d.candidate, "atr"].iloc[0] == 3.
    assert (d.index[d.candidate][0] + pd.Timedelta(hours=1)).hour == hour+3


def test_first_invalid_body_discards_day_no_second_crossing(monkeypatch):
    f = fixture(monkeypatch)
    f.loc[f.index[9], "Open"] = 100.75  # body .25 < .25*2
    got = s.setup_features(f, "A_event_time")
    assert got.first_above.sum() == 1 and got.first_above_invalid.sum() == 1
    assert not got.setup.any()


def test_first_invalid_direction_discards_day(monkeypatch):
    f = fixture(monkeypatch, (100., 101., 102., 103.))
    f.loc[f.index[7], "Close"] = 101.
    f.loc[f.index[8], "Close"] = 101.
    got = s.setup_features(f, "A_event_time")
    assert not got.setup.any() and got.first_above_invalid.sum() == 1


def test_equal_boundary_does_not_consume_and_equal_body_is_allowed(monkeypatch):
    f = fixture(monkeypatch, (100., 100.5, 102., 103.))
    got = s.setup_features(f, "A_event_time")
    assert got.index[got.setup].hour.tolist() == [9]


def test_no_escape_window_extension(monkeypatch):
    f = fixture(monkeypatch, (99., 99., 99., 99.))
    assert not s.setup_features(f, "A_event_time").setup.any()


def test_displacement_equality_and_rejection(monkeypatch):
    f = fixture(monkeypatch)
    assert s.setup_features(f, "A_event_time").setup.sum() == 1
    f.loc[f.index[8], "displacement"] = .499999
    assert not s.setup_features(f, "A_event_time").setup.any()


def test_acceptance_strict_and_intermediate_dip_allowed(monkeypatch):
    f = fixture(monkeypatch)
    got = s.setup_features(f, "A_event_time")
    got.loc[got.index[10], "Close"] = 90.
    got.loc[got.index[11], "Close"] = 100.2
    assert not s.decision_stream(got, "A_event_time").signal.any()
    got.loc[got.index[11], "Close"] = 100.20001
    assert s.decision_stream(got, "A_event_time").signal.sum() == 1


def test_diagnostic_is_volume_only_at_decision(monkeypatch):
    f = fixture(monkeypatch)
    got = s.setup_features(f, "D_event_volume")
    got.loc[got.index[11], "Volume"] = 99.
    assert not s.decision_stream(got, "D_event_volume").signal.any()
    assert s.decision_stream(got, "A_event_time").signal.sum() == 1
    got.loc[got.index[11], "Volume"] = 100.
    assert s.decision_stream(got, "D_event_volume").signal.sum() == 1


def test_pending_prefix_and_future_invariance(monkeypatch):
    f = fixture(monkeypatch)
    for variant in s.VARIANTS:
        full = s.setup_features(f, variant)
        for n in (9, 10, 11, 12, 14):
            prefix = s.setup_features(f.iloc[:n], variant)
            pd.testing.assert_frame_equal(full.iloc[:n], prefix)
            for b in s.BUFFERS:
                pd.testing.assert_frame_equal(s.decision_stream(full, variant, b).iloc[:n],
                                              s.decision_stream(prefix, variant, b))


def random_hourly():
    idx = pd.date_range("2025-01-01T00:00Z", periods=1100, freq="h")
    rng = np.random.default_rng(101002)
    close = 100. + np.cumsum(rng.normal(0, .3, len(idx)))
    op = np.r_[close[0], close[:-1]]
    return pd.DataFrame(dict(Open=op, High=np.maximum(op, close)+.2,
        Low=np.minimum(op, close)-.2, Close=close, Volume=rng.uniform(100, 200, len(idx))), index=idx)


def test_fixed_clock_matches_inherited_w29_exactly():
    h = random_hourly()
    original = build_features(h)
    control = s.setup_features(h, "A_fixed_clock")
    pd.testing.assert_frame_equal(original, control[original.columns])
    for b in s.BUFFERS:
        a = decision_stream(original, "A_delayed", 2, b)
        c = s.decision_stream(control, "A_fixed_clock", b)
        pd.testing.assert_frame_equal(a, c[a.columns])


def test_real_indicator_future_perturbations_and_prefixes():
    h = random_hourly()
    for variant in s.VARIANTS:
        full = s.setup_features(h, variant)
        for cut in (1001, 1010, 1059):
            changed = h.copy()
            changed.iloc[cut:, :4] *= 1.7
            changed.iloc[cut:, 4] *= 2.9
            other = s.setup_features(changed, variant)
            prefix = s.setup_features(h.iloc[:cut], variant)
            pd.testing.assert_frame_equal(full.iloc[:cut], other.iloc[:cut])
            pd.testing.assert_frame_equal(full.iloc[:cut], prefix)
            for b in s.BUFFERS:
                pd.testing.assert_frame_equal(s.decision_stream(full, variant, b).iloc[:cut],
                                              s.decision_stream(other, variant, b).iloc[:cut])


def test_fold_reset_and_forbidden_delay(monkeypatch):
    f = fixture(monkeypatch)
    d = s.decision_stream(s.setup_features(f, "A_event_time"), "A_event_time")
    reset = s.require_oos_session(d, "2025-11-01T10:00Z", "2025-11-02T00:00Z")
    assert not reset.candidate.any() and not reset.signal.any()
    with pytest.raises(ValueError):
        s.decision_stream(s.setup_features(f, "A_event_time"), "A_event_time", delay=3)
