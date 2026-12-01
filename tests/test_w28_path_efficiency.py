import numpy as np
import pandas as pd
import pytest

from strategies.w28_path_efficiency import (
    VARIANTS, aggregate_completed_hours, build_features, path_efficiency, signal_frame,
)


def minutes(hours=723):
    n = hours * 60
    idx = pd.date_range("2025-01-01", periods=n, freq="min", tz="UTC")
    t = np.arange(n)
    # Small deterministic non-monotonic path with changing signed hourly drift.
    close = 50_000 * np.exp(0.000006 * t + 0.00012 * np.sin(t * .19))
    op = np.r_[close[0] * (1 - .00003), close[:-1]]
    frame = pd.DataFrame({"Open": op, "High": np.maximum(op, close) * 1.00002,
                          "Low": np.minimum(op, close) * .99998, "Close": close,
                          "Volume": np.full(n, 1.0)}, index=idx)
    return frame


def test_full_hour_aggregation_and_path_ratio_reconcile():
    m = minutes(2)
    h = aggregate_completed_hours(m)
    per = path_efficiency(m, h)
    assert len(h) == 2
    assert per.between(0, 1).all()
    assert np.allclose(h.Close.iloc[-1], m.Close.iloc[-1])


def test_partial_hour_is_rejected():
    with pytest.raises(ValueError, match="gaps|complete"):
        aggregate_completed_hours(minutes(2).iloc[:-1])


def test_prefix_and_future_perturbation_do_not_change_earlier_features_or_signals():
    m = minutes(722)
    full = build_features(m)
    cut_hours = 721
    cut = cut_hours * 60
    prefix = build_features(m.iloc[:cut])
    pd.testing.assert_frame_equal(full.iloc[:cut_hours], prefix)
    changed = m.copy()
    changed.iloc[cut:, :4] = changed.iloc[cut:, :4] * 1.4
    altered = build_features(changed)
    pd.testing.assert_frame_equal(full.iloc[:cut_hours], altered.iloc[:cut_hours])
    for variant in VARIANTS:
        sig = signal_frame(full, variant, .8)
        sig_prefix = signal_frame(prefix, variant, .8)
        sig_changed = signal_frame(altered, variant, .8)
        pd.testing.assert_frame_equal(sig.iloc[:cut_hours], sig_prefix)
        pd.testing.assert_frame_equal(sig.iloc[:cut_hours], sig_changed.iloc[:cut_hours])


def test_threshold_uses_prior_720_completed_hours_and_current_is_excluded():
    idx = pd.date_range("2025-01-01", periods=722, freq="h", tz="UTC")
    f = pd.DataFrame({"per": np.r_[np.full(721, .2), .99], "return": np.ones(722) * .01,
        "regime": "chop_lowvol", "broad_regime": "chop", "vol_bucket": "low_vol",
        "vol_percentile": .3}, index=idx)
    sig = signal_frame(f, VARIANTS[0], .8)
    # First eligible threshold at row 720 uses rows 0..719; row 721 threshold also excludes itself.
    assert sig.reference.iloc[720] == pytest.approx(.2)
    assert sig.reference.iloc[721] == pytest.approx(.2)
    assert sig.signal.iloc[721] == 1
