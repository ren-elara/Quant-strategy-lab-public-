"""Causal signal and small-account contract checks for the slot-2 variants."""
import importlib

import numpy as np
import pandas as pd
import pytest

from portfolio.small_account import SmallAccountModel

s25 = importlib.import_module("strategies.25_15m_vol_term_breakouts")
s26 = importlib.import_module("strategies.26_15m_vol_term_reversals")


def bars(n=7000):
    rng = np.random.default_rng(1826)
    index = pd.date_range("2025-01-01", periods=n, freq="15min", tz="UTC")
    close = 100_000. * np.exp(np.cumsum(rng.normal(0, .002, n)))
    previous = np.r_[close[0], close[:-1]]
    return pd.DataFrame({
        "Open": previous,
        "High": np.maximum(previous, close) * 1.001,
        "Low": np.minimum(previous, close) * .999,
        "Close": close,
        "Volume": 1.,
    }, index=index)


def regime_context(df):
    index = pd.date_range(df.index[0].floor("h"),
                          df.index[-1].ceil("h") + pd.Timedelta(hours=1), freq="h")
    return pd.Series("trend_up", index=index, dtype="string")


@pytest.mark.parametrize("module,variant", [
    (s25, "compressed_term_structure"),
    (s25, "vol_of_vol_expansion"),
    (s26, "elevated_relative_vol_chop_reversal"),
    (s26, "middle_percentile_rv_reversal_timing"),
])
def test_variant_is_prefix_causal_under_future_price_and_regime_changes(module, variant):
    frame = bars()
    regime = regime_context(frame)
    cutoff = 6500
    kwargs = {"regime": regime, "health": True, "frequency": True,
              "round_trip_cost": 0.}
    full = module.build_signal_variant(frame, variant, **kwargs)

    changed = frame.copy()
    changed.iloc[cutoff:, changed.columns.get_loc("Close")] *= 1.5
    changed.iloc[cutoff:, changed.columns.get_loc("Open")] *= 1.5
    changed.iloc[cutoff:, changed.columns.get_loc("High")] *= 1.5
    changed.iloc[cutoff:, changed.columns.get_loc("Low")] *= 1.5
    changed_regime = regime.copy()
    changed_regime.loc[changed_regime.index >= frame.index[cutoff]] = "trend_down"
    altered = module.build_signal_variant(
        changed, variant, **(kwargs | {"regime": changed_regime}))

    pd.testing.assert_frame_equal(full.iloc[:cutoff], altered.iloc[:cutoff])


def test_variants_fail_closed_without_prospective_masks():
    frame = bars(3200)
    regime = regime_context(frame)
    assert s25.build_signal_variant(
        frame, "compressed_term_structure", regime=regime,
        health=None, frequency=True, round_trip_cost=0.).signal.eq(0).all()
    assert s26.build_signal_variant(
        frame, "middle_percentile_rv_reversal_timing", regime=regime,
        health=True, frequency=None, round_trip_cost=0.).signal.eq(0).all()


def test_registered_small_account_size_and_spot_short_feasibility():
    model = SmallAccountModel(risk_fraction=.0025, notional_cap=.60,
                              reserve_fraction=.01)
    assert model.size(1000., 100000., 2000., research=True).feasible
    assert not model.size(10., 100000., 2000., research=True).feasible
    assert model.size(1000., 100000., 2000., direction=-1,
                      research=True).reason == "spot-short-no-borrow"


def test_fixed_variant_registry_matches_preregistered_thresholds():
    assert s25.PARAMETERS_BY_VARIANT["compressed_term_structure"]["rv_ratio_max"] == .80
    assert s25.PARAMETERS_BY_VARIANT["vol_of_vol_expansion"]["vov_prior_percentile"] == .90
    assert s26.PARAMETERS_BY_VARIANT["elevated_relative_vol_chop_reversal"]["rv_ratio_min"] == 1.50
    assert s26.PARAMETERS_BY_VARIANT["middle_percentile_rv_reversal_timing"]["rv_lower_quantile"] == .25
    assert s26.PARAMETERS_BY_VARIANT["middle_percentile_rv_reversal_timing"]["rv_upper_quantile"] == .75
