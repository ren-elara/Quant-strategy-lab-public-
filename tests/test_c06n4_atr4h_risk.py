import numpy as np
import pandas as pd
import pytest

from strategies.c06n3_maker_acceptance import build_signal as build_c06n3_signal
from strategies.c06n3_maker_acceptance import features as c06n3_features
from strategies.c06n4_atr4h_risk import (
    aggregate_complete_minutes,
    build_c06n4_signal,
    completed_atr_asof_hourly,
    engine_view,
    risk_atr_from_minutes,
)


def minute_fixture(hours=96):
    index = pd.date_range("2026-01-01T00:00:00Z", periods=hours * 60, freq="min")
    close = 100.0 + np.arange(len(index), dtype=float) * 0.01
    return pd.DataFrame({
        "Open": close - 0.002,
        "High": close + 0.01,
        "Low": close - 0.01,
        "Close": close,
        "Volume": np.full(len(index), 2.0),
    }, index=index)


def hourly_from_minutes(minute):
    return aggregate_complete_minutes(minute, 1)


def test_minute_aggregation_uses_complete_utc_bars_only():
    minute = minute_fixture(9).iloc[:-31]
    four_hour = aggregate_complete_minutes(minute, 4)
    assert four_hour.index.tolist() == [
        pd.Timestamp("2026-01-01T00:00:00Z"),
        pd.Timestamp("2026-01-01T04:00:00Z"),
    ]
    assert four_hour.iloc[0].Open == minute.iloc[0].Open
    assert four_hour.iloc[0].Close == minute.iloc[239].Close
    assert four_hour.iloc[0].High == minute.iloc[:240].High.max()
    assert four_hour.iloc[0].Low == minute.iloc[:240].Low.min()


def test_minute_aggregation_rejects_a_gap_instead_of_filling_it():
    minute = minute_fixture(8).drop(index=pd.Timestamp("2026-01-01T03:17:00Z"))
    with pytest.raises(ValueError, match="contiguous"):
        aggregate_complete_minutes(minute, 4)


def test_higher_timeframe_atr_appears_only_at_bar_close_availability():
    minute = minute_fixture(20)
    hourly = hourly_from_minutes(minute)
    bars = aggregate_complete_minutes(minute, 4)
    mapped = completed_atr_asof_hourly(hourly, bars, 4, period=1)
    first_close_available = pd.Timestamp("2026-01-01T04:00:00Z")
    assert mapped.loc["2026-01-01T02:00:00Z":"2026-01-01T02:00:00Z"].isna().all()
    assert mapped.loc[first_close_available - pd.Timedelta(hours=1)] == pytest.approx(
        bars.iloc[0].High - bars.iloc[0].Low
    )
    assert mapped.loc[first_close_available] == pytest.approx(
        bars.iloc[0].High - bars.iloc[0].Low
    )


def test_future_suffix_perturbation_cannot_change_prior_risk_atr():
    minute = minute_fixture(48)
    hourly = hourly_from_minutes(minute)
    baseline = risk_atr_from_minutes(hourly, minute, 4, 3)
    cut = 30 * 60
    altered = minute.copy()
    altered.iloc[cut:, altered.columns.get_indexer(["Open", "High", "Low", "Close"])] *= 1.7
    perturbed = risk_atr_from_minutes(hourly, altered, 4, 3)
    first_affected_decision = altered.index[cut] - pd.Timedelta(hours=1)
    before = hourly.index < first_affected_decision
    pd.testing.assert_series_equal(baseline.loc[before], perturbed.loc[before])


def test_hourly_control_signal_matches_c06n3_b_on_engine_contract():
    minute = minute_fixture(1200)
    hourly = hourly_from_minutes(minute)
    hourly_atr = risk_atr_from_minutes(hourly, minute, 1, 14)
    score_start = pd.Timestamp("2026-02-01T00:00:00Z")
    original = build_c06n3_signal(hourly, "B_retest_maker", score_start=score_start)
    adapted = build_c06n4_signal(hourly, hourly_atr, score_start)
    pd.testing.assert_frame_equal(engine_view(original), engine_view(adapted), check_exact=True)
    pd.testing.assert_series_equal(original.origin_atr, adapted.origin_atr, check_exact=True)


def test_c06n4_rejects_misaligned_risk_atr_and_preserves_origin_atr():
    minute = minute_fixture(1200)
    hourly = hourly_from_minutes(minute)
    hourly_atr = risk_atr_from_minutes(hourly, minute, 1, 14)
    shifted = hourly_atr.copy()
    shifted.index = shifted.index + pd.Timedelta(hours=1)
    with pytest.raises(ValueError, match="align exactly"):
        build_c06n4_signal(hourly, shifted, pd.Timestamp("2026-02-01T00:00:00Z"))
    adapted = build_c06n4_signal(hourly, hourly_atr, pd.Timestamp("2026-02-01T00:00:00Z"))
    hourly_features = c06n3_features(hourly)
    mask = adapted.origin_atr.notna()
    pd.testing.assert_series_equal(adapted.loc[mask, "origin_atr"],
                                   hourly_features.loc[mask, "atr"],
                                   check_names=False)
