import numpy as np
import pandas as pd
import pytest

from indicators.causal import adx
from indicators.regime import classify_regime


@pytest.fixture
def candles():
    rng = np.random.default_rng(731)
    close = 100 * np.exp(np.cumsum(rng.normal(0, .012, 1000)))
    return pd.DataFrame({"High": close + 1, "Low": close - 1, "Close": close},
                        index=pd.date_range("2025-01-01", periods=len(close), freq="h", tz="UTC"))


def classify(df, **kwargs):
    return classify_regime(df.High, df.Low, df.Close, **kwargs)


def assert_same(a, b):
    pd.testing.assert_frame_equal(a, b, check_exact=False, rtol=1e-10, atol=1e-10)


def test_prefix_invariance_and_future_perturbation(candles):
    full = classify(candles)
    for n in [0, 1, 14, 27, 96, 200, 743, 744, 745, 899, 1000]:
        assert_same(classify(candles.iloc[:n]), full.iloc[:n])
    perturbed = candles.copy()
    perturbed.iloc[850:] *= 10
    assert_same(classify(perturbed).iloc[:850], full.iloc[:850])
    assert full.regime.iloc[:744].isna().all()
    assert full.regime.iloc[744:].notna().all()
    assert full.vol_percentile.dropna().between(0, 1).all()
    pd.testing.assert_series_equal(full.adx, adx(candles.High, candles.Low, candles.Close), check_names=False)


@pytest.mark.parametrize("direction,label", [(1, "trend_up"), (-1, "trend_down")])
def test_trend_direction_and_threshold_equality(direction, label):
    close = pd.Series(200. + direction * np.arange(100))
    result = classify_regime(close + 1, close - 1, close, adx_period=3,
                             adx_threshold=100, vol_window=3, percentile_window=5)
    assert result.regime.dropna().eq(label).all()
    assert result.regime.notna().any()


def test_chop_labels_and_historical_percentile(candles):
    # ADX below 100 on this two-sided sample forces the chop branch.
    result = classify(candles, adx_threshold=100, vol_window=8, percentile_window=20)
    assert set(result.regime.dropna()) == {"chop_lowvol", "chop_highvol"}
    for i in range(28, len(candles)):
        prior = result.realized_vol.iloc[i - 20:i]
        expected = float((prior < result.realized_vol.iloc[i]).mean())
        assert result.vol_percentile.iloc[i] == pytest.approx(expected)
        expected_label = "chop_highvol" if expected >= .75 else "chop_lowvol"
        assert result.regime.iloc[i] == expected_label


def test_flat_prices_ties_and_warmup():
    close = pd.Series(np.full(50, 100.))
    result = classify_regime(close + 1, close - 1, close, adx_period=3,
                             vol_window=3, percentile_window=5)
    assert result.regime.iloc[:8].isna().all()
    assert result.realized_vol.iloc[3:].eq(0).all()
    assert result.vol_percentile.iloc[8:].eq(0).all()
    assert result.regime.iloc[8:].eq("chop_lowvol").all()
    zero_range = classify_regime(close, close, close, adx_period=3,
                                 vol_window=3, percentile_window=5)
    assert zero_range.regime.isna().all()


@pytest.mark.parametrize("kwargs", [
    {"adx_period": 0}, {"adx_period": True}, {"vol_window": 1},
    {"percentile_window": 0}, {"percentile_window": 2.5},
    {"adx_threshold": 0}, {"adx_threshold": np.nan}, {"adx_threshold": 101},
    {"highvol_percentile": 0}, {"highvol_percentile": 1.1},
])
def test_invalid_parameters(candles, kwargs):
    with pytest.raises(ValueError):
        classify(candles, **kwargs)


def test_invalid_candles(candles):
    with pytest.raises(ValueError, match="identical indexes"):
        classify_regime(candles.High.iloc[1:], candles.Low, candles.Close)
    for bad in [candles.iloc[::-1], pd.concat([candles, candles.iloc[:1]]),
                candles.assign(Close=0.), candles.assign(High=candles.Close - 1),
                candles.assign(Low=np.nan)]:
        with pytest.raises(ValueError):
            classify(bad)
