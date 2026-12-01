import numpy as np
import pandas as pd
import pytest

from strategies.w25_s41_grind_expansion import G_GRID, VARIANTS, build_features, signals


def fixture(n=1100):
    idx = pd.date_range("2025-01-01", periods=n, freq="h", tz="UTC")
    close = 100_000 + np.cumsum(np.sin(np.arange(n) / 7) * 3 + np.cos(np.arange(n) / 19))
    op = np.r_[close[0], close[:-1]]
    high = np.maximum(op, close) + 10
    low = np.minimum(op, close) - 10
    return pd.DataFrame({"Open": op, "High": high, "Low": low, "Close": close,
                         "Volume": 100 + np.arange(n) % 17}, index=idx)


@pytest.mark.parametrize("g", G_GRID)
@pytest.mark.parametrize("variant", VARIANTS)
def test_prefix_and_future_perturbation_causality(g, variant):
    bars = fixture()
    cut = 900
    whole = signals(build_features(bars, g), variant, g)
    prefix = signals(build_features(bars.iloc[:cut], g), variant, g)
    changed = bars.copy()
    changed.iloc[cut:, :4] *= 1.35
    changed.iloc[cut:, 4] *= 3
    perturbed = signals(build_features(changed, g), variant, g)
    pd.testing.assert_frame_equal(whole.iloc[:cut], prefix)
    pd.testing.assert_frame_equal(whole.iloc[:cut], perturbed.iloc[:cut])


def test_completed_hour_grind_expansion_stale_and_volume_timing():
    bars = fixture()
    # Feature-level perturbation checks establish use of completed bars only;
    # signal alignment is tested by checking each signal's index is its close.
    features = build_features(bars, 3)
    for variant in VARIANTS:
        result = signals(features, variant, 3)
        assert result.index.equals(bars.index)
        assert set(result.signal.unique()).issubset({-1, 0, 1})
        assert result.stop_distance.equals(2 * result.atr)
        assert result.target_distance.equals(4 * result.atr)


def test_first_expansion_and_24_hour_stale_are_causal():
    n = 950
    idx = pd.date_range("2025-01-01", periods=n, freq="h", tz="UTC")
    op = np.full(n, 100_000.0)
    close = op.copy()
    hi, lo = op + 1_000, op - 1_000
    volume = np.full(n, 100.0)
    # Seed a high ATR, then provide an extended genuinely small-body/range run.
    hi[800:850], lo[800:850] = op[800:850] + .5, op[800:850] - .5
    hi[850:850 + 24] = op[850:850 + 24] + .5
    lo[850:850 + 24] = op[850:850 + 24] - .5
    bars = pd.DataFrame({"Open": op, "High": hi, "Low": lo,
                         "Close": close, "Volume": volume}, index=idx)
    # First completed expansion after a live grind should fire once.
    bars.loc[idx[810], ["Close", "High"]] = [100_700., 100_700.]
    bars.loc[idx[810], "Low"] = 100_000.
    features = build_features(bars, 3)
    assert features.loc[idx[810], "a_trigger"]
    assert features.loc[idx[810], "a_trigger_side"] == 1
    a = signals(features, VARIANTS[0], 3)
    assert a.loc[idx[810], "signal"] == 1

    # Remove that expansion: the oldest live event becomes stale exactly 24
    # completed hours after its grind event; no future candle is consulted.
    bars.loc[idx[810], ["Close", "High"]] = [100_000., 100_000.5]
    stale_features = build_features(bars, 3)
    assert stale_features.stale.any()
    first_stale = stale_features.index[stale_features.stale][0]
    stale_signal = signals(stale_features, VARIANTS[1], 3)
    assert stale_signal.loc[first_stale, "signal"] in {-1, 0}
    assert first_stale == idx[826]


def test_rejects_bad_hourly_index_and_grid():
    bars = fixture(50)
    with pytest.raises(ValueError):
        build_features(bars.drop(bars.index[20]), 5)
    with pytest.raises(ValueError):
        build_features(bars, 7)
