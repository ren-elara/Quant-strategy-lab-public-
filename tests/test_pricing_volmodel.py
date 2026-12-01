import json

import numpy as np
import pandas as pd
import pytest

from pricing.volmodel import VolatilityModel, volatility_frame


def candles(n=360):
    rng = np.random.default_rng(411)
    close = 100 * np.exp(np.cumsum(rng.normal(0, .001, n)))
    index = pd.date_range('2025-01-01', periods=n, freq='min', tz='UTC')
    return pd.DataFrame({'Close': close}, index=index)


def test_prefix_and_future_perturbation_every_output():
    frame = candles()
    full = volatility_frame(frame)
    for boundary in (1, 6, 60, 61, 123, 300):
        pd.testing.assert_frame_equal(full.iloc[:boundary], volatility_frame(frame.iloc[:boundary]))
        future = frame.copy()
        future.iloc[boundary:, 0] *= np.linspace(10, 100, len(frame) - boundary)
        pd.testing.assert_frame_equal(full.iloc[:boundary], volatility_frame(future).iloc[:boundary])


def test_serialized_restart_exact_and_recent_candle_warm_start():
    frame = candles()
    full = volatility_frame(frame)
    model = VolatilityModel.warm_start(frame.iloc[:200])
    model = VolatilityModel.from_state(json.loads(json.dumps(model.state_dict())))
    continued = volatility_frame(frame.iloc[200:], model=model)
    pd.testing.assert_frame_equal(full.iloc[200:], continued)
    as_of = frame.index[200] + pd.Timedelta(seconds=30)
    warm = VolatilityModel.warm_start(frame, as_of=as_of)
    assert warm.state_dict() == VolatilityModel.warm_start(frame.iloc[:200]).state_dict()


def test_ready_floor_half_lives_and_units():
    frame = candles(100)
    frame.Close = 100 * np.exp(np.arange(100) * .001)
    result = volatility_frame(frame)
    assert not result.ready.iloc[:60].any()
    assert result.ready.iloc[60:].all()
    assert result.sigma_1h.iloc[60] == pytest.approx(.001 * np.sqrt(60))
    assert result.short_variance.iloc[-1] == pytest.approx(1e-6)
    flat = frame.assign(Close=100.)
    assert (volatility_frame(flat).sigma_1h.iloc[60:] > 0).all()
    model = VolatilityModel.warm_start(frame.iloc[:80])
    before = model.snapshot()
    next_close = frame.Close.iloc[79] * np.exp(.002)
    after = model.update(next_close, frame.index[80])
    for key, half in [('short_variance', 30), ('medium_variance', 300), ('long_variance', 3600)]:
        assert after[key] == pytest.approx(before[key] + (1 - 2**(-60/half)) * (4e-6 - before[key]))


def test_burst_uses_prior_baseline_then_fades_over_two_minutes():
    frame = candles(100)
    frame.Close = 100 * np.exp(np.arange(100) * .0001)
    model = VolatilityModel.warm_start(frame.iloc[:80])
    ordinary = model.snapshot()
    event = model.update(frame.Close.iloc[79] * np.exp(.02), frame.index[80])
    assert event['burst_variance'] == pytest.approx(.02**2)
    assert event['sigma_15m'] > ordinary['sigma_15m'] * 10
    close = model.previous_close
    for i in (81, 82):
        model.update(close, frame.index[i])
    assert model.burst_variance == pytest.approx(event['burst_variance'] / 2)
    assert model.snapshot()['sigma_15m'] < event['sigma_15m']


@pytest.mark.parametrize('bad', ['duplicate', 'gap', 'naive', 'negative', 'nan', 'unsorted'])
def test_invalid_candles_rejected(bad):
    frame = candles(80)
    if bad == 'duplicate':
        frame.index = pd.DatetimeIndex([frame.index[0], *frame.index[:-1]])
    elif bad == 'gap':
        frame = frame.drop(frame.index[20])
    elif bad == 'naive':
        frame.index = frame.index.tz_localize(None)
    elif bad == 'negative':
        frame.iloc[10, 0] = -1
    elif bad == 'nan':
        frame.iloc[10, 0] = np.nan
    else:
        frame = frame.iloc[::-1]
    with pytest.raises(ValueError):
        volatility_frame(frame)


def test_state_and_incremental_update_validation():
    frame = candles()
    model = VolatilityModel.warm_start(frame.iloc[:90])
    with pytest.raises(ValueError):
        model.update(frame.Close.iloc[90], frame.index[89])
    with pytest.raises(ValueError):
        VolatilityModel.from_state({**model.state_dict(), 'short_variance': -1})
    with pytest.raises(ValueError):
        VolatilityModel.warm_start(frame, as_of='2025-01-01')
    result = volatility_frame(frame.iloc[:0])
    assert result.empty and 'sigma_1h' in result
