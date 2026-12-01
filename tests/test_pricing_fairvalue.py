import math

import numpy as np
import pytest

from pricing.fairvalue import conservative_price, conservative_probability, probability_band


@pytest.mark.parametrize('direction', [-1, 1])
@pytest.mark.parametrize('anchor', [80., 100., 120.])
def test_continuous_band_minimum_matches_dense_grid(direction, anchor):
    spot, sigma, strike = 100., .1, .5
    got = conservative_probability(spot, sigma, anchor=anchor, direction=direction, strike_sigma=strike)
    z = direction * math.log(anchor/spot) / sigma - strike
    expected = min(.95, min(.5 * math.erfc(-z / factor / math.sqrt(2))
                            for factor in np.linspace(.85, 1.15, 1001)))
    assert got == pytest.approx(expected)
    assert got <= probability_band(spot, anchor, sigma, direction=direction).min()


def test_direction_symmetry_strike_units_confidence_cap_and_zero_drift():
    p = conservative_probability(100, .1, direction=1)
    assert p == conservative_probability(100, .1, direction=-1)
    assert p < .5
    assert conservative_probability(100, .1, strike_sigma=0) == .5
    assert conservative_probability(100, .1, anchor=1000) == .95
    assert conservative_probability(100, .1, anchor=110, strike_sigma=1) < conservative_probability(100, .1, anchor=110)
    # Higher volatility is NOT always the conservative endpoint.
    low_strike = probability_band(100, 120, .1)
    high_strike = probability_band(100, 80, .1)
    assert low_strike[-1] < low_strike[0]
    assert high_strike[0] < high_strike[-1]


def test_vector_and_price_are_separate_objects():
    result = conservative_probability([100, 101], [.1, .1], anchor=110)
    assert result.shape == (2,)
    assert result[0] > result[1]
    assert conservative_price(100, .1, 1) == pytest.approx(100 * math.exp(-.015))
    assert conservative_price(100, .1, -1) > 100


@pytest.mark.parametrize('kwargs', [dict(spot=0, sigma=.1), dict(spot=100, sigma=0),
    dict(spot=100, sigma=np.nan), dict(spot=100, sigma=.1, anchor=-100),
    dict(spot=100, sigma=.1, direction=0), dict(spot=100, sigma=.1, strike_sigma=-1),
    dict(spot=100, sigma=.1, horizon='2h')])
def test_invalid_probability_inputs(kwargs):
    with pytest.raises(ValueError):
        conservative_probability(**kwargs)
