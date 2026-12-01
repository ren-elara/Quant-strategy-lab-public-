import numpy as np
import pandas as pd
import pytest

from pricing.edge import EdgeConfig, build_signal, quarter_kelly, scan


def candles(direction=-1):
    close = 100 * np.exp(np.r_[np.zeros(100), direction * .002 * np.arange(1, 301)])
    return pd.DataFrame({'Open': close, 'High': close*1.001, 'Low': close*.999,
                         'Close': close, 'Volume': 1.},
        index=pd.date_range('2025-01-01', periods=len(close), freq='min', tz='UTC'))


@pytest.mark.parametrize('horizon', ['15m', '1h', '4h'])
@pytest.mark.parametrize('direction', [-1, 1])
def test_causal_signals_future_perturbation_and_real_candidates(horizon, direction):
    frame = candles(direction)
    config = EdgeConfig(horizon=horizon)
    full = build_signal(frame, config)
    assert full.signal.ne(0).any()
    assert set(full.loc[full.signal.ne(0), 'signal']) == {-direction}
    for end in (60, 61, 150, 250):
        pd.testing.assert_frame_equal(full.iloc[:end], build_signal(frame.iloc[:end], config))
        changed = frame.copy()
        changed.iloc[end:, :4] *= np.arange(1, len(frame)-end+1)[:, None] * 3
        pd.testing.assert_frame_equal(full.iloc[:end], build_signal(changed, config).iloc[:end])
    chosen = full.loc[full.signal.ne(0)]
    assert chosen.edge.ge(chosen.edge_threshold).all()
    assert chosen.edge_threshold.ge(.03).all()
    assert chosen.equity_fraction.between(0, .03).all()
    assert chosen.conservative_probability.le(.95).all()
    assert (chosen.edge_threshold >= .05*chosen.normalized_fair_value).all()
    assert chosen.max_hold_minutes.eq({'15m': 15, '1h': 60, '4h': 240}[horizon]).all()


def test_flat_history_has_no_fabricated_edge_and_prior_only_anchor():
    frame = candles().assign(Open=100., High=100., Low=100., Close=100.)
    assert not build_signal(frame).signal.any()
    assert scan(frame) == []
    frame = candles()
    changed = frame.copy()
    changed.loc[frame.index[200], 'Close'] *= 2
    before, after = build_signal(frame), build_signal(changed)
    assert before.anchor.iloc[200] == after.anchor.iloc[200]
    assert before.anchor.iloc[201] != after.anchor.iloc[201]


def test_scan_live_incomplete_bar_never_used():
    frame = candles()
    as_of = frame.index[-1] + pd.Timedelta(seconds=30)
    assert scan(frame, as_of=as_of) == scan(frame.iloc[:-1])
    candidates = scan(frame)
    assert len(candidates) == 3
    for row in candidates:
        assert row['symbol'] == 'BTC-USDT'
        assert row['available_at'] == (frame.index[-1] + pd.Timedelta(minutes=1)).isoformat()
        assert row['edge_units'] == 'fraction_of_anchor'
    assert scan(frame.iloc[:0]) == []
    assert scan(frame, min_edge=100) == []
    with pytest.raises(ValueError):
        scan(frame, as_of='2025-01-01')


def test_quarter_kelly_exact_cap_and_rejections():
    np.testing.assert_allclose(quarter_kelly([.4, .5, .52, .95]), [0, 0, .01, .03])
    assert quarter_kelly(.6, payoff_ratio=2, cap=.02) == .02
    for kwargs in ({'probability': np.nan}, {'probability': 1.1},
                   {'probability': .6, 'cap': .04}, {'probability': .6, 'payoff_ratio': 0}):
        with pytest.raises(ValueError):
            quarter_kelly(**kwargs)
    for kwargs in ({'horizon': '5m'}, {'min_edge': -1}, {'relative_edge': np.nan},
                   {'max_equity_fraction': .04}, {'strike_sigma': 0}):
        with pytest.raises(ValueError):
            EdgeConfig(**kwargs)
