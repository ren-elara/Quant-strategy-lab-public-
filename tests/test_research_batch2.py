"""Batch-2 live-context causality, exact frozen entries and execution guards."""
import importlib

import numpy as np
import pandas as pd
import pytest

from backtest.runner import execution_signals, simulate
from indicators.causal import (bollinger, donchian, ema, rsi, sma, true_range)
from strategies.multitimeframe import shared_regime

NAMES = [
    '13_hourly_short_channel_breakout', '14_hourly_broad_trend_state',
    '15_hourly_volatility_momentum_proxy', '16_ny_open_range_breakout',
    '17_4h_one_day_momentum', '18_hourly_bollinger_chop_reversal',
    '19_hourly_shallow_rsi_pullback', '20_hourly_range_expansion_momentum']
MODULES = [importlib.import_module('strategies.' + name) for name in NAMES]
MINUTES = {'15m': 15, '1h': 60, '4h': 240}


@pytest.fixture(scope='module')
def frames():
    rng = np.random.default_rng(1202)
    index = pd.date_range('2025-01-01', periods=12000, freq='15min', tz='UTC')
    close = 100 * np.exp(np.cumsum(rng.normal(0, .006, len(index))))
    op = np.r_[close[0], close[:-1]]
    candles = pd.DataFrame({'Open': op, 'High': np.maximum(op, close) * 1.002,
                            'Low': np.minimum(op, close) * .998, 'Close': close,
                            'Volume': 1.}, index=index)
    agg = {'Open': 'first', 'High': 'max', 'Low': 'min', 'Close': 'last', 'Volume': 'sum'}
    return {'15m': candles, '1h': candles.resample('1h').agg(agg),
            '4h': candles.resample('4h').agg(agg)}


def supplied(df, label='chop_highvol'):
    # Last hourly row cannot leak into earlier 15m/4h decisions.
    index = pd.date_range(df.index[0].floor('h'), df.index[-1].ceil('4h'), freq='h')
    return dict(regime=pd.Series(label, index=index, dtype='string'),
                health=True, frequency=True, round_trip_cost=0.)


@pytest.mark.parametrize('module', MODULES, ids=NAMES)
def test_real_context_prefix_and_future_perturbation(frames, module):
    interval = module.DECISION_TIMEFRAME
    full = module.build_signal(frames[interval], timeframes=frames, health=True,
                               frequency=True, round_trip_cost=0.)
    # Regime really ready; some real entries, unlike absent-mask-only tests.
    assert full.regime.notna().sum() > 100
    assert full.signal.ne(0).any()
    for boundary in [frames['1h'].index[900], frames['1h'].index[2100]]:
        past = {key: frame.loc[frame.index + pd.Timedelta(minutes=MINUTES[key]) <= boundary]
                for key, frame in frames.items()}
        actual = module.build_signal(past[interval], timeframes=past, health=True,
                                     frequency=True, round_trip_cost=0.)
        pd.testing.assert_frame_equal(full.loc[actual.index], actual)
        changed = {key: frame.copy() for key, frame in frames.items()}
        for key, frame in changed.items():
            frame.loc[frame.index + pd.Timedelta(minutes=MINUTES[key]) > boundary,
                      ['Open', 'High', 'Low', 'Close']] *= 7
        mutated = module.build_signal(changed[interval], timeframes=changed,
                                      health=True, frequency=True, round_trip_cost=0.)
        pd.testing.assert_frame_equal(full.loc[actual.index], mutated.loc[actual.index])


@pytest.mark.parametrize('module', MODULES, ids=NAMES)
def test_exact_rules_and_fixed_risk(frames, module):
    df = frames[module.DECISION_TIMEFRAME]
    out = module.build_signal(df, **supplied(df))
    number = int(module.__name__.split('.')[-1][:2])
    c = df.Close
    if number == 13:
        channel, exits = donchian(df.High, df.Low, 6), donchian(df.High, df.Low, 3)
        long, short = c > channel.upper, c < channel.lower
        xl, xs = c < exits.lower, c > exits.upper
    elif number == 14:
        fast, slow, m = ema(c, 8), ema(c, 24), c / c.shift(3) - 1
        long, short = (fast > slow) & (c > fast) & (m > 0), (fast < slow) & (c < fast) & (m < 0)
        xl, xs = (c < slow) | (m <= 0), (c > slow) | (m >= 0)
    elif number == 15:
        ret = np.log(c).diff()
        fast, slow, m = ret.rolling(6).std(ddof=0), ret.rolling(24).std(ddof=0), c / c.shift(6) - 1
        long, short = (fast > slow) & (m > 0), (fast > slow) & (m < 0)
        xl, xs = (m <= 0) | (fast <= slow), (m >= 0) | (fast <= slow)
    elif number == 16:
        local = df.index.tz_convert('America/New_York')
        high, low = pd.Series(np.nan, index=df.index), pd.Series(np.nan, index=df.index)
        # Independent past-slice implementation, no future daily aggregation.
        for day in pd.unique(local.date):
            indices = np.flatnonzero(local.date == day)
            opening = [i for i in indices if local[i].strftime('%H:%M') in ('09:30', '09:45')]
            if len(opening) == 2:
                later = [i for i in indices if i >= opening[-1]]
                high.iloc[later] = df.High.iloc[opening].max()
                low.iloc[later] = df.Low.iloc[opening].min()
        end = (df.index + pd.Timedelta(minutes=15)).tz_convert('America/New_York')
        clock = end.hour * 60 + end.minute
        window = (end.day_of_week < 5) & (clock >= 615) & (clock <= 720)
        long, short = (c > high) & window, (c < low) & window
        xl, xs = c < low, c > high
    elif number == 17:
        mean, m = sma(c, 12), c / c.shift(6) - 1
        long, short = (c > mean) & (m > 0), (c < mean) & (m < 0)
        xl, xs = (m <= 0) | (c < mean), (m >= 0) | (c > mean)
    elif number == 18:
        band = bollinger(c, 20, 1.5)
        long, short = c < band.lower, c > band.upper
        xl, xs = c >= band.middle, c <= band.middle
    elif number == 19:
        mean, strength = ema(c, 48), rsi(c, 14)
        long, short = (c > mean) & (strength < 45), (c < mean) & (strength > 55)
        xl, xs = (strength >= 55) | (c < mean), (strength <= 45) | (c > mean)
    else:
        tr = true_range(df.High, df.Low, c)
        threshold, previous = tr.shift(1).rolling(12).median(), c.shift(1)
        long, short = (tr > threshold) & (c > previous), (tr > threshold) & (c < previous)
        xl, xs = c < previous, c > previous
    expected = pd.Series(0, index=df.index, name='signal')
    expected.loc[long & out.eligible_long] = 1
    expected.loc[short & out.eligible_short] = -1
    pd.testing.assert_series_equal(out.signal, expected)
    pd.testing.assert_series_equal(out.close_long, xl.fillna(False), check_names=False)
    pd.testing.assert_series_equal(out.close_short, xs.fillna(False), check_names=False)
    p = module.PARAMETERS
    np.testing.assert_allclose(out.stop_distance, p['stop_atr'] * out.atr, equal_nan=True)
    np.testing.assert_allclose(out.target_distance, p['target_atr'] * out.atr, equal_nan=True)
    assert out.max_hold_minutes.eq(p['max_hold_minutes']).all()
    assert not p['trailing'] and p['min_trades_90d'] == 6
    assert out.signal.ne(0).sum() > 0
    assert out.position_size.between(0, 1).all()


@pytest.mark.parametrize('module', MODULES, ids=NAMES)
@pytest.mark.parametrize('change', ['health', 'frequency', 'unknown_regime', 'stale_regime', 'cost'])
def test_fail_closed_masks_regime_cost_room(frames, module, change):
    df = frames[module.DECISION_TIMEFRAME]
    kwargs = supplied(df)
    if change in ('health', 'frequency'):
        kwargs[change] = None
    elif change == 'unknown_regime':
        kwargs['regime'][:] = pd.NA
    elif change == 'stale_regime':
        kwargs['regime'] = kwargs['regime'].iloc[:1]
    else:
        kwargs['round_trip_cost'] = 100.
    out = module.build_signal(df, **kwargs)
    assert out.signal.eq(0).all()
    if change != 'cost':
        assert not out.eligible_long.any() and not out.eligible_short.any()


@pytest.mark.parametrize('module', MODULES, ids=NAMES)
@pytest.mark.parametrize('label', ['trend_up', 'trend_down'])
def test_no_entries_against_regime_and_chop_only(frames, module, label):
    df = frames[module.DECISION_TIMEFRAME]
    out = module.build_signal(df, **supplied(df, label))
    if module is MODULES[5]:
        assert not out.eligible_long.any() and not out.eligible_short.any()
    elif label == 'trend_up':
        assert not out.eligible_short.any() and not out.signal.eq(-1).any()
    else:
        assert not out.eligible_long.any() and not out.signal.eq(1).any()


def test_ny_range_reset_missing_bar_dst_and_session_flatten():
    module = MODULES[3]
    # US spring and autumn DST boundaries: 09:30 shifts UTC, local rule fixed.
    dates = [('2025-03-07', '14:30'), ('2025-03-10', '13:30'),
             ('2025-10-31', '13:30'), ('2025-11-03', '14:30')]
    for day, start in dates:
        idx = pd.date_range(day, periods=24*4, freq='15min', tz='UTC')
        df = pd.DataFrame({'Open': 100., 'High': 101., 'Low': 99., 'Close': 100., 'Volume': 1.}, index=idx)
        h, l, count = module.opening_range(df)
        t = pd.Timestamp(day + ' ' + start, tz='UTC')
        assert count.loc[t] == 1 and count.loc[t + pd.Timedelta(minutes=15)] == 2
        assert count.loc[t - pd.Timedelta(minutes=15)] == 0
        assert h.loc[t + pd.Timedelta(minutes=30)] == 101.
        missing = df.drop(t)
        assert module.opening_range(missing)[2].max() == 1
        out = module.build_signal(missing, **supplied(missing))
        assert not out.eligible_long.any()
        close = pd.Timestamp(day + ' 16:00', tz='America/New_York').tz_convert('UTC')
        minute = pd.DataFrame(index=pd.date_range(close - pd.Timedelta(minutes=2), periods=3, freq='min'))
        guard = module.execution_eligibility(minute, **{k:v for k,v in supplied(df).items() if k=='regime'})
        assert guard.eligible_long.tolist() == [True, False, False]
    weekend = pd.DatetimeIndex(['2025-03-08 15:00Z', '2025-03-09 15:00Z'])
    assert not module.session_mask(weekend).any()


@pytest.mark.parametrize('module', [MODULES[3], MODULES[4]])
def test_hourly_overlay_boundary_staleness_and_causality(module):
    idx = pd.date_range('2025-01-02 15:00Z', periods=181, freq='min')
    minute = pd.DataFrame(index=idx)
    regimes = pd.Series(['trend_up', 'trend_down', pd.NA],
        index=pd.date_range('2025-01-02 14:00Z', periods=3, freq='h'), dtype='string')
    full = module.execution_eligibility(minute, regime=regimes)
    assert full.eligible_long.iloc[58] and not full.eligible_short.iloc[58]
    assert not full.eligible_long.iloc[59] and full.eligible_short.iloc[59]
    assert not full.iloc[119:].any().any()
    prefix = module.execution_eligibility(minute.iloc[:59], regime=regimes.iloc[:1])
    pd.testing.assert_frame_equal(full.iloc[:59], prefix)
    stale = module.execution_eligibility(minute, regime=regimes.iloc[:1])
    assert not stale.iloc[59:].any().any()


@pytest.mark.parametrize('module', MODULES, ids=NAMES)
def test_each_strategy_next_open_impulses_only(frames, module):
    df = frames[module.DECISION_TIMEFRAME]
    out = module.build_signal(df, **supplied(df))
    signal_time = out.index[out.signal.ne(0)][0]
    minutes = MINUTES[module.DECISION_TIMEFRAME]
    available_at = signal_time + pd.Timedelta(minutes=minutes)
    # Includes the prior minute and entry open; no executable future close.
    minute = pd.DataFrame({'Open': 100., 'High': 100., 'Low': 100., 'Close': 100.},
        index=pd.date_range(signal_time, available_at + pd.Timedelta(minutes=2), freq='min'))
    decision = out.loc[[signal_time]].copy()
    decision[['stop_distance', 'target_distance']] = [10., 20.]
    expanded = execution_signals(minute, decision, minutes)
    assert expanded.signal.loc[:available_at-pd.Timedelta(minutes=2)].eq(0).all()
    assert expanded.signal.loc[available_at-pd.Timedelta(minutes=1)] != 0
    assert expanded.signal.loc[available_at:].eq(0).all()
    _, trades, _ = simulate(minute, expanded, fee_bps=0, slippage_bps=0)
    assert len(trades) == 1 and trades[0]['reason'] == 'window-end'
