import importlib
import numpy as np
import pandas as pd

mod = importlib.import_module('strategies.09n_retry_confirmation')

def candles(days=4):
    idx = pd.date_range('2025-01-01', periods=96*days, freq='15min', tz='UTC')
    return pd.DataFrame({'Open':100.,'High':101.,'Low':99.,'Close':100.,'Volume':1.}, index=idx)

def test_prefix_range_does_not_use_future_extreme():
    df = candles()
    t = pd.Timestamp('2025-01-02', tz='UTC')
    df.loc[t:t+pd.Timedelta(minutes=45), 'High'] = [102.,103.,104.,105.]
    df.loc[t+pd.Timedelta(hours=12), 'High'] = 999.
    full = mod.opening_range(df, 60)
    prefix = df.loc[:t+pd.Timedelta(hours=1)]
    pd.testing.assert_frame_equal(mod.opening_range(prefix,60), full.loc[prefix.index])
    assert full.loc[t+pd.Timedelta(hours=1), 'range_high'] == 105.

def test_two_close_confirmation_requires_previous_completed_close():
    df = candles(3)
    # UTC 01:00 is the first post-range decision; 01:15 is the second.
    df.loc['2025-01-02 01:00', ['Close','High']] = [102.,103.]
    df.loc['2025-01-02 01:15', ['Close','High']] = [103.,104.]
    regime = pd.Series('chop_highvol', index=pd.date_range('2025-01-01', periods=80, freq='h', tz='UTC'))
    kwargs = dict(timeframes={'1h':pd.DataFrame(index=regime.index)}, regime=regime, health=True, frequency=True)
    out = mod.build_signal_variant(df, '09N1', **kwargs)
    assert out.loc['2025-01-02 01:00','signal'] == 0
    assert out.loc['2025-01-02 01:15','signal'] == 1

def test_three_close_variant_is_stricter_than_two_close():
    df = candles(3)
    df.loc['2025-01-02 01:00', ['Close','High']] = [102.,103.]
    df.loc['2025-01-02 01:15', ['Close','High']] = [103.,104.]
    regime = pd.Series('chop_highvol', index=pd.date_range('2025-01-01', periods=80, freq='h', tz='UTC'))
    kwargs = dict(timeframes={'1h':pd.DataFrame(index=regime.index)}, regime=regime, health=True, frequency=True)
    out = mod.build_signal_variant(df, '09N2', **kwargs)
    assert out.signal.eq(0).all()
