"""Revert from rolling 96-bar VWAP ±2 standard deviations with ATR exits."""
import pandas as pd
from indicators.causal import rolling_vwap
from .common import result, size
PARAMETERS = {"vwap_period": 96, "band_sigma": 2, "stop_atr": 1.5, "target_atr": 2}

def build_signal(df):
    v = rolling_vwap(df.High, df.Low, df.Close, df.Volume, 96)
    signal = pd.Series(0, index=df.index)
    signal[df.Close < v.vwap - 2 * v.sigma] = 1
    signal[df.Close > v.vwap + 2 * v.sigma] = -1
    return result(df, signal, 1.5, 2).assign(position_size=size(df))