"""ADX <20 routes to RSI/z-score reversion; ADX >25 routes to Donchian breaks."""
import pandas as pd
from indicators.causal import adx, donchian, rsi, zscore
from .common import result, size
PARAMETERS = {"adx_low": 20, "adx_high": 25, "channel": 55, "rsi_period": 14, "zscore_period": 20, "stop_atr": 2, "target_atr": 3}

def build_signal(df):
    d, ch, r, z = adx(df.High, df.Low, df.Close), donchian(df.High, df.Low, 55), rsi(df.Close), zscore(df.Close)
    signal = pd.Series(0, index=df.index)
    low = d < 20
    signal[low & (r < 30) & (z < -2)] = 1
    signal[low & (r > 70) & (z > 2)] = -1
    signal[(d > 25) & (df.Close > ch.upper)] = 1
    signal[(d > 25) & (df.Close < ch.lower)] = -1
    return result(df, signal, 2, 3).assign(position_size=size(df))