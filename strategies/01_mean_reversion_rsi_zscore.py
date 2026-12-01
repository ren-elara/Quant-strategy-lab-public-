"""Long below RSI 30 and z=-2; short above RSI 70 and z=2; ATR exits."""
import pandas as pd
from indicators.causal import rsi, zscore
from .common import result, size
PARAMETERS = {"rsi_period": 14, "zscore_period": 20, "oversold": 30, "overbought": 70, "z_entry": 2, "stop_atr": 1.5, "target_atr": 2.5}

def build_signal(df):
    r, z = rsi(df.Close, 14), zscore(df.Close, 20)
    signal = pd.Series(0, index=df.index)
    signal[(r < 30) & (z < -2)] = 1
    signal[(r > 70) & (z > 2)] = -1
    return result(df, signal, 1.5, 2.5).assign(position_size=size(df))