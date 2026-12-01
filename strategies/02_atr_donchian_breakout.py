"""Break prior 55-bar channels when ATR/price is between 0.2% and 5%."""
import pandas as pd
from indicators.causal import atr, donchian
from .common import result, size
PARAMETERS = {"channel": 55, "atr_period": 14, "min_atr_pct": .002, "max_atr_pct": .05, "stop_atr": 2, "target_atr": 4, "trailing": True}

def build_signal(df):
    ch, a = donchian(df.High, df.Low, 55), atr(df.High, df.Low, df.Close)
    valid = (a / df.Close).between(.002, .05)
    signal = pd.Series(0, index=df.index)
    signal[(df.Close > ch.upper) & valid] = 1
    signal[(df.Close < ch.lower) & valid] = -1
    return result(df, signal, 2, 4).assign(position_size=size(df))