"""EMA 20/50/200 alignment, ADX > 25, and RSI pullback through 40/60."""
import pandas as pd
from indicators.causal import adx, ema, rsi
from .common import result, size
PARAMETERS = {"ema_fast": 20, "ema_mid": 50, "ema_slow": 200, "adx": 25, "rsi_long": 40, "rsi_short": 60, "stop_atr": 2, "target_atr": 3}

def build_signal(df):
    e20, e50, e200, d, r = ema(df.Close, 20), ema(df.Close, 50), ema(df.Close, 200), adx(df.High, df.Low, df.Close), rsi(df.Close)
    signal = pd.Series(0, index=df.index)
    signal[(e20 > e50) & (e50 > e200) & (d > 25) & (r < 40)] = 1
    signal[(e20 < e50) & (e50 < e200) & (d > 25) & (r > 60)] = -1
    return result(df, signal, 2, 3).assign(position_size=size(df))