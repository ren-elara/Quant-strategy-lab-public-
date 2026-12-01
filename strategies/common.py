import numpy as np
import pandas as pd
from indicators.causal import atr


def result(df, signal, stop_atr=2.0, target_atr=3.0):
    a = atr(df.High, df.Low, df.Close)
    return pd.DataFrame({"signal": pd.Series(signal, index=df.index).fillna(0).astype(int), "atr": a,
                         "stop_distance": a * stop_atr, "target_distance": a * target_atr}, index=df.index)


def size(df, risk_fraction=0.01):
    a = atr(df.High, df.Low, df.Close)
    return (risk_fraction * df.Close / a.replace(0, np.nan)).clip(upper=1).fillna(0)