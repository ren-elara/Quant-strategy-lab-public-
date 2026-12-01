"""Trailing-only indicators. Warm-up observations remain NaN; never backfill.

Wilder smoothing uses pandas EWM(alpha=1/n, adjust=False), seeded by the
first valid observation and hidden until n valid samples have arrived.
All rolling standard deviations use the population convention (ddof=0).
"""
import numpy as np
import pandas as pd


def sma(x, n=20):
    return pd.Series(x).rolling(n, min_periods=n).mean()


def ema(x, n=20):
    return pd.Series(x).ewm(span=n, adjust=False, min_periods=n).mean()


def wilder(x, n):
    return pd.Series(x).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()


def rsi(x, n=14):
    delta = pd.Series(x).diff()
    up, down = wilder(delta.clip(lower=0), n), wilder(-delta.clip(upper=0), n)
    result = 100 - 100 / (1 + up / down.replace(0, np.nan))
    result = result.mask((down == 0) & (up > 0), 100)
    return result.mask((down == 0) & (up == 0), 50)


def true_range(high, low, close):
    previous = pd.Series(close).shift(1)
    return pd.concat([high - low, (high - previous).abs(), (low - previous).abs()], axis=1).max(axis=1)


def atr(high, low, close, n=14):
    return wilder(true_range(high, low, close), n)


def bollinger(x, n=20, k=2.0):
    mid = sma(x, n)
    sigma = pd.Series(x).rolling(n).std(ddof=0)
    return pd.DataFrame({"lower": mid - k * sigma, "middle": mid, "upper": mid + k * sigma})


def zscore(x, n=20):
    return (x - sma(x, n)) / pd.Series(x).rolling(n).std(ddof=0).replace(0, np.nan)


def adx(high, low, close, n=14):
    up, down = high.diff(), -low.diff()
    plus = up.where((up > down) & (up > 0), 0.0)
    minus = down.where((down > up) & (down > 0), 0.0)
    scale = atr(high, low, close, n).replace(0, np.nan)
    p, m = 100 * wilder(plus, n) / scale, 100 * wilder(minus, n) / scale
    dx = (100 * (p - m).abs() / (p + m).replace(0, np.nan)).mask((p + m) == 0, 0)
    return wilder(dx, n)


def donchian(high, low, n=20):
    """Prior n completed bars, excluding the signal bar for breakout comparisons."""
    return pd.DataFrame({"upper": high.shift(1).rolling(n).max(), "lower": low.shift(1).rolling(n).min()})


def rolling_vwap(high, low, close, volume, n=96):
    price = (high + low + close) / 3
    total = volume.rolling(n).sum().replace(0, np.nan)
    mean = (price * volume).rolling(n).sum() / total
    variance = ((price * price * volume).rolling(n).sum() / total - mean**2).clip(lower=0)
    return pd.DataFrame({"vwap": mean, "sigma": np.sqrt(variance)})