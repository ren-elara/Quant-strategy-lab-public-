"""Availability-time joins and fail-closed eligibility for revenue plugins.

All plugin inputs retain candle-open labels. External health/frequency masks
are indexed by the decision candle's open and must already be prospective
(known at its close). Unknown evidence is off. Computing the common shadow
health ledger/90-day evidence is the allocator's job, not an in-sample pass.
"""
import pandas as pd

from indicators.regime import classify_regime


def available(values, source_minutes, decisions):
    """Backward join completed values; stale means one source interval old.

    ``decisions`` contains availability timestamps, not candle opens. Missing
    values are preserved so an unready diagnostic never revives an older one.
    """
    source = values.copy()
    source.index = source.index + pd.Timedelta(minutes=source_minutes)
    if not source.index.is_unique or not source.index.is_monotonic_increasing:
        raise ValueError("Availability inputs must be unique and ordered")
    return source.reindex(decisions, method="ffill", tolerance=pd.Timedelta(minutes=source_minutes) - pd.Timedelta(nanoseconds=1))


def shared_regime(df, minutes, timeframes=None, regime=None):
    """Use only the shared completed 1h classifier, even for 15m decisions."""
    if regime is None:
        hourly = (timeframes or {}).get("1h")
        if hourly is None and minutes == 60:
            hourly = df
        if hourly is not None:
            regime = classify_regime(hourly.High, hourly.Low, hourly.Close).regime
    if regime is None:
        return pd.Series(pd.NA, index=df.index, dtype="string")
    aligned = available(regime, 60, df.index + pd.Timedelta(minutes=minutes))
    aligned.index = df.index
    return aligned.astype("string")


def evidence_mask(df, health, frequency):
    """Both supplied boolean masks must pass; absence/NA never permits entry."""
    def mask(value):
        if value is None:
            return pd.Series(False, index=df.index)
        return pd.Series(value, index=df.index).fillna(False).astype(bool)
    return mask(health) & mask(frequency)
