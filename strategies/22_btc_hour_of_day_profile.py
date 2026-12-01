"""H22: a training-only UTC clock profile, frozen for the next OOS quarter.

Rules were registered in research/hypotheses/22_btc_hour_of_day_profile.md
before implementation or evaluation. No profile means no entry; callers must
explicitly fit completed training candles and carry that immutable profile.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from strategies.common import result, size
from strategies.multitimeframe import evidence_mask

REQUIRED_TIMEFRAMES = ("1m", "1h")
DECISION_TIMEFRAME = "1h"
PARAMETERS = {
    "holding_hours": 6,
    "min_training_samples_per_hour": 250,
    "stop_atr": 3.,
    "target_atr": 5.,
    "stop_price_floor": .05,
    "target_price_floor": .10,
    "min_trades_90d": 6,
    "risk_fraction": .0025,
    "trailing": False,
}


@dataclass(frozen=True)
class ClockProfile:
    hour: int | None
    train_start: pd.Timestamp
    effective_from: pd.Timestamp
    selected_mean: float
    pooled_mean: float
    reason: str

    def record(self):
        return {**asdict(self), "train_start": self.train_start.isoformat(),
                "effective_from": self.effective_from.isoformat()}


def _utc(value):
    stamp = pd.Timestamp(value)
    if pd.isna(stamp) or stamp.tzinfo is None:
        raise ValueError("A timezone-aware training boundary is required")
    return stamp.tz_convert("UTC")


def fit_profile(hourly, train_start, train_end):
    """Select once, from completed training returns; OOS rows are ignored.

    A return ending at availability e starts at e-6h. Positive shifts and a
    continuity mask ensure all seven closes exist, including across gaps.
    """
    start, end = _utc(train_start), _utc(train_end)
    if start >= end:
        raise ValueError("Training start must precede training end")
    if not isinstance(hourly.index, pd.DatetimeIndex) or hourly.index.tz is None:
        raise ValueError("Timezone-aware hourly candles are required")
    if not hourly.index.is_unique or not hourly.index.is_monotonic_increasing:
        raise ValueError("Hourly candles must be unique and ordered")
    index = hourly.index.tz_convert("UTC")
    if not index.equals(index.floor("h")):
        raise ValueError("Training candles must have UTC hour-open labels")
    training = hourly.loc[(index >= start) &
                          (index + pd.Timedelta(hours=1) <= end)].copy()
    training.index = training.index.tz_convert("UTC")
    horizon = PARAMETERS["holding_hours"]
    continuous = (training.index.to_series().diff().eq(pd.Timedelta(hours=1))
                  .rolling(horizon, min_periods=horizon).sum().eq(horizon))
    returns = training.Close / training.Close.shift(horizon) - 1
    returns = returns.where(continuous & np.isfinite(returns))
    entry_clock = training.index + pd.Timedelta(hours=1-horizon)
    samples = pd.DataFrame({"hour_utc": entry_clock.hour,
                            "return": returns.to_numpy()}).dropna()
    stats = samples.groupby("hour_utc")["return"].agg(["count", "mean"])
    stats = stats.reindex(range(24))
    stats["count"] = stats["count"].fillna(0).astype(int)
    pooled = float(samples["return"].mean())
    stats["excess_mean"] = stats["mean"] - pooled
    stats.index.name = "entry_hour_utc"
    hour, selected, reason = None, np.nan, "insufficient-training-samples"
    if stats["count"].ge(PARAMETERS["min_training_samples_per_hour"]).all():
        # Ordered index plus idxmax gives the declared smallest-hour tie break.
        best = int(stats.excess_mean.idxmax())
        selected = float(stats.loc[best, "mean"])
        if selected > 0 and stats.loc[best, "excess_mean"] > 0:
            hour, reason = best, "positive-training-clock-premium"
        else:
            reason = "no-positive-training-clock-premium"
    return ClockProfile(hour, start, end, selected, pooled, reason), stats


def build_signal(df, *, timeframes=None, regime=None, health=None,
                 frequency=None, round_trip_cost=.003, profile=None):
    """Completed hourly decisions only; the clock never refits during OOS."""
    out = result(df, pd.Series(0, index=df.index),
                 PARAMETERS["stop_atr"], PARAMETERS["target_atr"])
    out["stop_distance"] = np.maximum(out.stop_distance,
                                      PARAMETERS["stop_price_floor"] * df.Close)
    out["target_distance"] = np.maximum(out.target_distance,
                                        PARAMETERS["target_price_floor"] * df.Close)
    clock = df.index + pd.Timedelta(hours=1)
    active = pd.Series(False, index=df.index)
    window = pd.Series(False, index=df.index)
    entry = pd.Series(False, index=df.index)
    hour = np.nan
    if profile is not None and profile.hour is not None:
        hour = profile.hour
        active = pd.Series(clock >= profile.effective_from, index=df.index)
        window = pd.Series((clock.hour-hour) % 24 < PARAMETERS["holding_hours"],
                           index=df.index)
        entry = pd.Series(clock.hour == hour, index=df.index)
    ready = out.atr.notna() & np.isfinite(df.Close) & df.Close.gt(0)
    eligible = evidence_mask(df, health, frequency) & ready & active & window
    room = out.target_distance / df.Close > 2 * round_trip_cost
    out.loc[eligible & entry & room, "signal"] = 1
    return out.assign(position_size=size(df, PARAMETERS["risk_fraction"]),
        eligible_long=eligible, eligible_short=False,
        close_long=~window, close_short=False,
        max_hold_minutes=PARAMETERS["holding_hours"]*60,
        selected_hour_utc=pd.Series(hour, index=df.index).where(active))
