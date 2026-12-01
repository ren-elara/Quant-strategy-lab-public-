"""Causal realized-volatility proxy from completed, regular one-minute closes.

All variances are log-return variance PER MINUTE, not annualized volatility.
The 30s and 5m EWMAs use r_1m**2, with alpha=1-2**(-60/half_life_seconds).
This approximates an unobserved 1s variance rate by r_1m**2/60. It does NOT
recover intraminute reversals, genuine 30s returns, or 1s burst timing.
The long EWMA has a 60-minute half-life. Zero conditional drift is assumed
for the second-moment volatility estimate (not a demeaned sample variance).

A >3-sigma minute return relative to the PREVIOUS medium estimate raises a
burst variance floor. Its excess decays with a 120s half-life, affecting the
short component only; horizon-dependent weights reduce its effect at 4h.
Nothing is backfilled; estimates are unavailable for the first 60 returns.
State is pickle/JSON-compatible through state_dict/from_state for exact restarts.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
import pandas as pd

HORIZONS = {"15m": 15, "1h": 60, "4h": 240}
WEIGHTS = {15: (.5, .3, .2), 60: (.2, .3, .5), 240: (.05, .15, .8)}
VARIANCE_FLOOR = 1e-12


def validate_candles(candles):
    """Fail closed on invalid prices, ordering, duplicates, or minute gaps."""
    index = candles.index
    if not isinstance(index, pd.DatetimeIndex) or index.tz is None:
        raise ValueError("Require timezone-aware one-minute candle index")
    if not index.is_monotonic_increasing or index.has_duplicates:
        raise ValueError("Candles must be unique and increasing")
    if len(index) > 1 and not ((index[1:] - index[:-1]) == pd.Timedelta(minutes=1)).all():
        raise ValueError("Require consecutive one-minute candles; gaps must be resolved")
    values = candles.Close.to_numpy(dtype=float)
    if not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError("Close prices must be finite and positive")


@dataclass
class VolatilityModel:
    previous_close: float | None = None
    last_timestamp: str | None = None
    count: int = 0
    short_variance: float = VARIANCE_FLOOR
    medium_variance: float = VARIANCE_FLOOR
    long_variance: float = VARIANCE_FLOOR
    burst_variance: float = 0.

    def state_dict(self):
        return dict(vars(self))

    @classmethod
    def from_state(cls, state):
        model = cls(**state)
        variances = [model.short_variance, model.medium_variance,
                     model.long_variance, model.burst_variance]
        if (model.count < 0 or not isinstance(model.count, int) or
                not all(math.isfinite(v) and v >= 0 for v in variances) or
                (model.previous_close is not None and
                 (not math.isfinite(model.previous_close) or model.previous_close <= 0))):
            raise ValueError("Invalid volatility state")
        return model

    def update(self, close, timestamp):
        """Consume ONE completed candle. Timestamp labels its open, not close."""
        close, timestamp = float(close), pd.Timestamp(timestamp)
        if not math.isfinite(close) or close <= 0 or timestamp.tzinfo is None:
            raise ValueError("Require positive finite close and timezone-aware timestamp")
        if self.last_timestamp is not None:
            if timestamp - pd.Timestamp(self.last_timestamp) != pd.Timedelta(minutes=1):
                raise ValueError("Updates require consecutive one-minute candles")
        if self.previous_close is not None:
            r = math.log(close / self.previous_close)
            observation = r * r
            prior_medium = self.medium_variance
            self.burst_variance *= 2 ** (-60 / 120)
            if self.count >= 5 and observation > 9 * max(prior_medium, VARIANCE_FLOOR):
                self.burst_variance = max(self.burst_variance, observation)
            for name, half_life in (("short_variance", 30),
                                    ("medium_variance", 300), ("long_variance", 3600)):
                old = getattr(self, name)
                alpha = 1 - 2 ** (-60 / half_life)
                value = observation if self.count == 0 else old + alpha * (observation - old)
                setattr(self, name, max(VARIANCE_FLOOR, value))
            self.count += 1
        self.previous_close = close
        self.last_timestamp = timestamp.isoformat()
        return self.snapshot()

    def snapshot(self):
        ready = self.count >= 60
        result = {"ready": ready, "short_variance": self.short_variance,
                  "medium_variance": self.medium_variance,
                  "long_variance": self.long_variance,
                  "burst_variance": self.burst_variance}
        short = max(self.short_variance, self.burst_variance)
        for label, horizon in HORIZONS.items():
            weights = WEIGHTS[horizon]
            variance = sum(w * v for w, v in zip(weights,
                           (short, self.medium_variance, self.long_variance)))
            result[f"sigma_{label}"] = math.sqrt(horizon * variance) if ready else np.nan
        return result

    @classmethod
    def warm_start(cls, candles, *, as_of=None):
        """Replay recent CLOSED candles only; finite history is approximate warmup.

        Without as_of, the caller asserts every supplied candle is completed.
        With as_of, candles whose open+1m exceeds as_of are ignored. For an
        exact continuation from arbitrary history use a saved state instead.
        """
        if as_of is not None:
            as_of = pd.Timestamp(as_of)
            if as_of.tzinfo is None:
                raise ValueError("as_of must be timezone-aware")
            candles = candles.loc[candles.index + pd.Timedelta(minutes=1) <= as_of]
        validate_candles(candles)
        model = cls()
        for timestamp, close in zip(candles.index, candles.Close):
            model.update(close, timestamp)
        return model


def volatility_frame(candles, *, model=None):
    """One estimate per completed close. Optional model is updated in place."""
    validate_candles(candles)
    model = VolatilityModel() if model is None else model
    columns = ["ready", "short_variance", "medium_variance", "long_variance",
               "burst_variance", "sigma_15m", "sigma_1h", "sigma_4h"]
    return pd.DataFrame([model.update(close, timestamp)
                         for timestamp, close in zip(candles.index, candles.Close)],
                        index=candles.index, columns=columns)
