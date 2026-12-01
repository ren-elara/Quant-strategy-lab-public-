"""Frozen C06-N3 completed-hour acceptance rules and conditional maker model."""
from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral

import numpy as np
import pandas as pd

from indicators.causal import atr
from indicators.regime import classify_regime
from portfolio.small_account import SmallAccountModel, quantize_step

VARIANTS = ("A_immediate_maker", "B_retest_maker", "C_retest_hold_maker")
ENGINE_COLUMNS = ["signal", "stop_distance", "target_distance", "eligible_long",
                  "eligible_short", "close_long", "close_short", "trail_stop_long",
                  "trail_stop_short", "max_hold_minutes"]


@dataclass(frozen=True)
class OffsetMakerModel(SmallAccountModel):
    quote_offset_bps: float = 1.
    trade_through_bps: float = 0.

    def __post_init__(self):
        super().__post_init__()
        for value in (self.quote_offset_bps, self.trade_through_bps):
            if not np.isfinite(value) or value < 0 or value >= 10000:
                raise ValueError("Finite nonnegative sub-100% quote offsets required")

    def quote(self, prior_close, direction):
        if self.rules is None:
            return None
        if direction != 1:
            return None
        return quantize_step(prior_close * (1 - self.quote_offset_bps / 10000),
                             self.rules.tick_size)

    def maker_fill(self, quote, direction, open_price, low, high):
        return bool(quote is not None and np.isfinite(quote) and quote > 0 and
                    direction == 1 and open_price > quote and
                    low < quote * (1 - self.trade_through_bps / 10000))


def account_model(scenario, quote_offset_bps=1.):
    if scenario not in ("base", "stress"):
        raise ValueError("Unknown scenario")
    return OffsetMakerModel(quote_offset_bps=quote_offset_bps, **(
        {} if scenario == "base" else dict(maker_fee_bps=10., exit_fee_bps=10.,
                                           exit_slippage_bps=10., trade_through_bps=1.)))


def features(hourly):
    if not isinstance(hourly.index, pd.DatetimeIndex) or hourly.index.tz is None:
        raise ValueError("Timezone-aware hourly index required")
    if not hourly.index.is_unique or not hourly.index.is_monotonic_increasing:
        raise ValueError("Unique ordered hourly index required")
    if len(hourly) > 1 and not (hourly.index.to_series().diff().dropna() == pd.Timedelta(hours=1)).all():
        raise ValueError("Contiguous complete hourly bars required")
    values = hourly[["Open", "High", "Low", "Close", "Volume"]].to_numpy(float)
    if (not np.isfinite(values).all() or (values[:, :4] <= 0).any() or
            (values[:, 4] < 0).any() or
            ((hourly.Low > hourly[["Open", "Close"]].min(axis=1)) |
             (hourly.High < hourly[["Open", "Close"]].max(axis=1))).any()):
        raise ValueError("Invalid OHLCV")
    out = hourly.copy()
    out["atr"] = atr(hourly.High, hourly.Low, hourly.Close, 14)
    out["boundary_upper"] = hourly.High.shift(1).rolling(55, min_periods=55).max()
    out["exit_lower"] = hourly.Low.shift(1).rolling(20, min_periods=20).min()
    out["volume_reference"] = hourly.Volume.shift(1).rolling(24, min_periods=24).median()
    regime = classify_regime(hourly.High, hourly.Low, hourly.Close)
    out["regime"] = regime.regime
    out["vol_percentile"] = regime.vol_percentile
    out["ready"] = out[["atr", "boundary_upper", "exit_lower", "volume_reference"]].notna().all(axis=1)
    out["origin"] = (out.ready & out.regime.eq("trend_up").fillna(False) &
                     (out.Close > out.boundary_upper + .25 * out.atr) &
                     (out.Volume >= 1.5 * out.volume_reference)).astype(bool)
    return out


def acceptance(features_frame, variant, score_start):
    """Pure forward state machine. Context never seeds pending origins."""
    if variant not in VARIANTS:
        raise ValueError("Unknown C06-N3 variant")
    start = pd.Timestamp(score_start)
    if start.tzinfo is None:
        raise ValueError("Timezone-aware score_start required")
    f = features_frame
    count = len(f)
    signal = np.zeros(count, dtype=int)
    origins = np.full(count, -1, dtype=int)
    boundary = np.full(count, np.nan)
    origin_atr = np.full(count, np.nan)
    retest_index = np.full(count, -1, dtype=int)
    status = np.full(count, "idle", dtype=object)
    pending = -1
    retested = -1
    upper = f.boundary_upper.to_numpy(float)
    atr_values = f.atr.to_numpy(float)
    low, close = f.Low.to_numpy(float), f.Close.to_numpy(float)
    up = f.regime.eq("trend_up").fillna(False).to_numpy(bool)
    new = f.origin.to_numpy(bool)
    for i, stamp in enumerate(f.index):
        if stamp < start:
            status[i] = "context"
            continue
        if variant == "A_immediate_maker":
            if new[i]:
                signal[i], origins[i] = 1, i
                boundary[i], origin_atr[i] = upper[i], atr_values[i]
                status[i] = "immediate"
            continue
        if pending >= 0:
            origins[i] = pending
            boundary[i], origin_atr[i] = upper[pending], atr_values[pending]
            age = i - pending
            if retested >= 0:
                retest_index[i] = retested
                if up[i] and close[i] > upper[pending]:
                    signal[i], status[i] = 1, "hold_confirmed"
                else:
                    status[i] = "hold_failed"
                pending, retested = -1, -1
            elif not up[i] or close[i] < upper[pending] - .5 * atr_values[pending]:
                status[i], pending = "cancelled", -1
            elif age > 6:
                status[i], pending = "expired", -1
            elif low[i] <= upper[pending] + .25 * atr_values[pending] and close[i] > upper[pending]:
                retest_index[i] = i
                if variant == "B_retest_maker":
                    signal[i], status[i], pending = 1, "retest_confirmed", -1
                else:
                    retested, status[i] = i, "awaiting_hold"
            else:
                if age == 6:
                    status[i], pending = "expired", -1
                else:
                    status[i] = "waiting_retest"
            # A resolving/expired/cancelled bar cannot become a new origin.
            continue
        if new[i]:
            pending = i
            origins[i] = i
            boundary[i], origin_atr[i] = upper[i], atr_values[i]
            status[i] = "armed"
    return pd.DataFrame(dict(signal=signal, origin_index=origins, origin_boundary=boundary,
                             origin_atr=origin_atr, retest_index=retest_index, state=status), index=f.index)


def build_signal(hourly, variant, *, score_start, stop_atr=2., prepared=None):
    if not np.isfinite(stop_atr) or stop_atr <= 0:
        raise ValueError("Positive finite stop multiplier required")
    f = features(hourly) if prepared is None else prepared
    if not f.index.equals(hourly.index):
        raise ValueError("Prepared features must match input index")
    out = acceptance(f, variant, score_start)
    for name in ("atr", "boundary_upper", "exit_lower", "volume_reference", "regime",
                 "vol_percentile", "origin"):
        out[name] = f[name]
    out["stop_distance"] = stop_atr * f.atr
    out["target_distance"] = 4. * f.atr
    out["eligible_long"] = (f.ready & f.regime.eq("trend_up").fillna(False)).astype(bool)
    out["eligible_short"] = False
    out["close_long"] = ((f.Close < f.exit_lower) |
                          f.regime.ne("trend_up").fillna(False)).astype(bool)
    out["close_short"] = False
    out["trail_stop_long"] = f.Close - stop_atr * f.atr
    out["trail_stop_short"] = np.nan
    out["max_hold_minutes"] = 72. * 60
    return out
