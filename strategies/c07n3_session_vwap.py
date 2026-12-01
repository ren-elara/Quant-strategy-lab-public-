"""C07-N3 frozen signal and admission contracts; no historical account backend.

Inputs must be authenticated separately before economic scoring. Synthetic
fixtures exercise mechanics only and are never historical research evidence.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import hashlib
import json

import numpy as np
import pandas as pd

from indicators.causal import atr


VARIANTS = ("A_unchanged_control", "B_tightband", "C_continuation_contrast")
GRIDS = {
    "window_hours": [12, 18, 24, 36, 48],
    "threshold_atr": [1.0, 1.2, 1.6, 2.0, 2.4],
    "atr_hours": [7, 10, 14, 21, 28],
    "stop_atr": [1.0, 1.25, 1.5, 1.75, 2.0],
    "target_atr": [1.5, 2.0, 2.5, 3.0, 3.5],
    "max_hold_minutes": [240, 480, 720, 1080, 1440],
}
ABLATIONS = ("remove_health", "remove_timeout", "remove_band", "equal_minute_weight")
HEALTH_MINIMUM = 24
RISK_FRACTION, NOTIONAL_CAP = .01, 1.0


@dataclass(frozen=True)
class Config:
    variant: str
    window_hours: int = 24
    threshold_atr: float = 2.0
    atr_hours: int = 14
    stop_atr: float = 1.5
    target_atr: float = 2.5
    max_hold_minutes: int = 720
    ablation: str = ""

    @property
    def key(self):
        raw = json.dumps(asdict(self), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(raw.encode()).hexdigest()[:20]


PRIMARY = tuple(Config(v, threshold_atr=1.2 if v == VARIANTS[1] else 2.0)
                for v in VARIANTS)


def schedule():
    """Keep all labeled axes; identical within-arm configurations share keys."""
    labels, configs = [], {}
    def add(p, phase, axis, value):
        configs[p.key] = p
        labels.append(dict(config_id=p.key, variant=p.variant, phase=phase,
                           axis=axis, value=str(value), **{
                               k: v for k, v in asdict(p).items() if k != "variant"}))
    for p in PRIMARY:
        add(p, "primary", "primary", "primary")
        for axis, values in GRIDS.items():
            for value in values:
                add(replace(p, **{axis: value}), "sensitivity", axis, value)
        for name in ABLATIONS:
            add(replace(p, ablation=name), "ablation", name, "removed")
    return labels, configs


def validate_minutes(frame):
    cols = ["Open", "High", "Low", "Close", "Volume", "QuoteVolume"]
    if not isinstance(frame.index, pd.DatetimeIndex) or frame.index.tz is None:
        raise ValueError("Timezone-aware minute-open index required")
    idx = frame.index.tz_convert("UTC")
    if frame.empty or not idx.is_unique or not idx.is_monotonic_increasing:
        raise ValueError("Nonempty ordered unique minute data required")
    if not idx.equals(idx.floor("min")) or not idx.equals(pd.date_range(idx[0], idx[-1], freq="min")):
        raise ValueError("Missing, off-grid or unordered minutes")
    if not set(cols).issubset(frame.columns):
        raise ValueError("True minute quote and base volumes required; no typical-price proxy")
    values = frame[cols].to_numpy(dtype=float)
    if not np.isfinite(values).all() or (values[:, :4] <= 0).any() or (values[:, 4:] < 0).any():
        raise ValueError("Nonfinite or invalid minute observations")
    if ((frame.High < frame[["Open", "Low", "Close"]].max(axis=1)) |
            (frame.Low > frame[["Open", "High", "Close"]].min(axis=1))).any():
        raise ValueError("Invalid OHLC envelope")
    if (frame.Volume.eq(0) != frame.QuoteVolume.eq(0)).any():
        raise ValueError("Inconsistent zero-volume observations")
    price = frame.QuoteVolume.div(frame.Volume.where(frame.Volume.gt(0)))
    if ((price < frame.Low * (1 - 1e-8)) | (price > frame.High * (1 + 1e-8))).any():
        raise ValueError("Minute transaction VWAP outside candle envelope")


def hourly_features(minutes, config, *, as_of):
    """Index outputs by availability, the first executable next-minute open.

    A signal at 01:00 uses minute opens through 00:59, never the 01:00 range.
    Partial hours are excluded. This function does not certify input identity.
    """
    if config.variant not in VARIANTS or config.ablation not in ("", *ABLATIONS):
        raise ValueError("Unregistered variant or ablation")
    if (config.window_hours < 1 or config.atr_hours < 2 or config.threshold_atr < 0
            or min(config.stop_atr, config.target_atr, config.max_hold_minutes) <= 0):
        raise ValueError("Invalid configuration")
    cutoff = pd.Timestamp(as_of)
    if cutoff.tzinfo is None:
        raise ValueError("Timezone-aware as_of required")
    m = minutes.loc[minutes.index + pd.Timedelta(minutes=1) <= cutoff].copy()
    validate_minutes(m)
    m.index = m.index.tz_convert("UTC")
    grouped = m.resample("h", origin="start_day", closed="left", label="left")
    h = grouped.agg(dict(Open="first", High="max", Low="min", Close="last", Volume="sum"))
    h = h.loc[grouped.size().eq(60) & (h.index + pd.Timedelta(hours=1) <= cutoff)]
    n = config.window_hours * 60
    if config.ablation == "equal_minute_weight":
        minute_price = m.QuoteVolume.div(m.Volume.where(m.Volume.gt(0)))
        total = minute_price.fillna(0).rolling(n, min_periods=n).sum()
        count = m.Volume.gt(0).astype(float).rolling(n, min_periods=n).sum()
        vwap = total / count.where(count.gt(0))
    else:
        quote = m.QuoteVolume.rolling(n, min_periods=n).sum()
        base = m.Volume.rolling(n, min_periods=n).sum()
        vwap = quote / base.where(base.gt(0))
    h["vwap"] = vwap.reindex(h.index + pd.Timedelta(minutes=59)).to_numpy()
    h["atr"] = atr(h.High, h.Low, h.Close, config.atr_hours)
    h["deviation_atr"] = (h.Close - h.vwap) / h.atr.where(h.atr.gt(0))
    h["decision_hour_open"] = h.index
    h["last_source_minute_open"] = h.index + pd.Timedelta(minutes=59)
    h.index = h.index + pd.Timedelta(hours=1)
    h.index.name = "available_at"
    band = 0.0 if config.ablation == "remove_band" else config.threshold_atr
    h["ready"] = h[["vwap", "atr", "deviation_atr"]].notna().all(axis=1) & h.atr.gt(0)
    raw = np.where(h.deviation_atr.gt(band), -1,
                   np.where(h.deviation_atr.lt(-band), 1, 0))
    h["signal"] = np.where(h.ready, raw, 0).astype(int)
    if config.variant == VARIANTS[2]:
        h["signal"] *= -1
    h["stop_distance"] = h.atr * config.stop_atr
    h["target_distance"] = h.atr * config.target_atr
    h["max_hold_minutes"] = (None if config.ablation == "remove_timeout"
                               else config.max_hold_minutes)
    return h


class AdmissionClock:
    """One opportunity per completed hour; rejection never queues a retry."""
    def __init__(self):
        self.consumed = set()

    def consume(self, event_at, now, *, signal, healthy, flat, data_ok=True):
        event_at, now = pd.Timestamp(event_at), pd.Timestamp(now)
        if event_at.tzinfo is None or now.tzinfo is None or now < event_at:
            raise ValueError("Invalid opportunity clock")
        key = event_at.tz_convert("UTC").isoformat()
        if key in self.consumed:
            return "ALREADY_CONSUMED"
        self.consumed.add(key)
        if now != event_at:
            return "EXPIRED"
        if not data_ok:
            return "REJECTED_DATA"
        if not signal:
            return "NO_SIGNAL"
        if not healthy:
            return "REJECTED_HEALTH"
        if not flat:
            return "REJECTED_POSITION"
        return "ADMITTED"


def quantity(equity, fill, stop_distance, fee_bps):
    if not all(np.isfinite(x) for x in (equity, fill, stop_distance, fee_bps)) or min(equity, fill, stop_distance) <= 0 or fee_bps < 0:
        raise ValueError("Invalid sizing evidence")
    return min(RISK_FRACTION * equity / stop_distance,
               NOTIONAL_CAP * equity / (fill * (1 + fee_bps / 10000)))


def funding_cashflow(side, qty, settlement_mark, rate):
    if side not in (-1, 1) or not all(np.isfinite(x) for x in (qty, settlement_mark, rate)) or qty < 0 or settlement_mark <= 0:
        raise ValueError("Invalid funding evidence")
    return -side * qty * settlement_mark * rate


def numerical_verdict(rows):
    """Fixed six-cell denominator; shadow observations never satisfy counts."""
    x = pd.DataFrame(rows)
    keys = {(f, s) for f in ("F1", "F2", "F3") for s in ("base", "stress")}
    if len(x) != 6 or not {"fold", "scenario", "status", "active_closes", "profit_factor"}.issubset(x):
        return "BLOCKED", "missing cells or columns"
    if set(zip(x.fold, x.scenario)) != keys or x.status.eq("BLOCKED").any():
        return "BLOCKED", "missing, duplicate, or blocked cells"
    if x[["active_closes", "profit_factor"]].isna().any().any():
        return "INSUFFICIENT_EVENTS", "unknown counts or PF"
    if x.active_closes.lt(1).any() or x.groupby("scenario").active_closes.sum().lt(20).any():
        return "INSUFFICIENT_EVENTS", "requires >=1 active close per cell and >=20 per scenario"
    if x.loc[x.scenario.eq("base"), "profit_factor"].median() <= 1:
        return "FAIL", "base median PF not strictly above one"
    if x.loc[x.scenario.eq("stress"), "profit_factor"].gt(1).sum() < 2:
        return "FAIL", "stress PF not above one in two of three folds"
    return "RESEARCH_PASS_NOT_PROMOTION", "all frozen numeric criteria met on reused history"


def descriptive_bootstrap(daily_returns, active_closes, *, seed=70703, draws=2000):
    """Seven-day circular blocks of actual funded daily returns, including idle days."""
    if daily_returns is None:
        return dict(status="NOT_ESTIMABLE", reason="no verified funded daily returns")
    r = np.asarray(daily_returns, dtype=float)
    if not np.isfinite(r).all() or (r <= -1).any():
        raise ValueError("Invalid funded daily returns")
    if active_closes < 20 or np.count_nonzero(r) < 30 or len(r) < 30:
        return dict(status="NOT_ESTIMABLE", reason="requires 20 active closes and 30 nonflat days")
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, len(r), size=(draws, int(np.ceil(len(r) / 7))))
    indices = ((starts[..., None] + np.arange(7)) % len(r)).reshape(draws, -1)[:, :len(r)]
    totals = np.expm1(np.log1p(r[indices]).sum(axis=1)) * 100
    low, high = np.quantile(totals, [.025, .975])
    return dict(status="DESCRIPTIVE_ONLY", low_return_pct=float(low), high_return_pct=float(high),
                draws=draws, seed=seed, block_days=7, observations=len(r))
