"""Frozen Swarm5 PAXG funding carry signals; paired accounting is mandatory.

Rows are indexed by decision availability, one hour after the candle open.
The dedicated carry runner executes at the following hourly open. These
signals must never enter a single-price directional simulator.
"""
from __future__ import annotations

from bisect import insort

import numpy as np
import pandas as pd

from data.funding import normalize_funding

DECISION_TIMEFRAME = "1h"
REQUIRED_TIMEFRAMES = ("1h",)
REQUIRED_DATA = ("perpetual_accounting", "paxg_carry_accounting")
POSITION_MODEL = "equal-unit-spot-perpetual-pair"
VARIANTS = {
    "31_lowvol_z15": {"direction": 1, "entry_z": 1.5, "regime": "lowvol"},
    "31_stable_z20": {"direction": 1, "entry_z": 2.0, "regime": "stable"},
}
PARAMETERS = {"funding_z_prior_records": 42, "funding_mean_records": 6,
              "max_funding_age_hours": 9, "rv_hours": 24,
              "rv_prior_median_hours": 720, "stable_return_limit": .02,
              "max_hold_hours": 72, "max_hold_bars": 72,
              "trailing": False, "min_trades_90d": 20}
HOUR = pd.Timedelta(hours=1)


def _prices(frame, name):
    """Reject ambiguous ordering/identity; missing aligned prices stay unknown."""
    if not isinstance(frame, pd.DataFrame) or "Close" not in frame:
        raise ValueError(f"{name}: genuine hourly PAXG Close records required")
    index = frame.index
    if (not isinstance(index, pd.DatetimeIndex) or index.tz is None or
            index.has_duplicates or not index.is_monotonic_increasing or
            not index.equals(index.floor("h")) or
            (len(index) > 1 and not (index.to_series().diff().iloc[1:] == HOUR).all())):
        raise ValueError(f"{name}: ordered unique UTC hourly timestamps required")
    if frame.attrs.get("symbol", "PAXGUSDT") not in ("PAXGUSDT", "PAXG-USDT"):
        raise ValueError(f"{name}: PAXG identity required; proxies are forbidden")
    values = pd.to_numeric(frame.Close, errors="coerce")
    return values.where(np.isfinite(values) & values.gt(0))


def _known_funding(funding, decisions):
    """Build features only from records actually available at each decision.

    Event-time rebuilding also handles a late old receipt: it can update the
    available history but never replace a newer already-known settlement.
    A normalized rate needs its actual immediately preceding source settlement
    to be known too. Download timestamps never become historical receipt times.
    """
    empty = pd.DataFrame(index=decisions, columns=["funding_time",
        "funding_available_at", "hourly_rate", "hourly_mean6", "funding_z",
        "funding_age_hours"], dtype=float)
    if funding is None or len(funding) == 0 or len(decisions) == 0:
        return empty
    rows = funding.to_dict("records") if isinstance(funding, pd.DataFrame) else funding
    source_times = [row["fundingTime"] for row in rows]
    source_times = pd.to_datetime(source_times, utc=True,
        unit="ms" if all(isinstance(v, (int, np.integer)) for v in source_times) else None)
    if not source_times.is_monotonic_increasing:
        raise ValueError("Unordered PAXG source settlements")
    history = normalize_funding(rows, symbol="PAXGUSDT")
    # Future settlements are absent. A past but late receipt stays unavailable;
    # retaining its identity prevents inventing an interval across that record.
    history = history.loc[history.fundingTime.le(decisions[-1])].reset_index(drop=True)
    if history.empty:
        return empty
    elapsed = history.fundingTime.diff().dt.total_seconds().to_numpy() / 3600
    rounded = np.round(elapsed)
    valid_interval = np.isin(rounded, [1, 2, 4, 8]) & (np.abs(elapsed-rounded)*3600 <= 60)
    rates = history.fundingRate.to_numpy(dtype=float)
    normalized = np.divide(rates, elapsed, out=np.full(len(rates), np.nan),
                           where=valid_interval & (elapsed > 0))
    known = np.zeros(len(history), dtype=bool)
    ordered = []
    events = []
    available = history.loc[history.available_at.le(decisions[-1])]
    for event_at, event in available.groupby("available_at", sort=True):
        for position in event.index:
            known[position] = True
            insort(ordered, position)
        latest = ordered[-1]
        selected = np.asarray(ordered[-43:], dtype=int)
        values = normalized[selected].copy()
        predecessors_known = np.array([p > 0 and known[p-1] for p in selected])
        values[~predecessors_known] = np.nan
        prior = values[:-1]
        # Identical observations have exactly zero population variance. Avoid
        # a rounding residue from the floating mean turning them into z scores.
        std = (float(np.std(prior, ddof=0))
               if len(prior) == 42 and np.isfinite(prior).all() and np.ptp(prior) > 0
               else np.nan)
        z = ((values[-1]-float(np.mean(prior))) / std
             if np.isfinite(std) and std > 0 and np.isfinite(values[-1]) else np.nan)
        mean6 = float(np.mean(values[-6:])) if len(values) >= 6 else np.nan
        events.append({"event_at": event_at,
                       "funding_time": history.fundingTime.iloc[latest],
                       "funding_available_at": history.available_at.iloc[latest],
                       "hourly_rate": values[-1], "hourly_mean6": mean6,
                       "funding_z": z})
    if not events:
        return empty
    right = pd.DataFrame(events)
    left = pd.DataFrame({"decision": decisions.as_unit("ns")})
    right["event_at"] = pd.to_datetime(right.event_at, utc=True).astype("datetime64[ns, UTC]")
    joined = pd.merge_asof(left, right, left_on="decision", right_on="event_at",
                           direction="backward").set_index("decision")
    joined.index = decisions
    joined["funding_age_hours"] = (joined.index.to_series() - joined.funding_time).dt.total_seconds()/3600
    return joined.drop(columns="event_at")


def carry_features(spot, *, perpetual=None, funding=None):
    """Shared frozen causal features, indexed by decision time rather than open."""
    close = _prices(spot, "spot")
    decisions = spot.index + HOUR
    out = pd.DataFrame(index=decisions)
    out["available_at"] = decisions
    out["spot_close"] = close.to_numpy()
    perp_close = (_prices(perpetual, "perpetual").reindex(spot.index)
                  if perpetual is not None else pd.Series(np.nan, index=spot.index))
    out["perp_close"] = perp_close.to_numpy()
    out["basis"] = ((perp_close-close)/close).to_numpy()
    returns = np.log(close/close.shift(1))
    rv = returns.rolling(24, min_periods=24).std(ddof=0)
    out["rv24"] = rv.to_numpy()
    out["rv24_median720"] = rv.shift(1).rolling(720, min_periods=720).median().to_numpy()
    out["return24"] = (close/close.shift(24)-1).to_numpy()
    out = out.join(_known_funding(funding, decisions))
    out["price_ready"] = np.isfinite(out.spot_close) & np.isfinite(out.perp_close)
    finite_funding = np.isfinite(out[["hourly_rate", "hourly_mean6", "funding_z"]]).all(axis=1)
    out["funding_ready"] = finite_funding & out.funding_age_hours.between(0, 9)
    out["max_hold_hours"] = 72
    return out


def cost_hurdles(costs, direction):
    """Unknown cost assumptions fail closed, never default to free trading."""
    if costs is None:
        return np.nan, np.nan
    friction = float(costs.round_trip_one_leg_fraction)
    borrow = float(costs.forecast_borrow_fraction(direction, hours=72))
    if not np.isfinite(friction) or not np.isfinite(borrow) or min(friction, borrow) < 0:
        raise ValueError("Finite nonnegative complete PAXG pair costs required")
    return friction, borrow


def failclosed_inactive(spot, variant):
    """Missing pair context yields neutral instructions without pricing proxies."""
    decisions = spot.index + HOUR
    return pd.DataFrame({"signal": 0, "close_position": True, "ready": False,
                         "position_size": 0., "available_at": decisions,
                         "variant": variant, "max_hold_hours": 72}, index=decisions)


def build_signal(spot, *, perpetual=None, funding=None, variant="31_lowvol_z15",
                 costs=None, **kwargs):
    """Return independent entry and held-position exit instructions."""
    if variant not in VARIANTS:
        raise ValueError("Unknown frozen PAXG regime-carry variant")
    if perpetual is None or funding is None or len(funding) == 0 or costs is None:
        return failclosed_inactive(spot, variant)
    out = carry_features(spot, perpetual=perpetual, funding=funding)
    params = VARIANTS[variant]
    friction, borrow = cost_hurdles(costs, 1)
    ready = out.price_ready & out.funding_ready & np.isfinite(friction+borrow)
    if params["regime"] == "lowvol":
        ready &= np.isfinite(out.rv24) & np.isfinite(out.rv24_median720)
        regime = out.rv24.le(out.rv24_median720)
        exit_regime = pd.Series(False, index=out.index)
    else:
        ready &= np.isfinite(out.return24)
        regime = out.return24.abs().le(.02)
        exit_regime = out.return24.abs().gt(.02)
    entry = (ready & regime & out.funding_z.ge(params["entry_z"]) &
             out.hourly_rate.gt(0) & out.hourly_mean6.gt(0) &
             (72*out.hourly_mean6).gt(friction+borrow))
    out["signal"] = entry.astype(int)
    out["position_size"] = np.where(entry, .03, 0.)
    out["close_position"] = ~ready | out.hourly_rate.le(0) | out.funding_z.le(0) | exit_regime
    out["ready"] = ready
    out["variant"] = variant
    out["forecast_funding_fraction"] = 72*out.hourly_mean6
    out["forecast_borrow_fraction"] = borrow
    out["round_trip_one_leg_fraction"] = friction
    return out
