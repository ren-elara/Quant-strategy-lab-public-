"""Explicit spot-price analogue of a conservative binary-value edge scanner.

The prior-only 60m-half-life EWMA of log closes is the anchor. Assuming full
mean reversion to it by the chosen horizon is a research hypothesis, NOT a
fact implied by volatility. Prices are normalized by that anchor: quote=S/A,
long fair=exp(-.15*sigma_h), short fair=exp(+.15*sigma_h). Directional edge is
fair-quote (long) or quote-fair (short). Require edge >= max(min_edge,
relative_edge*fair), defaults .03 and .05. Thus .03 means 3% OF ANCHOR, not
3 cents/BTC or 3 percentage points of event probability. These thresholds
are deliberately demanding; no conversion of a probability into BTC dollars.

Sizing uses quarter Kelly max(0, p-(1-p)/b)/4 with b=target/stop=1 and caps
GROSS NOTIONAL at 3% of equity. p is conservative terminal strike probability;
it is NOT a barrier win probability. This is an explicitly heuristic sizing
proxy, not optimal Kelly for stopped continuous spot payoffs. Stops/targets
are 0.5 nominal sigma in price-linear units; expire h minutes after entry.
The base engine can consume signal/stop_distance/target_distance and extended
eligibility/time-limit columns, but IGNORES equity_fraction and p. Use the
pricing.eval replay to evaluate this sizing. Never silently use engine sizing.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math

import numpy as np
import pandas as pd

from .fairvalue import conservative_price, conservative_probability
from .volmodel import HORIZONS, validate_candles, volatility_frame


@dataclass(frozen=True)
class EdgeConfig:
    horizon: str = "1h"
    min_edge: float = .03
    relative_edge: float = .05
    strike_sigma: float = .5
    anchor_half_life_minutes: float = 60.
    max_equity_fraction: float = .03

    def __post_init__(self):
        if self.horizon not in HORIZONS:
            raise ValueError("Unsupported horizon")
        for name in ("min_edge", "relative_edge", "strike_sigma", "anchor_half_life_minutes",
                     "max_equity_fraction"):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be positive finite")
        if self.max_equity_fraction > .03:
            raise ValueError("Per-trade notional may not exceed 3% equity")


def quarter_kelly(probability, payoff_ratio=1., *, cap=.03):
    probability = np.asarray(probability, dtype=float)
    if ((~np.isfinite(probability) | (probability < 0) | (probability > 1)).any() or
            not math.isfinite(payoff_ratio) or payoff_ratio <= 0 or
            not math.isfinite(cap) or not 0 < cap <= .03):
        raise ValueError("Invalid sizing input")
    return np.minimum(cap, .25 * np.maximum(0, probability - (1 - probability) / payoff_ratio))


def build_signal(candles, config=None, *, vol=None):
    """Causal full-history signal frame on the engine's prior-row convention.

    Every row uses its own completed close and prior closes only. A row labeled
    t is available at t+1m, executable at that next candle's open. All supplied
    candles must be closed. Optional vol must be computed from exactly these
    candles by volatility_frame; it is an internal reuse hook for the evaluator.
    """
    config = EdgeConfig() if config is None else config
    validate_candles(candles)
    vol = volatility_frame(candles) if vol is None else vol
    if not vol.index.equals(candles.index):
        raise ValueError("Volatility index must match candle index")
    anchor = np.exp(np.log(candles.Close).ewm(halflife=config.anchor_half_life_minutes,
                    adjust=False, min_periods=60).mean().shift(1))
    sigma = vol[f"sigma_{config.horizon}"]
    ready = anchor.notna() & sigma.notna() & vol.ready.astype(bool)
    out = pd.DataFrame(index=candles.index)
    out["signal"] = 0
    out["anchor"] = anchor
    out["horizon_sigma"] = sigma
    out["ready"] = ready
    for name in ("conservative_probability", "conservative_value", "normalized_quote",
                 "normalized_fair_value", "edge", "edge_threshold"):
        out[name] = np.nan
    out["equity_fraction"] = 0.
    out["stop_distance"] = candles.Close * sigma * config.strike_sigma
    out["target_distance"] = out.stop_distance
    out["max_hold_minutes"] = HORIZONS[config.horizon]
    out["eligible_long"] = True
    out["eligible_short"] = True
    out["close_long"] = False
    out["close_short"] = False
    for direction in (1, -1):
        spot, median, sd = candles.Close.loc[ready], anchor.loc[ready], sigma.loc[ready]
        fair = conservative_price(median, sd, direction)
        quote = spot / median
        normalized_fair = fair / median
        edge = direction * (normalized_fair - quote)
        threshold = np.maximum(config.min_edge, config.relative_edge * normalized_fair)
        p = conservative_probability(spot, sd, anchor=median, horizon=config.horizon,
                                     direction=direction, strike_sigma=config.strike_sigma)
        fractions = quarter_kelly(p, cap=config.max_equity_fraction)
        eligible = (edge >= threshold) & (fractions > 0)
        chosen = spot.index[eligible]
        out.loc[chosen, "signal"] = direction
        for name, values in (("conservative_probability", p), ("conservative_value", fair),
                             ("normalized_quote", quote), ("normalized_fair_value", normalized_fair),
                             ("edge", edge), ("edge_threshold", threshold),
                             ("equity_fraction", fractions)):
            out.loc[chosen, name] = np.asarray(values)[eligible]
    return out


def scan(candles, *, as_of=None, min_edge=.03):
    """Return latest executable research candidates over 15m/1h/4h.

    as_of filters out incomplete candles. Without it the caller certifies all
    candles are completed; no stream observation is interpreted as a close.
    Returned dictionaries include signal-interface fields, sizing and units.
    """
    if as_of is not None:
        as_of = pd.Timestamp(as_of)
        if as_of.tzinfo is None:
            raise ValueError("as_of must be timezone-aware")
        candles = candles.loc[candles.index + pd.Timedelta(minutes=1) <= as_of]
    validate_candles(candles)
    if candles.empty:
        return []
    vol = volatility_frame(candles)
    candidates = []
    for horizon in HORIZONS:
        config = EdgeConfig(horizon=horizon, min_edge=min_edge)
        row = build_signal(candles, config, vol=vol).iloc[-1]
        if row.signal:
            candidates.append({**row.to_dict(), "horizon": horizon,
                "symbol": "BTC-USDT", "config": asdict(config),
                "available_at": (candles.index[-1] + pd.Timedelta(minutes=1)).isoformat(),
                "edge_units": "fraction_of_anchor", "sizing": "gross_notional_fraction"})
    return candidates
