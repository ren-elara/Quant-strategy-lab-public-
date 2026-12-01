"""Conservative TERMINAL directional-event probabilities, not barrier odds.

Let log(S[t+h]) ~ Normal(log(anchor), (v*sigma_h)**2), v in [.85,1.15].
For direction d=+1/-1 and strike k>=0, estimate
  P(d*log(S[t+h]/spot) > k*sigma_h).
The strike uses the NOMINAL sigma_h and stays fixed throughout the vol band.
The anchor is the assumed terminal geometric median; anchor=spot is a zero
log-drift model and supplies NO spot mispricing signal by itself. A different
anchor explicitly assumes mean reversion by expiry; this is not a calibrated
BTC forecast. Normal independent increments, square-root horizon variance,
constant conditional parameters, no jumps or spread/fees are assumed.

We take the lowest probability over the continuous +/-15% band, then cap .95.
For this normal location model the derivative has constant sign in v, so the
minimum occurs at a band endpoint (the center is also reported). This is a
model-sensitivity envelope, NOT a statistical confidence interval or a claim
of 95% forecast confidence. Independent up/down lower bounds need not sum 1.

conservative_price is a separate directional haircut to the assumed median:
anchor*exp(-d*.15*sigma_h). It is a PRICE proxy, not a probability or a lower
bound on the mathematical expectation; it must never price a binary contract.
"""
from __future__ import annotations

import math

import numpy as np

from .volmodel import HORIZONS


def _cdf_array(values):
    values = np.asarray(values, dtype=float)
    return np.fromiter((.5 * math.erfc(-x / math.sqrt(2)) for x in values.flat),
                       dtype=float, count=values.size).reshape(values.shape)


def probability_band(spot, anchor, sigma, *, direction=1, strike_sigma=.5):
    """Vector/scalar API; outputs shape follows broadcast input arrays."""
    if direction not in (-1, 1) or not math.isfinite(strike_sigma) or strike_sigma < 0:
        raise ValueError("Require direction +/-1 and finite nonnegative strike_sigma")
    spot, anchor, sigma = np.broadcast_arrays(np.asarray(spot, float),
                                              np.asarray(anchor, float), np.asarray(sigma, float))
    if any((~np.isfinite(x) | (x <= 0)).any() for x in (spot, anchor, sigma)):
        raise ValueError("Require positive finite spot, anchor and horizon sigma")
    z = direction * np.log(anchor / spot) / sigma - strike_sigma
    return np.stack([_cdf_array(z / factor) for factor in (.85, 1., 1.15)])


def conservative_probability(spot, sigma, *, anchor=None, horizon="1h",
                             direction=1, strike_sigma=.5):
    """sigma is already the horizon log standard deviation; no annual units."""
    if horizon not in HORIZONS:
        raise ValueError(f"Unsupported horizon: {horizon}")
    values = probability_band(spot, spot if anchor is None else anchor, sigma,
                              direction=direction, strike_sigma=strike_sigma)
    result = np.minimum(.95, values.min(axis=0))
    return float(result) if result.ndim == 0 else result


def conservative_price(anchor, sigma, direction):
    if direction not in (-1, 1):
        raise ValueError("Require direction +/-1")
    anchor, sigma = np.broadcast_arrays(np.asarray(anchor, float), np.asarray(sigma, float))
    if ((~np.isfinite(anchor) | (anchor <= 0)).any() or
            (~np.isfinite(sigma) | (sigma <= 0)).any()):
        raise ValueError("Require positive finite anchor and sigma")
    return anchor * np.exp(-direction * .15 * sigma)
