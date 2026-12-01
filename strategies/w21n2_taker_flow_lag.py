"""W21-N2 causal 1m taker-flow signals.

This module accepts only explicitly labelled Binance USD-M BTCUSDT perpetual
minute frames with a native taker-buy base-volume field. It never infers flow
from candle shape. Signal rows are indexed by the minute open at which the
completed confirmation becomes available.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

VARIANTS = (
    "A_signed_imbalance_zscore",
    "B_imbalance_slope",
    "C_imbalance_volume_interaction",
)
PRIMARY = {
    "imbalance_window_minutes": 15,
    "threshold_quantile": 0.80,
    "holding_period_minutes": 5,
    "lag_depth_minutes": 1,
    "exit_horizon_minutes": 60,
}
SWEEPS = {
    "imbalance_window_minutes": (5, 10, 15, 20, 30),
    "threshold_quantile": (0.70, 0.75, 0.80, 0.85, 0.90),
    "holding_period_minutes": (1, 3, 5, 10, 15),
    "lag_depth_minutes": (1, 2, 3, 5, 10),
    "exit_horizon_minutes": (15, 30, 60, 120, 240),
}
BASE_COST_BPS_PER_SIDE = {"fee": 10.0, "slippage": 5.0}
STRESS_COST_BPS_PER_SIDE = {"fee": 20.0, "slippage": 10.0}
SCORE_REFERENCE_MINUTES = 60
THRESHOLD_REFERENCE_MINUTES = 240
PRODUCT = "binance_usdm_btcusdt_perpetual"
MINUTE_NS = 60_000_000_000


def _buy_volume(frame: pd.DataFrame) -> pd.Series:
    names = (
        "TakerBuyBase", "TakerBuyBaseVolume", "taker_buy_base_volume",
        "Taker buy base asset volume",
    )
    name = next((candidate for candidate in names if candidate in frame.columns), None)
    if name is None:
        raise ValueError("Native taker-buy base volume is required; no proxy is permitted")
    total = frame["Volume"].astype(float)
    buy = frame[name].astype(float)
    if (not np.isfinite(total.to_numpy()).all() or not np.isfinite(buy.to_numpy()).all()
            or (total < 0).any() or (buy < 0).any()
            or (buy > total + np.maximum(1e-12, total.abs() * 1e-9)).any()):
        raise ValueError("Invalid native taker-buy or total base volume")
    return buy


def _validate(frame: pd.DataFrame) -> None:
    required = {"Open", "High", "Low", "Close", "Volume"}
    if not required.issubset(frame.columns):
        raise ValueError(f"Require OHLCV columns: {sorted(required)}")
    if frame.attrs.get("product") != PRODUCT:
        raise ValueError(f"Require frame.attrs['product'] == {PRODUCT!r}")
    index = frame.index
    if (not isinstance(index, pd.DatetimeIndex) or index.tz is None or not index.is_unique
            or not index.is_monotonic_increasing or not index.equals(index.floor("min"))
            or (len(index) > 1 and not np.all(np.diff(index.as_unit("ns").asi8) == MINUTE_NS))):
        raise ValueError("Require a contiguous UTC-aligned one-minute index")
    ohlc = frame[["Open", "High", "Low", "Close"]].astype(float)
    values = ohlc.to_numpy()
    if (not np.isfinite(values).all() or (ohlc <= 0).any().any()
            or (ohlc.High < ohlc[["Open", "Close", "Low"]].max(axis=1)).any()
            or (ohlc.Low > ohlc[["Open", "Close", "High"]].min(axis=1)).any()):
        raise ValueError("Invalid OHLC envelope")
    _buy_volume(frame)


def build_features(frame: pd.DataFrame, window_minutes: int = 15) -> pd.DataFrame:
    """Build completed rolling flow, three scores, and causal thresholds."""
    _validate(frame)
    if window_minutes not in SWEEPS["imbalance_window_minutes"]:
        raise ValueError("Unregistered imbalance window")
    buy = _buy_volume(frame)
    total = frame.Volume.astype(float)
    sell = total - buy
    rolling_buy = buy.rolling(window_minutes, min_periods=window_minutes).sum()
    rolling_sell = sell.rolling(window_minutes, min_periods=window_minutes).sum()
    rolling_total = rolling_buy + rolling_sell
    imbalance = ((rolling_buy - rolling_sell) / rolling_total.replace(0, np.nan))

    ref = SCORE_REFERENCE_MINUTES
    mean = imbalance.rolling(ref, min_periods=ref).mean().shift(1)
    deviation = imbalance.rolling(ref, min_periods=ref).std(ddof=0).shift(1)
    z_imbalance = (imbalance - mean) / deviation.replace(0, np.nan)

    minute_imbalance = ((buy - sell) / total.replace(0, np.nan))
    x = np.arange(window_minutes, dtype=float)
    x = x - x.mean()
    slope = minute_imbalance.rolling(window_minutes, min_periods=window_minutes).apply(
        lambda values: float(np.dot(x, values - values.mean()) / np.dot(x, x)), raw=True
    )

    volume_reference = rolling_total.rolling(ref, min_periods=ref).median().shift(1)
    volume_ratio = rolling_total / volume_reference.replace(0, np.nan)

    scores = pd.DataFrame({
        VARIANTS[0]: z_imbalance,
        VARIANTS[1]: slope,
        VARIANTS[2]: imbalance * volume_ratio,
    }, index=frame.index)
    thresholds = scores.abs().rolling(
        THRESHOLD_REFERENCE_MINUTES, min_periods=THRESHOLD_REFERENCE_MINUTES
    ).quantile(PRIMARY["threshold_quantile"]).shift(1)
    return pd.DataFrame({
        "flow_imbalance": imbalance,
        "rolling_base_volume": rolling_total,
        **{f"score_{name}": scores[name] for name in VARIANTS},
        **{f"threshold_{name}": thresholds[name] for name in VARIANTS},
    }, index=frame.index)


def signals(features: pd.DataFrame, variant: str = VARIANTS[0], *,
            threshold_quantile: float = PRIMARY["threshold_quantile"],
            lag_depth_minutes: int = PRIMARY["lag_depth_minutes"]) -> pd.DataFrame:
    """Apply the fixed score rule and move availability to the requested bar.

    Direction always follows the aggregate buy/sell imbalance, including the
    slope and interaction variants. Holding and exit horizons belong to replay.
    """
    if variant not in VARIANTS:
        raise ValueError("Unknown W21-N2 variant")
    if threshold_quantile not in SWEEPS["threshold_quantile"]:
        raise ValueError("Unregistered threshold quantile")
    if lag_depth_minutes not in SWEEPS["lag_depth_minutes"]:
        raise ValueError("Unregistered entry lag")
    score = features[f"score_{variant}"].astype(float)
    threshold = features[f"threshold_{variant}"].astype(float)
    if threshold_quantile != PRIMARY["threshold_quantile"]:
        threshold = score.abs().rolling(
            THRESHOLD_REFERENCE_MINUTES, min_periods=THRESHOLD_REFERENCE_MINUTES
        ).quantile(threshold_quantile).shift(1)
    direction = np.sign(features.flow_imbalance).astype(float)
    active = score.abs().gt(threshold)
    # Slope confirms increasing pressure in the already observed imbalance side.
    if variant == VARIANTS[1]:
        active &= direction.mul(score).gt(0)
    confirmed = active & direction.notna() & direction.ne(0)
    decision = direction.where(confirmed, 0.0).shift(lag_depth_minutes, fill_value=0.0)
    return pd.DataFrame({"signal": decision.astype("int8")}, index=features.index)


def build_signal(frame: pd.DataFrame, variant: str = VARIANTS[0], *,
                 window_minutes: int = PRIMARY["imbalance_window_minutes"],
                 threshold_quantile: float = PRIMARY["threshold_quantile"],
                 lag_depth_minutes: int = PRIMARY["lag_depth_minutes"]) -> pd.DataFrame:
    features = build_features(frame, window_minutes=window_minutes)
    return signals(features, variant,
                   threshold_quantile=threshold_quantile,
                   lag_depth_minutes=lag_depth_minutes)
