"""Task 17 frozen premium-only equal-unit hedge; requires two-leg execution.

Open-labelled hourly closes become available at open+1h. Consumers must fill
both legs at the following actual Open, never feed this to a directional
single-price simulator. Conditional maker fills, not measured fill probability.
Historical loading is read-only; fold evaluation belongs to Task 17.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from strategies.multitimeframe import evidence_mask
from pricing.carry_calibrated import COSTS, GROSS_CAP, HOUR

DECISION_TIMEFRAME = "1h"
REQUIRED_TIMEFRAMES = ("1h",)
POSITION_MODEL = "long-spot-short-perpetual"
PARAMETERS = {"entry_bps": 29., "stress_entry_bps": 57., "exit_bps": 1.,
              "max_hold_bars": 720, "gross_cap": GROSS_CAP, "min_trades_90d": 6}


def build_signal(df, *, perpetual=None, timeframes=None, health=None,
                 frequency=None, scenario="base", **kwargs):
    if scenario not in ("base", "stress"):
        raise ValueError("Unknown basis cost scenario")
    perp = perpetual if perpetual is not None else (timeframes or {}).get("perpetual")
    prices = pd.Series(np.nan, index=df.index) if perp is None else perp.Close.reindex(df.index)
    ready = np.isfinite(df.Close) & df.Close.gt(0) & np.isfinite(prices) & prices.gt(0)
    basis = ((prices - df.Close) / df.Close).where(ready)
    eligible = ready & evidence_mask(df, health, frequency)
    threshold = (COSTS[scenario].round_trip_bps + 4 * (1 if scenario == "base" else 2) + 1) / 10000
    return pd.DataFrame({"signal": (eligible & basis.ge(threshold)).astype(int),
                         "basis": basis, "basis_bps": basis * 10000,
                         "available_at": df.index + HOUR,
                         "eligible_long": eligible, "eligible_short": False,
                         "close_long": basis.le(.0001), "close_short": False,
                         "position_size": GROSS_CAP, "max_hold_minutes": 43200,
                         "regime": "basis"}, index=df.index)


def load_cache_signals(root, *, scenario="base", health=None, frequency=None):
    """Load preregistered real caches without evaluating folds or writing data."""
    from data.carry_history import load_perpetual_cache
    from data.fetch_data import validate
    root = Path(root)
    spot = pd.read_csv(root / "data/history/BTC-USDT_1h.csv.gz", index_col=0, parse_dates=True)
    spot.index = pd.to_datetime(spot.index, utc=True)
    validate(spot, spot.index[0], spot.index[-1] + HOUR, 60)
    perp = load_perpetual_cache(root / "data/funding_history/BTCUSDT_perp_1h.json")
    return build_signal(spot, perpetual=perp, scenario=scenario, health=health, frequency=frequency)
