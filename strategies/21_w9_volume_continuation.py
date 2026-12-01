"""W9 volume_continuation: locked completed-minute liquidity-vacuum hypothesis.

Rules: research/hypotheses/w9_implementation_lock_20261127.md.
Synthetic shorts omit borrowing/funding; research only, no live claim.
"""
from research.w9_liquidity_common import DEFAULTS, build
REQUIRED_TIMEFRAMES = ("1m", "1h")
DECISION_TIMEFRAME = "1m"
PARAMETERS = dict(DEFAULTS, variant="volume_continuation")

def build_signal(df, *, timeframes=None, regime=None, health=None, frequency=None,
                 round_trip_cost=.003):
    return build(df, kind="volume_continuation", parameters=PARAMETERS, timeframes=timeframes,
                 regime=regime, health=health, frequency=frequency,
                 round_trip_cost=round_trip_cost)
