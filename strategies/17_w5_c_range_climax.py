"""W5-C: expanded candle range, upper-range close and volume climax."""
from importlib import import_module

_common = import_module("research.w5_liquidation_common")
REQUIRED_TIMEFRAMES = ("1h", "1m")
DECISION_TIMEFRAME = "1h"
VARIANT = "C"
PARAMETERS = dict(_common.COMMON_PARAMETERS)
DIAGNOSTIC_INVERT = False
DIAGNOSTIC_ROOM_COST = None


def build_signal(df, *, timeframes=None, regime=None, health=None, frequency=None,
                 round_trip_cost=0.003):
    if DIAGNOSTIC_ROOM_COST is not None:
        round_trip_cost = DIAGNOSTIC_ROOM_COST
    return _common.build_variant(
        df, variant=VARIANT, parameters=PARAMETERS, timeframes=timeframes,
        regime=regime, health=health, frequency=frequency,
        round_trip_cost=round_trip_cost, diagnostic_invert=DIAGNOSTIC_INVERT,
    )
