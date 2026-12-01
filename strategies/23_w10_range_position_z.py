"""W10 B: completed-minute cumulative range-position continuation."""
from research.w10_imbalance import PARAMETERS, build

REQUIRED_TIMEFRAMES = ("1m", "1h")
DECISION_TIMEFRAME = "1m"
PARAMETERS = dict(PARAMETERS, variant="B", z_threshold=2.)


def build_signal(df, *, value=None, **kwargs):
    return build(df, "B", value, **kwargs)
