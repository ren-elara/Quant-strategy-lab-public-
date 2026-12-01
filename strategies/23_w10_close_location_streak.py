"""W10 A: completed-minute one-sided close-location continuation."""
from research.w10_imbalance import PARAMETERS, build

REQUIRED_TIMEFRAMES = ("1m", "1h")
DECISION_TIMEFRAME = "1m"
PARAMETERS = dict(PARAMETERS, variant="A", streak_bars=5)


def build_signal(df, *, value=None, **kwargs):
    return build(df, "A", value, **kwargs)
