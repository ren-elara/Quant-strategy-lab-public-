"""W10 C: completed-minute body-dominance burst continuation."""
from research.w10_imbalance import PARAMETERS, build

REQUIRED_TIMEFRAMES = ("1m", "1h")
DECISION_TIMEFRAME = "1m"
PARAMETERS = dict(PARAMETERS, variant="C", z_threshold=2.)


def build_signal(df, *, value=None, **kwargs):
    return build(df, "C", value, **kwargs)
