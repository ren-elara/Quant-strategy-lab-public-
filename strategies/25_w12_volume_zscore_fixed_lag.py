"""W12/S25 A: volume z-score surge followed by a fixed completed-bar lag."""
from research.w12_volume_lag import PARAMETERS, build_signal as _build

REQUIRED_TIMEFRAMES = ("1m", "1h")
DECISION_TIMEFRAME = "1m"


def build_signal(df, *, volume_percentile=90, lag=2, **kwargs):
    return _build(df, variant="A", volume_percentile=volume_percentile, lag=lag, **kwargs)
