"""C11-N2: one additional whole-candle condition on the frozen C11-N1 clock.

These are conditional intents, not fills or independent funded accounts.
The original pending machine consumes the next candle even if its wick fails.
"""
from dataclasses import asdict, replace

import numpy as np

from strategies.class11_acceptance import B, build_intents as close_only_intents
from strategies.class11_range_escape_variants import GRIDS

ARMS = {
    "B_accept1": dict(role="primary_control", mode="accept", trailing=True),
    "B_whole1": dict(role="primary_treatment", mode="whole", trailing=True),
    "D_immediate_B": dict(role="diagnostic", mode="immediate", trailing=True),
    "D_delay1": dict(role="diagnostic", mode="delay", trailing=True),
}
ABLATIONS = ("no_whole_candle", "no_trailing", "no_regime_departure", "no_time_limit")


def configurations():
    configs = []
    for arm, spec in ARMS.items():
        configs.append(dict(variant=arm, setting="primary", kind=(
            "primary" if spec["role"].startswith("primary_") else "diagnostic"),
            axis="primary", value=None, parameters=asdict(B), ablation=None, **spec))
        for axis, values in GRIDS["H11B_day24"].items():
            for value in values:
                if value != getattr(B, axis):
                    configs.append(dict(variant=arm, setting=f"{axis}_{value:g}",
                        kind="sensitivity", axis=axis, value=value,
                        parameters=asdict(replace(B, **{axis: value})), ablation=None, **spec))
    for ablation in ABLATIONS:
        spec = {**ARMS["B_whole1"], "trailing": ablation != "no_trailing"}
        configs.append(dict(variant="B_whole1", setting=ablation, kind="ablation",
            axis=ablation, value=None, parameters=asdict(B), ablation=ablation, **spec))
    return configs


def build_intents(frame, config, **kwargs):
    """Retain close-only output exactly; reject only treatment wick violations.

    Low > stored upper boundary is necessary for longs; High < stored lower
    boundary for shorts. OHLC includes both opens and closes, so no tolerance,
    current rolling boundary, extra waiting candle or volume rule is used.
    """
    if config["mode"] not in {"whole", "accept", "immediate", "delay"}:
        raise ValueError("Unknown acceptance mode")
    wrapped = dict(config)
    if wrapped["mode"] == "whole":
        wrapped["mode"] = "accept"
    if wrapped["ablation"] == "no_whole_candle":
        wrapped["ablation"] = None
    out = close_only_intents(frame, wrapped, **kwargs)
    use_whole = config["mode"] == "whole" and config["ablation"] != "no_whole_candle"
    if use_whole:
        held = np.where(out.setup_direction.eq(1), frame.Low.gt(out.stored_boundary),
                        frame.High.lt(out.stored_boundary))
        rejected = out.confirmation_due & out.acceptance_condition_met & ~held
        out.loc[rejected, "signal"] = 0
        out.loc[rejected, "acceptance_condition_met"] = False
        out.loc[rejected, "pending_result"] = "cancel_whole_candle_not_strictly_held"
    return out
