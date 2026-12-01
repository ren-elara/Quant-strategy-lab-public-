"""Mechanism fixtures only: never research events, ledgers or performance."""
from dataclasses import asdict

import pandas as pd
import pytest

from strategies.class11_acceptance import build_intents as old_intents
from strategies.class11_range_escape_variants import build_signal
from strategies.class11_whole_candle import B, ARMS, build_intents, configurations


def config(arm="B_whole1", setting="primary"):
    return next(c for c in configurations() if c["variant"] == arm and c["setting"] == setting)


def fixture(side=1, low=102.):
    index = pd.date_range("2025-01-01", periods=33, freq="h", tz="UTC")
    frame = pd.DataFrame(dict(Open=100., High=101., Low=99., Close=100., Volume=10.), index=index)
    frame.loc[index[26], ["Close", "High"]] = [102., 110.]
    frame.loc[index[27], ["Open", "High", "Low", "Close"]] = [103., 111., low, 104.]
    if side < 0:
        frame[["Open", "High", "Low", "Close"]] = 200-frame[["Open", "Low", "High", "Close"]].to_numpy()
    labels = pd.Series("chop_highvol", index=index, dtype="string")
    return frame, labels


def run(frame, labels, arm="B_whole1", setting="primary", **kwargs):
    return build_intents(frame, config(arm, setting), regime=labels,
                         health=True, frequency=True, **kwargs)


@pytest.mark.parametrize("cost", [.003, .006])
def test_exact_close_only_and_original_immediate_parity(cost):
    frame, labels = fixture()
    kwargs = dict(regime=labels, health=True, frequency=True, round_trip_cost=cost)
    pd.testing.assert_frame_equal(build_intents(frame, config("B_accept1"), **kwargs),
                                  old_intents(frame, config("B_accept1"), **kwargs))
    immediate = build_intents(frame, config("D_immediate_B"), **kwargs)
    original = build_signal(frame, B, **kwargs)
    pd.testing.assert_frame_equal(immediate[original.columns], original)


@pytest.mark.parametrize("side", [1, -1])
@pytest.mark.parametrize("low,passed", [(102., True), (101.000001, True), (101., False), (100., False)])
def test_strict_whole_candle_for_both_sides(side, low, passed):
    frame, labels = fixture(side, low)
    treatment, control = run(frame, labels), run(frame, labels, "B_accept1")
    assert control.signal.iloc[27] == side
    assert treatment.signal.iloc[26] == 0
    assert treatment.signal.iloc[27] == (side if passed else 0)
    assert treatment.acceptance_condition_met.iloc[27] == passed
    if not passed:
        assert treatment.pending_result.iloc[27] == "cancel_whole_candle_not_strictly_held"
    assert treatment.stored_boundary.iloc[27] == (101 if side > 0 else 99)
    assert treatment.atr.iloc[26] != treatment.atr.iloc[27]
    assert treatment.stop_distance.iloc[27] == 2*treatment.atr.iloc[27]
    assert treatment.target_distance.iloc[27] == 4*treatment.atr.iloc[27]
    assert treatment.max_hold_minutes.iloc[27] == 720
    assert treatment.decision_available_at.iloc[27] == frame.index[26]+pd.Timedelta(hours=2)
    pd.testing.assert_series_equal(treatment.original_b_impulse, control.original_b_impulse)


@pytest.mark.parametrize("side", [1, -1])
def test_failure_consumes_hour_even_when_confirmation_is_new_escape(side):
    frame, labels = fixture(1, 101.)
    frame.loc[frame.index[27], ["Close", "High"]] = [112., 113.]
    frame.loc[frame.index[28], ["Open", "High", "Low", "Close"]] = [112., 116., 111., 115.]
    if side < 0:
        frame[["Open", "High", "Low", "Close"]] = 200-frame[["Open", "Low", "High", "Close"]].to_numpy()
    out = run(frame, labels)
    assert out.confirmation_due.iloc[27] and not out.pending_started.iloc[27]
    assert out.signal.iloc[27] == 0
    assert out.pending_started.iloc[28] and out.signal.iloc[28] == 0


@pytest.mark.parametrize("at", [26, 27])
@pytest.mark.parametrize("label", ["trend_up", "chop_lowvol", pd.NA])
def test_both_completed_candles_need_highvol_label(at, label):
    frame, labels = fixture()
    labels.iloc[at] = label
    assert run(frame, labels).signal.iloc[27] == 0


def test_missing_next_hour_and_missing_health_fail_closed():
    frame, labels = fixture()
    sparse = frame.drop(frame.index[27])
    out = run(sparse, labels.reindex(sparse.index))
    assert not out.signal.any()
    assert out.pending_result.loc[frame.index[28]] == "cancel_missing_next_hour"
    out = build_intents(frame, config(), regime=labels)
    assert not out.signal.any() and out.acceptance_condition_met.iloc[27]


def test_prefix_future_and_volume_independence():
    frame, labels = fixture()
    out = run(frame, labels)
    for cut in (26, 27):
        pd.testing.assert_frame_equal(out.iloc[:cut+1], run(frame.iloc[:cut+1], labels.iloc[:cut+1]))
        changed = frame.copy()
        changed.iloc[cut+1:, :4] *= 1.7
        changed.iloc[cut+1:, 4] *= 3
        pd.testing.assert_frame_equal(out.iloc[:cut+1], run(changed, labels).iloc[:cut+1])
    frame.Volume *= 1000
    pd.testing.assert_frame_equal(out, run(frame, labels))


def test_ablation_identities_and_only_two_named_diagnostics():
    frame, labels = fixture()
    pd.testing.assert_frame_equal(run(frame, labels, setting="no_whole_candle"),
                                  run(frame, labels, "B_accept1"))
    pd.testing.assert_frame_equal(run(frame, labels, setting="no_trailing"), run(frame, labels))
    assert not config(setting="no_trailing")["trailing"]
    assert set(a for a, s in ARMS.items() if s["role"] == "diagnostic") == {"D_immediate_B", "D_delay1"}
    assert len(configurations()) == 88
    assert set(asdict(B)) == {"entry_channel", "atr_period", "stop_atr", "target_atr", "max_hold_hours"}


def test_delay_diagnostic_ignores_both_acceptance_conditions():
    frame, labels = fixture(low=100.)
    frame.loc[frame.index[27], "Close"] = 100.
    assert run(frame, labels, "D_delay1").signal.iloc[27] == 1
    assert run(frame, labels, "B_accept1").signal.iloc[27] == 0
    assert run(frame, labels).signal.iloc[27] == 0
