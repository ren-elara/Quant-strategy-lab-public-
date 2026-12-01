"""Mechanism controls only; synthetic fixtures are not research observations."""
from dataclasses import asdict

import numpy as np
import pandas as pd
import pytest

from strategies.class11_acceptance import B, ARMS, configurations, build_intents
from strategies.class11_range_escape_variants import build_signal


def fixture():
    index = pd.date_range("2025-01-01", periods=33, freq="h", tz="UTC")
    frame = pd.DataFrame(dict(Open=100., High=101., Low=99., Close=100., Volume=10.), index=index)
    # Signal high moves the next rolling channel to 110, but stored boundary is 101.
    frame.loc[index[26], ["Close", "High"]] = [102., 110.]
    frame.loc[index[27], ["Close", "High"]] = [103., 111.]
    labels = pd.Series("chop_highvol", index=index, dtype="string")
    return frame, labels


def config(arm="B_accept1", setting="primary"):
    return next(c for c in configurations() if c["variant"] == arm and c["setting"] == setting)


def run(frame, labels, arm="B_accept1", setting="primary", **kwargs):
    return build_intents(frame, config(arm, setting), regime=labels,
                         health=True, frequency=True, **kwargs)


@pytest.mark.parametrize("tier", [.003, .006])
def test_control_is_exact_unchanged_b(tier):
    frame, labels = fixture()
    out = run(frame, labels, "B_control", round_trip_cost=tier)
    original = build_signal(frame, B, regime=labels, health=True, frequency=True, round_trip_cost=tier)
    pd.testing.assert_frame_equal(out[original.columns], original, check_flags=False)


@pytest.mark.parametrize("side", [1, -1])
def test_accepts_stored_boundary_and_confirmation_atr(side):
    frame, labels = fixture()
    if side < 0:
        frame[["Open", "High", "Low", "Close"]] = 200 - frame[["Open", "Low", "High", "Close"]].to_numpy()
    out = run(frame, labels)
    assert out.signal.iloc[26] == 0 and out.signal.iloc[27] == side
    assert out.stored_boundary.iloc[27] == (101 if side > 0 else 99)
    assert out.atr.iloc[26] != out.atr.iloc[27]
    assert out.stop_distance.iloc[27] == 2 * out.atr.iloc[27]
    assert out.target_distance.iloc[27] == 4 * out.atr.iloc[27]
    assert out.max_hold_minutes.iloc[27] == 720
    assert out.decision_available_at.iloc[27] == frame.index[26] + pd.Timedelta(hours=2)


@pytest.mark.parametrize("close", [101., 100.])
def test_boundary_equality_or_reentry_cancels(close):
    frame, labels = fixture()
    frame.loc[frame.index[27], "Close"] = close
    out = run(frame, labels)
    assert not out.signal.any()
    assert out.pending_result.iloc[27] == "cancel_boundary_not_strictly_held"
    assert run(frame, labels, "D_delay1").signal.iloc[27] == 1


def test_consumed_confirmation_does_not_renew_even_new_breakout():
    frame, labels = fixture()
    frame.loc[frame.index[27], ["Close", "High"]] = [112., 113.]
    frame.loc[frame.index[28], ["Close", "High"]] = [114., 115.]
    out = run(frame, labels)
    assert out.signal.iloc[27] == 1 and not out.pending_started.iloc[27]
    assert out.pending_started.iloc[28] and out.signal.iloc[28] == 0
    labels.iloc[27] = "trend_up"
    out = run(frame, labels)
    assert not out.pending_started.iloc[27] and out.signal.iloc[27] == 0
    assert out.pending_started.iloc[28]


@pytest.mark.parametrize("at", [26, 27])
@pytest.mark.parametrize("label", ["trend_up", "chop_lowvol", pd.NA])
def test_both_completed_candles_must_have_regime(at, label):
    frame, labels = fixture()
    labels.iloc[at] = label
    assert run(frame, labels).signal.iloc[27] == 0


def test_gap_missing_health_and_no_volume_dependency():
    frame, labels = fixture()
    sparse = frame.drop(frame.index[27])
    out = run(sparse, labels.reindex(sparse.index))
    assert not out.signal.any()
    assert out.pending_result.loc[frame.index[28]] == "cancel_missing_next_hour"
    out = build_intents(frame, config(), regime=labels)
    assert not out.signal.any() and out.acceptance_condition_met.iloc[27]
    base = run(frame, labels)
    frame.Volume *= 999
    pd.testing.assert_frame_equal(base, run(frame, labels))


def test_causal_prefix_and_future_perturbation():
    frame, labels = fixture()
    out = run(frame, labels)
    for cut in (26, 27):
        pd.testing.assert_frame_equal(out.iloc[:cut+1], run(frame.iloc[:cut+1], labels.iloc[:cut+1]))
        changed = frame.copy()
        changed.iloc[cut+1:, :4] *= 1.7
        pd.testing.assert_frame_equal(out.iloc[:cut+1], run(changed, labels).iloc[:cut+1])


def test_matrix_fixed_confirmation_and_pure_ablation_identities():
    configs = configurations()
    assert len(configs) == 88 and len(ARMS) == 4
    assert len({(c['variant'], c['setting']) for c in configs}) == 88
    assert all(c['parameters']['atr_period'] == 14 for c in configs if c['kind'] != 'sensitivity')
    assert set(asdict(B)) == {'entry_channel', 'atr_period', 'stop_atr', 'target_atr', 'max_hold_hours'}
    frame, labels = fixture()
    a = run(frame, labels, setting='no_confirmation')
    b = run(frame, labels, 'B_control')
    pd.testing.assert_frame_equal(a, b)
    pd.testing.assert_frame_equal(run(frame, labels, setting='no_trailing'),
                                  run(frame, labels, 'D_accept1_no_trailing'))
