"""Frozen class10 overnight displacement / session-open momentum experiment.

Registration: class10_session_open_20261127_v1, RESEARCH_LOG 2026-11-27.
Default plugin is variant A. ``make_variant`` exposes all three frozen rules.
Run the isolated research cycle with::

    .venv/bin/python -m strategies.10_overnight_session_momentum --workers 2

Only real manifest-backed history and the unchanged rolling-fold evaluator
are used. This module also owns the experiment's diagnostics/reporting so no
shared evaluator or another cycle's implementation needs to change.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import math
import multiprocessing
import os
from pathlib import Path
import shutil
import time
import traceback
from types import SimpleNamespace

import numpy as np
import pandas as pd

from .common import result, size
from .multitimeframe import evidence_mask, shared_regime


REGISTRATION = "class10_session_open_20261127_v1"
ROOT = Path(__file__).resolve().parents[1]
REQUIRED_TIMEFRAMES = ("1m", "1h")
DECISION_TIMEFRAME = "1h"
DATA_ASSET = "BTC"
REGIMES = ("trend_up", "trend_down", "chop_lowvol", "chop_highvol", "unknown")
VARIANTS = {
    "A": {"name": "midnight_displacement", "session_hour": 0,
          "overnight_hours": 6, "displacement_atr": .75,
          "confirmation_atr": .25, "max_hold_hours": 6,
          "range_confirmation": False, "volume_confirmation": False},
    "B": {"name": "europe_range_escape", "session_hour": 8,
          "overnight_hours": 15, "displacement_atr": .50,
          "confirmation_atr": .25, "max_hold_hours": 8,
          "range_confirmation": True, "volume_confirmation": False},
    "C": {"name": "us_volume_followthrough", "session_hour": 13,
          "overnight_hours": 16, "displacement_atr": .75,
          "confirmation_atr": .25, "max_hold_hours": 4,
          "range_confirmation": False, "volume_confirmation": True,
          "volume_ratio": 1.25, "volume_lookback": 24},
}
COMMON = {"atr_period": 14, "stop_atr": 2., "target_atr": 4.,
          "trailing": False, "min_trades_90d": 6}
PARAMETERS = {**COMMON, **VARIANTS["A"]}
SWEEPS = {
    "displacement_atr": [.25, .50, .75, 1., 1.25],
    "confirmation_atr": [0., .125, .25, .375, .50],
    "stop_atr": [1., 1.5, 2., 2.5, 3.],
    "target_atr": [2., 3., 4., 5., 6.],
    "max_hold_hours": [2, 4, 6, 8, 10],
}
OVERNIGHT_SWEEPS = {"A": [2, 4, 6, 8, 10], "B": [9, 12, 15, 18, 21],
                    "C": [8, 12, 16, 20, 24]}
SOURCE_FILES = (
    "strategies/10_overnight_session_momentum.py", "strategies/common.py",
    "strategies/multitimeframe.py", "indicators/causal.py",
    "indicators/regime.py", "backtest/runner.py", "backtest/health.py",
    "research/rolling_folds.py", "data/fetch_data.py",
)
_FRAMES = None
_FOLDS = None
_RUN_DIR = None


def _parameters(variant="A", overrides=None):
    p = {**COMMON, **VARIANTS[variant]}
    if overrides:
        if not set(overrides) <= set(p):
            raise ValueError(f"Unknown parameters: {set(overrides) - set(p)}")
        p.update(overrides)
    for key in ("overnight_hours", "max_hold_hours", "volume_lookback"):
        if key in p and (isinstance(p[key], bool) or int(p[key]) != p[key] or p[key] < 1):
            raise ValueError(f"{key} must be a positive integer")
    if p["max_hold_hours"] >= 24:
        raise ValueError("One-entry/day attribution requires hold <24h")
    if not 0 <= p["session_hour"] < 24:
        raise ValueError("Invalid UTC session anchor")
    for key in ("stop_atr", "target_atr", "displacement_atr", "confirmation_atr", "volume_ratio"):
        if key in p and (not np.isfinite(p[key]) or p[key] < 0 or
                         (key in ("stop_atr", "target_atr", "volume_ratio") and p[key] == 0)):
            raise ValueError(f"Invalid {key}")
    return p


def _at_session(values, anchors, index):
    """Exact timestamp lookup; no backfill or future session lookup."""
    return pd.Series(values.reindex(anchors).to_numpy(), index=index)


def _build(df, *, parameters, ablation=None, timeframes=None, regime=None,
           health=None, frequency=None, round_trip_cost=.003):
    if not isinstance(df.index, pd.DatetimeIndex) or df.index.tz is None:
        raise ValueError("Require timezone-aware hourly candles")
    if (not df.index.is_unique or not df.index.is_monotonic_increasing or
            (len(df) > 1 and not (df.index[1:] - df.index[:-1] == pd.Timedelta(hours=1)).all())):
        raise ValueError("Missing/duplicate/unordered real hourly candles")
    if not df.index.equals(df.index.floor("h")):
        raise ValueError("Require UTC-hour candle-open labels")
    if ablation not in (None, "no_displacement", "no_confirmation", "no_range",
                         "no_volume", "no_rule_exit"):
        raise ValueError("Unknown ablation")
    p = parameters
    out = result(df, pd.Series(0, index=df.index), p["stop_atr"], p["target_atr"])
    labels = shared_regime(df, 60, timeframes, regime)
    stamps = df.index.tz_convert("UTC")
    anchors = stamps.normalize() + pd.Timedelta(hours=p["session_hour"])
    anchors = anchors.where(stamps >= anchors, anchors - pd.Timedelta(days=1))
    n = p["overnight_hours"]
    previous_close = _at_session(df.Close.shift(1), anchors, df.index)
    reference_close = _at_session(df.Close.shift(n + 1), anchors, df.index)
    reference_atr = _at_session(out.atr.shift(1), anchors, df.index)
    session_open = _at_session(df.Open, anchors, df.index)
    overnight_high = _at_session(df.High.shift(1).rolling(n, min_periods=n).max(),
                                anchors, df.index)
    displacement = (previous_close - reference_close) / reference_atr.replace(0, np.nan)
    body = (df.Close - df.Open) / reference_atr.replace(0, np.nan)
    ready = (out.atr.notna() & out.atr.gt(0) & labels.notna() &
             previous_close.notna() & reference_close.notna() &
             reference_atr.notna() & reference_atr.gt(0) &
             session_open.notna() & overnight_high.notna())
    allowed = evidence_mask(df, health, frequency) & ready
    impulse_clock = (stamps == anchors)
    entry = pd.Series(impulse_clock, index=df.index) & allowed
    if ablation != "no_displacement":
        entry &= displacement >= p["displacement_atr"]
    if ablation != "no_confirmation":
        entry &= (body >= p["confirmation_atr"]) & (df.Close > previous_close)
    if p["range_confirmation"] and ablation != "no_range":
        entry &= df.Close > overnight_high
    volume_reference = pd.Series(np.nan, index=df.index)
    if p["volume_confirmation"]:
        length = p["volume_lookback"]
        volume_reference = _at_session(df.Volume.shift(1).rolling(length, min_periods=length).median(),
                                       anchors, df.index)
        allowed &= volume_reference.notna() & volume_reference.gt(0)
        entry &= allowed
        if ablation != "no_volume":
            entry &= df.Volume >= p["volume_ratio"] * volume_reference
    room = out.target_distance / df.Close > 2 * round_trip_cost
    out.loc[entry & room, "signal"] = 1
    close_long = (df.Close < session_open) if ablation != "no_rule_exit" else False
    return out.assign(position_size=size(df), regime=labels,
                      eligible_long=allowed, eligible_short=False,
                      close_long=close_long, close_short=True,
                      max_hold_minutes=p["max_hold_hours"] * 60,
                      session_open=session_open, reference_atr=reference_atr,
                      previous_close=previous_close, reference_close=reference_close,
                      overnight_high=overnight_high, displacement_atr=displacement,
                      first_hour_body_atr=body, volume_reference=volume_reference,
                      entry_before_room=entry)


def build_signal(df, *, timeframes=None, regime=None, health=None, frequency=None,
                 round_trip_cost=.003):
    """Conventional plugin entry point: frozen variant A, fail closed."""
    return _build(df, parameters=_parameters("A"), timeframes=timeframes,
                  regime=regime, health=health, frequency=frequency,
                  round_trip_cost=round_trip_cost)


def make_variant(variant, *, overrides=None, ablation=None, capture=None):
    p = _parameters(variant, overrides)

    def build(df, **kwargs):
        decisions = _build(df, parameters=p, ablation=ablation, **kwargs)
        if capture is not None:
            capture["decisions"] = decisions
        return decisions

    return SimpleNamespace(__name__=f"strategies.10_session_{variant}_{p['name']}",
                           REQUIRED_TIMEFRAMES=REQUIRED_TIMEFRAMES,
                           DECISION_TIMEFRAME=DECISION_TIMEFRAME, DATA_ASSET=DATA_ASSET,
                           PARAMETERS=p, build_signal=build)


def _now():
    return datetime.now(timezone.utc).isoformat()


def _safe(value):
    if isinstance(value, dict):
        return {str(k): _safe(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_safe(v) for v in value]
    if isinstance(value, (np.integer, np.bool_)):
        return value.item()
    if isinstance(value, (float, np.floating)):
        return None if np.isnan(value) else ("Infinity" if value == np.inf else
                "-Infinity" if value == -np.inf else float(value))
    if isinstance(value, (pd.Timestamp, Path)):
        return str(value)
    return value


def _write_json(path, value):
    Path(path).write_text(json.dumps(_safe(value), indent=2, allow_nan=False) + "\n")


def _append_progress(message):
    with Path("/tmp/codex_progress_class10.md").open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        f.write(f"- {_now()} {message}\n")
        f.flush()


def _append_log(message):
    with (ROOT / "research/.log.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        with (ROOT / "research/RESEARCH_LOG.md").open("a") as f:
            f.write(message)
            f.flush()
            os.fsync(f.fileno())


def _sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _num(value):
    return float("nan") if value is None else float(value)


def _pf(records):
    pnl = np.array([r["pnl"] for r in records], dtype=float)
    gains, losses = pnl[pnl > 0].sum(), -pnl[pnl < 0].sum()
    return {"trades": len(pnl), "profit_factor": float(gains / losses) if losses else
            (float("inf") if gains else float("nan")), "net_pnl_usd": float(pnl.sum()),
            "gross_profit_usd": float(gains), "gross_loss_usd": float(losses)}


def _audit_data(run_dir):
    from research.rolling_folds import load_history

    manifest = json.loads((ROOT / "data/manifest.json").read_text())
    metadata = manifest.get("history", {}).get("BTC")
    if not metadata:
        raise ValueError("Missing real BTC history")
    if (pd.Timestamp(metadata["start"]) != pd.Timestamp("2024-11-01T00:00Z") or
            pd.Timestamp(metadata["end"]) != pd.Timestamp("2026-11-01T00:00Z")):
        raise ValueError("Manifest is not the preregistered full two-year BTC history")
    audit = {"audit_at": _now(), "asset": "BTC-USDT", "history": metadata,
             "manifest_sha256": _sha(ROOT / "data/manifest.json"), "files": {}}
    declared_audit = manifest.get("asset_coverage", {}).get("BTC", {}).get("spot", {}).get("timeframes", {})
    for interval, record in metadata["timeframes"].items():
        path = ROOT / record["path"]
        if not path.is_file():
            raise ValueError(f"Missing real history: {record['path']}")
        actual = _sha(path)
        declared = record.get("sha256") or declared_audit.get(interval, {}).get("sha256")
        if declared is not None and actual != declared:
            raise ValueError(f"Real history SHA256 mismatch: {interval}")
        audit["files"][interval] = {"path": record["path"], "rows": record["rows"],
                                     "sha256": actual, "manifest_sha256": declared,
                                     "hash_matches": actual == declared if declared else None}
    frames, history, folds = load_history(ROOT, "BTC")
    expected = [("2025-11-01", "2026-02-01"), ("2026-02-01", "2026-05-01"),
                ("2026-05-01", "2026-08-01")]
    if len(folds) != 3 or any((f.oos_start != pd.Timestamp(a, tz="UTC") or
                             f.oos_end != pd.Timestamp(b, tz="UTC"))
                            for f, (a, b) in zip(folds, expected)):
        raise ValueError("Shared evaluator produced unexpected folds")
    audit["folds"] = [f.record() for f in folds]
    audit["full_coverage_validated"] = True
    audit["final_quarter_excluded"] = True
    audit["delivered_frames"] = {k: {"rows": len(v), "first": str(v.index[0]),
                                      "last": str(v.index[-1])} for k, v in frames.items()}
    _write_json(run_dir / "data_audit.json", audit)
    return frames, history, folds


def _causal_audit(frames, folds, run_dir):
    """Real-data prefix checks; these are correctness checks, never selection."""
    from backtest.runner import execution_signals
    from research.rolling_folds import fold_frames

    records = []
    for fold in folds:
        context = fold_frames(frames, fold)
        hourly = context["1h"]
        for variant in VARIANTS:
            module = make_variant(variant)
            full = module.build_signal(hourly, timeframes=context, health=True, frequency=True)
            cutoffs = [fold.oos_start, fold.oos_start + pd.Timedelta(days=40, hours=14)]
            for cutoff in cutoffs:
                prefix = hourly.loc[hourly.index + pd.Timedelta(hours=1) <= cutoff]
                past = module.build_signal(prefix, timeframes={"1h": prefix}, health=True, frequency=True)
                pd.testing.assert_frame_equal(full.loc[past.index], past)
                records.append({"variant": variant, "fold": fold.fold,
                                "check": "completed_real_candle_prefix_invariance", "cutoff": str(cutoff),
                                "passed": True, "prefix_rows": len(past)})
            absent = module.build_signal(hourly, timeframes=context)
            assert not absent.signal.any() and not absent.eligible_long.any()
            assert set(full.signal.unique()) <= {0, 1} and not full.eligible_short.any()
            impulses = full.loc[full.signal == 1]
            assert (impulses.index.hour == module.PARAMETERS["session_hour"]).all()
            assert not impulses.index.normalize().has_duplicates
            if not impulses.empty:
                # A small unmodified real minute slice verifies the shared fill clock.
                when = impulses.index[0]
                minute = context["1m"].loc[when:when + pd.Timedelta(hours=1, minutes=1)]
                mapped = execution_signals(minute, full, 60)
                prior_row = when + pd.Timedelta(minutes=59)
                assert mapped.loc[prior_row, "signal"] == 1
                assert not mapped.loc[mapped.index < prior_row, "signal"].any()
                # The shared engine consumes that row at the S+1h open.
            records.append({"variant": variant, "fold": fold.fold,
                            "check": "long_only_one_daily_impulse_completed_hour_clock_and_missing_evidence_off",
                            "passed": True, "context_final_close": str(hourly.index[-1] + pd.Timedelta(hours=1))})
    _write_json(run_dir / "causal_validation.json", records)
    return records


def _job(variant, fold, scenario, *, kind="primary", axis=None, value=None, ablation=None):
    tag = "primary" if kind == "primary" else (ablation if ablation else f"{axis}_{value:g}")
    job_id = f"{kind}_{variant}_{tag}_f{fold}_{scenario}".replace(".", "p")
    return {"job_id": job_id, "variant": variant, "fold": fold, "scenario": scenario,
            "kind": kind, "axis": axis, "value": value, "ablation": ablation}


def _initialize(frames, folds, run_dir):
    global _FRAMES, _FOLDS, _RUN_DIR
    _FRAMES, _FOLDS, _RUN_DIR = frames, {f.fold: f for f in folds}, Path(run_dir)


def _evaluate_job(job):
    from research.rolling_folds import evaluate_fold

    folder = _RUN_DIR / "evaluations" / job["job_id"]
    if (folder / "result.json").is_file():
        return json.loads((folder / "result.json").read_text())
    started, timer = _now(), time.monotonic()
    capture = {}
    module = make_variant(job["variant"],
                          overrides={job["axis"]: job["value"]} if job["axis"] else None,
                          ablation=job["ablation"], capture=capture)
    try:
        if folder.exists():
            raise ValueError("Incomplete existing artifact directory; inspect before retry")
        row = evaluate_fold(module, _FRAMES, _FOLDS[job["fold"]], job["scenario"],
                            artifact_dir=folder)
        decisions = capture["decisions"]
        fold = _FOLDS[job["fold"]]
        decisions = decisions.loc[(decisions.index + pd.Timedelta(hours=1) >= fold.oos_start) &
                                  (decisions.index + pd.Timedelta(hours=1) < fold.oos_end)]
        decisions.to_csv(folder / "decision_signals.csv.gz", compression="gzip")
        row.update(job)
        row.update(started_at=started, elapsed_seconds=time.monotonic() - timer,
                   evaluation_complete=True, parameters=module.PARAMETERS)
    except Exception as exc:
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "error.txt").write_text(traceback.format_exc())
        row = {**job, "strategy": module.__name__.split(".")[-1],
               **_FOLDS[job["fold"]].record(), "profit_factor": None, "trades": 0,
               "net_return_pct": None, "max_drawdown_pct": None,
               "shadow_profit_factor": None, "shadow_trades": 0,
               "health_eligible_days": 0, "status": f"blocked: {type(exc).__name__}: {exc}",
               "started_at": started, "elapsed_seconds": time.monotonic() - timer,
               "evaluation_complete": False, "parameters": module.PARAMETERS}
    _write_json(folder / "result.json", row)
    return _safe(row)


def _run_jobs(jobs, frames, folds, run_dir, workers, phase):
    results = []
    timer = time.monotonic()
    _initialize(frames, folds, run_dir)
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("fork"),
                             initializer=_initialize, initargs=(frames, folds, run_dir)) as pool:
        futures = {pool.submit(_evaluate_job, job): job for job in jobs}
        for future in as_completed(futures):
            row = future.result()
            results.append(row)
            n = len(results)
            print(f"{phase} {n}/{len(jobs)} {row['job_id']} PF={row.get('profit_factor')} "
                  f"n={row.get('trades')} ({row.get('elapsed_seconds', 0):.2f}s)", flush=True)
            _write_json(run_dir / "run_status.json", {"phase": phase, "completed": n,
                         "expected": len(jobs), "updated_at": _now(),
                         "elapsed_phase_seconds": time.monotonic() - timer})
            if n == 1 or n % 12 == 0 or n == len(jobs):
                _append_progress(f"{phase}: {n}/{len(jobs)} fold evaluations complete; "
                                 f"last {row['job_id']} executable PF={row.get('profit_factor')} "
                                 f"closed trades={row.get('trades')}; no parameter selection.")
    return results


def _graduation(primary):
    records = []
    for variant in VARIANTS:
        group = [r for r in primary if r["variant"] == variant]
        expected = {(f, c) for f in (1, 2, 3) for c in ("base", "stress")}
        complete = len(group) == 6 and {(r["fold"], r["scenario"]) for r in group} == expected
        evaluated = complete and all(r.get("evaluation_complete", False) for r in group)
        known = evaluated and all(not math.isnan(_num(r.get("profit_factor"))) and r["trades"] > 0
                                  for r in group)
        base = [_num(r.get("profit_factor")) for r in group if r["scenario"] == "base"]
        stress_wins = sum(_num(r.get("profit_factor")) > 1 for r in group if r["scenario"] == "stress")
        base_known = complete and len(base) == 3 and all(not math.isnan(pf) for pf in base)
        median = float(np.median(base)) if base_known else float("nan")
        enough = evaluated and all(r["trades"] >= 20 for r in group)
        passed = bool(known and median > 1 and stress_wins >= 2 and enough)
        reasons = []
        if not evaluated:
            reasons.append("missing/blocked fold evaluation")
        if not known:
            reasons.append("unknown/no-trade fold PF")
        if not median > 1:
            reasons.append("median base PF not >1")
        if stress_wins < 2:
            reasons.append("stress PF >1 in fewer than 2/3 folds")
        if not enough:
            reasons.append("fewer than 20 executable trades in at least one fold/scenario")
        records.append({"variant": variant, "complete_six_folds": complete,
                        "all_pf_known": known, "median_base_fold_pf": median,
                        "stress_pf_gt_one_folds": stress_wins,
                        "minimum_executable_trades": min((r["trades"] for r in group), default=0),
                        "every_fold_scenario_20_trades": enough,
                        "verdict": "PASS" if passed else ("FAIL" if evaluated else "blocked"),
                        "reason": "; ".join(reasons) if reasons else "all frozen requirements met"})
    return records


def _diagnostic_jobs(primary):
    lookup = {(r["variant"], r["fold"], r["scenario"]): r for r in primary}
    jobs, reused = [], []
    for variant in VARIANTS:
        axes = {**SWEEPS, "overnight_hours": OVERNIGHT_SWEEPS[variant]}
        if variant == "C":
            axes.update(volume_ratio=[.75, 1., 1.25, 1.5, 2.], volume_lookback=[12, 18, 24, 36, 48])
        for axis, values in axes.items():
            assert len(values) >= 5 and _parameters(variant)[axis] in values
            for value in values:
                for fold in (1, 2, 3):
                    job = _job(variant, fold, "base", kind="sensitivity", axis=axis, value=value)
                    if value == _parameters(variant)[axis]:
                        reused.append({**lookup[(variant, fold, "base")], **job,
                                       "reused_primary_job": lookup[(variant, fold, "base")]["job_id"]})
                    else:
                        jobs.append(job)
        ablations = ["no_displacement", "no_confirmation", "no_rule_exit"]
        if variant == "B":
            ablations.append("no_range")
        if variant == "C":
            ablations.append("no_volume")
        for ablation in ablations:
            for fold in (1, 2, 3):
                for scenario in ("base", "stress"):
                    jobs.append(_job(variant, fold, scenario, kind="ablation", ablation=ablation))
    return jobs, reused


def _regime_breakdown(primary, run_dir):
    breakdown, attribution, candidate_counts = [], [], []
    for row in primary:
        folder = run_dir / "evaluations" / row["job_id"]
        if not row.get("evaluation_complete"):
            continue
        decisions = pd.read_csv(folder / "decision_signals.csv.gz", index_col=0, parse_dates=True)
        impulses = decisions.loc[decisions.signal == 1].copy()
        impulses.index = impulses.index + pd.Timedelta(hours=1)
        impulses["entry_regime"] = impulses.regime.fillna("unknown")
        for regime in REGIMES:
            candidate_counts.append({"variant": row["variant"], "fold": row["fold"],
                                     "scenario": row["scenario"], "regime": regime,
                                     "candidates": int((impulses.entry_regime == regime).sum()),
                                     "completed_decisions": int((decisions.regime.fillna("unknown") == regime).sum())})
        for lane in ("active", "shadow"):
            records = json.loads((folder / f"{lane}_trades.json").read_text())
            matched = []
            for n, trade in enumerate(records):
                exit_stamp = pd.Timestamp(trade["exit"])
                max_age = pd.Timedelta(hours=row["parameters"]["max_hold_hours"])
                candidates = impulses.loc[(impulses.index <= exit_stamp) &
                                           (impulses.index >= exit_stamp - max_age)]
                entry, regime = None, "unknown"
                if len(candidates) == 1:
                    entry = candidates.index[0]
                    regime = str(candidates.entry_regime.iloc[0])
                matched.append({**trade, "entry": str(entry) if entry is not None else None,
                                "entry_regime": regime})
                attribution.append({"variant": row["variant"], "fold": row["fold"],
                                    "scenario": row["scenario"], "lane": lane, "trade": n,
                                    "exit": str(exit_stamp), "entry": str(entry) if entry is not None else None,
                                    "entry_regime": regime, "candidate_count": len(candidates),
                                    "pnl": trade["pnl"], "reason": trade["reason"]})
            for regime in REGIMES:
                subset = [r for r in matched if r["entry_regime"] == regime]
                breakdown.append({"variant": row["variant"], "fold": row["fold"],
                                  "scenario": row["scenario"], "lane": lane,
                                  "regime": regime, **_pf(subset)})
            expected_pf = _num(row.get("profit_factor" if lane == "active" else "shadow_profit_factor"))
            actual = _pf(matched)
            assert len(matched) == row["trades" if lane == "active" else "shadow_trades"]
            assert ((math.isnan(expected_pf) and math.isnan(actual["profit_factor"])) or
                    np.isclose(expected_pf, actual["profit_factor"]))
    pd.DataFrame(breakdown).to_csv(run_dir / "regime_breakdown.csv", index=False)
    pd.DataFrame(attribution).to_csv(run_dir / "trade_entry_attribution.csv", index=False)
    pd.DataFrame(candidate_counts).to_csv(run_dir / "regime_candidates.csv", index=False)
    _write_json(run_dir / "entry_attribution_audit.json", {
        "method": "unique actual scheduled entry impulse within frozen hold interval before exit",
        "trades": len(attribution), "uniquely_attributed": sum(r["candidate_count"] == 1 for r in attribution),
        "unknown_entries": sum(r["candidate_count"] != 1 for r in attribution),
        "entry_regime_classifier": "shared completed-hour ADX14/RV24/prior720"})
    return breakdown


def _fmt(value):
    if value is None:
        return "unknown"
    if isinstance(value, (float, np.floating)):
        return "unknown" if np.isnan(value) else ("inf" if value == np.inf else f"{value:.6f}")
    if value in ("Infinity", "-Infinity"):
        return value
    return str(value).replace("|", "/")


def _table(headers, rows):
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join("---" for _ in headers) + " |"]
    lines.extend("| " + " | ".join(_fmt(v) for v in row) + " |" for row in rows)
    return "\n".join(lines)


def _primary_report(primary, grades):
    rows = sorted(primary, key=lambda r: (r["variant"], r["fold"], r["scenario"]))
    parts = ["Frozen primary preregistration results (executable = active health-gated ledger).",
             "Unknown PF/no-trade folds fail; shadow metrics are shown only as diagnostics.",
             _table(["Variant", "Fold", "Score UTC", "Cost RT bps", "Exec PF", "Exec closed n",
                     "Return %", "MaxDD %", "Shadow PF", "Shadow n", "Health days", "Evaluation status"],
                    [(r["variant"], r["fold"], f"{r.get('oos_start', '')[:10]}..{r.get('oos_end', '')[:10]}",
                      30 if r["scenario"] == "base" else 60, r.get("profit_factor"), r["trades"],
                      r.get("net_return_pct"), r.get("max_drawdown_pct"), r.get("shadow_profit_factor"),
                      r.get("shadow_trades"), r.get("health_eligible_days"), r["status"]) for r in rows]),
             _table(["Variant", "Median base fold PF", "Stress folds PF>1", "Min executable n",
                     "All six PF known", "Verdict", "Reason"],
                    [(r["variant"], r["median_base_fold_pf"], r["stress_pf_gt_one_folds"],
                      r["minimum_executable_trades"], r["all_pf_known"], r["verdict"], r["reason"]) for r in grades])]
    return "\n\n".join(parts)


def _diagnostic_report(diagnostics, regimes):
    parts = ["Robustness diagnostics only; the preregistered hypotheses and graduation decision remain frozen."]
    sweep_rows = [r for r in diagnostics if r["kind"] == "sensitivity"]
    group = {}
    for row in sweep_rows:
        group.setdefault((row["variant"], row["axis"], row["value"]), {})[row["fold"]] = row
    summary = []
    for (variant, axis, value), folds in sorted(group.items()):
        fields = [variant, axis, value]
        for fold in (1, 2, 3):
            r = folds.get(fold)
            fields.append("missing" if r is None else f"{_fmt(r.get('profit_factor'))} / {r['trades']}")
        summary.append(fields)
    parts += ["One-at-a-time BASE cost sweep: PF / executable closed trades for every full scoring fold.",
              _table(["Variant", "Parameter", "Value", "F1 PF/n", "F2 PF/n", "F3 PF/n"], summary)]
    ablations = [r for r in diagnostics if r["kind"] == "ablation"]
    parts += ["Entry/exit ablations, each retaining all other frozen rules, costs, and the independent health gate.",
              _table(["Variant", "Ablation", "Fold", "Scenario", "Exec PF", "Exec n", "Return %", "Shadow PF", "Shadow n"],
                     [(r["variant"], r["ablation"], r["fold"], r["scenario"], r.get("profit_factor"),
                       r["trades"], r.get("net_return_pct"), r.get("shadow_profit_factor"), r.get("shadow_trades"))
                      for r in sorted(ablations, key=lambda r: (r["variant"], r["ablation"], r["fold"], r["scenario"]))])]
    parts += ["Primary trade P&L by regime known at entry. All four shared ADX14/RV24/prior720 regimes and unknown are retained, including empty groups. Active and shadow lanes remain separate.",
              _table(["Variant", "Fold", "Scenario", "Lane", "Entry regime", "Closed n", "PF", "Net P&L USD"],
                     [(r["variant"], r["fold"], r["scenario"], r["lane"], r["regime"], r["trades"],
                       r["profit_factor"], r["net_pnl_usd"]) for r in regimes])]
    return "\n\n".join(parts)


def _artifact_audit(primary, diagnostics, run_dir, before):
    after = {path: _sha(ROOT / path) for path in SOURCE_FILES}
    assert before == after, "A frozen implementation/shared source changed during evaluation"
    sweep = [r for r in diagnostics if r["kind"] == "sensitivity"]
    ablations = [r for r in diagnostics if r["kind"] == "ablation"]
    assert len(primary) == 18 and len(sweep) == 300 and len(ablations) == 66
    assert len({r["job_id"] for r in primary + diagnostics}) == 384
    incomplete = [r["job_id"] for r in primary + diagnostics if not r.get("evaluation_complete")]
    assert not incomplete, f"Blocked evaluations: {incomplete}"
    expected = {(f, c) for f in (1, 2, 3) for c in ("base", "stress")}
    for variant in VARIANTS:
        assert {(r["fold"], r["scenario"]) for r in primary if r["variant"] == variant} == expected
    for r in primary:
        folder = run_dir / "evaluations" / r["job_id"]
        trades = json.loads((folder / "active_trades.json").read_text())
        shadow = json.loads((folder / "shadow_trades.json").read_text())
        assert len(trades) == r["trades"] and len(shadow) == r["shadow_trades"]
        for records in (trades, shadow):
            assert all(pd.Timestamp(r["oos_start"]) <= pd.Timestamp(t["exit"]) < pd.Timestamp(r["oos_end"])
                       for t in records)
            assert all(pd.Timestamp(t["available_at"]) <= pd.Timestamp(r["oos_end"]) for t in records)
    audit = {"validated_at": _now(), "source_hashes_unchanged": before == after,
             "primary_rows": len(primary), "sensitivity_rows": len(sweep),
             "sensitivity_reused_primary_rows": sum("reused_primary_job" in r for r in sweep),
             "ablation_rows": len(ablations), "distinct_actual_evaluations": 324,
             "blocked_rows": incomplete, "exact_primary_folds_and_costs": True,
             "final_holdout_scored": False, "diagnostics_change_graduation": False}
    _write_json(run_dir / "artifact_validation.json", audit)
    return audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--workers", type=int, choices=(1, 2), default=2)
    args = parser.parse_args()
    run_dir = args.run_dir or ROOT / "research/runs" / ("class10_session_open_" +
                datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ"))
    run_dir = run_dir.resolve()
    if not run_dir.is_relative_to(ROOT / "research/runs") or not run_dir.name.startswith("class10_session_open_"):
        raise ValueError("Artifacts must be in this cycle's own class10_session_open_* directory")
    run_dir.mkdir(parents=True, exist_ok=False)
    (run_dir / "evaluations").mkdir()
    prereg = Path("/tmp/class10_preregistration_20261127.md")
    if not prereg.is_file():
        raise ValueError("Preregistration receipt is missing; do not evaluate")
    text = prereg.read_text()
    if REGISTRATION not in text or text not in (ROOT / "research/RESEARCH_LOG.md").read_text():
        raise ValueError("Exact preregistration entry not present in append-only research log")
    (run_dir / "preregistration.md").write_text(text)
    hashes = {path: _sha(ROOT / path) for path in SOURCE_FILES}
    _write_json(run_dir / "frozen_registration.json", {"registration": REGISTRATION,
                "frozen_at": _now(), "preregistration_sha256": _sha(prereg),
                "variants": {v: _parameters(v) for v in VARIANTS}, "source_sha256": hashes,
                "sweeps": SWEEPS, "overnight_sweeps": OVERNIGHT_SWEEPS,
                "graduation": "median base executable fold PF>1 across3; stress PF>1 >=2/3; all6 rows known and >=20 executable closed trades EACH"})
    for path in SOURCE_FILES:
        dest = run_dir / "frozen_sources" / path
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / path, dest)
    print(f"RUN_DIR={run_dir}", flush=True)
    _append_progress(f"Implementation frozen; source/preregistration hashes stored in {run_dir}. Preparing full real-data coverage/hash audit before evaluation.")
    try:
        frames, history, folds = _audit_data(run_dir)
    except (ValueError, KeyError, FileNotFoundError, OSError) as exc:
        verdict = "insufficient real data"
        rows = [{"variant": v, "fold": f, "scenario": c, "status": "blocked",
                 "profit_factor": None, "trades": None, "verdict": verdict}
                for v in VARIANTS for f in (1, 2, 3) for c in ("base", "stress")]
        _write_json(run_dir / "data_block.json", {"verdict": verdict, "reason": str(exc), "rows": rows})
        message = f"\n\n## {_now()} — CLASS10 preregistered results\n\nVerdict: **{verdict}**. Reason: {exc}. No synthetic fallback.\n\n"
        message += _table(["Variant", "Fold", "Scenario", "PF", "Closed n", "Status"],
                          [(r["variant"], r["fold"], r["scenario"], None, None, "blocked") for r in rows])
        _append_log(message + f"\n\nArtifacts: `{run_dir.relative_to(ROOT)}`.\n")
        _append_progress(f"Verdict: {verdict}; {exc}; all18 primary rows blocked, no fabricated metrics.")
        print(verdict, flush=True)
        return 2
    _causal_audit(frames, folds, run_dir)
    _append_progress("Full real BTC two-year file coverage/hashes validated; final quarter removed before plugin calls. Real-data prefix, hourly availability, one-entry/day and missing-evidence checks passed.")
    primary_jobs = [_job(v, f, c) for v in VARIANTS for f in (1, 2, 3) for c in ("base", "stress")]
    primary = _run_jobs(primary_jobs, frames, folds, run_dir, args.workers, "primary")
    pd.DataFrame(primary).to_csv(run_dir / "primary_results.csv", index=False)
    grades = _graduation(primary)
    _write_json(run_dir / "graduation.json", grades)
    pd.DataFrame(grades).to_csv(run_dir / "graduation.csv", index=False)
    primary_text = _primary_report(primary, grades)
    (run_dir / "PRIMARY_RESULTS.md").write_text(primary_text + "\n")
    _append_log(f"\n\n## {_now()} — CLASS10 frozen preregistration PRIMARY RESULTS\n\n"
                f"Registration: `{REGISTRATION}`. Artifacts: `{run_dir.relative_to(ROOT)}`. "
                "Three exact full-quarter folds, no final holdout. Diagnostics follow separately.\n\n" + primary_text + "\n")
    _append_progress("Primary verdicts (frozen): " + "; ".join(f"{r['variant']} {r['verdict']}: {r['reason']}" for r in grades))
    regimes = _regime_breakdown(primary, run_dir)
    diagnostic_jobs, reused = _diagnostic_jobs(primary)
    _write_json(run_dir / "diagnostic_schedule.json", {"new_jobs": diagnostic_jobs, "reused_primary_rows": reused})
    diagnostic = _run_jobs(diagnostic_jobs, frames, folds, run_dir, args.workers, "diagnostics") + reused
    pd.DataFrame(diagnostic).to_csv(run_dir / "diagnostic_results.csv", index=False)
    pd.DataFrame([r for r in diagnostic if r["kind"] == "sensitivity"]).to_csv(run_dir / "sensitivity_results.csv", index=False)
    pd.DataFrame([r for r in diagnostic if r["kind"] == "ablation"]).to_csv(run_dir / "ablation_results.csv", index=False)
    audit = _artifact_audit(primary, diagnostic, run_dir, hashes)
    diagnostic_text = _diagnostic_report(diagnostic, regimes)
    final = (f"# Class10 overnight displacement / session-open momentum\n\n"
             f"Completed {_now()}. Registration `{REGISTRATION}`.\n\n" + primary_text +
             "\n\n" + diagnostic_text + "\n\nArtifact audit: " + json.dumps(_safe(audit)) +
             "\n\nThe fixed UTC sessions are continuous-market proxies. No holdout evidence, "
             "parameter selection, fit, or live-trading promotion is claimed.\n")
    (run_dir / "REPORT.md").write_text(final)
    _append_log(f"\n\n## {_now()} — CLASS10 FINAL robustness diagnostics and verdict\n\n"
                f"Artifacts: `{run_dir.relative_to(ROOT)}`. "
                "Frozen primary verdicts: " + "; ".join(f"**{r['variant']} {r['verdict']}**" for r in grades) +
                ". Graduation was not recalculated from diagnostics.\n\n" + diagnostic_text +
                "\n\nValidation: " + json.dumps(_safe(audit)) + "\n")
    _write_json(run_dir / "run_status.json", {"phase": "complete", "completed_at": _now(),
                "primary_verdicts": grades, "artifact_audit": audit})
    _append_progress(f"COMPLETED {len(primary)} primary + {len(diagnostic)} diagnostic result rows (324 actual evaluate_fold runs;60 primary result reuses). Full locked log tables/report written: {run_dir / 'REPORT.md'}. No fitting, commit, or push.")
    print(json.dumps({"phase": "complete", "run_dir": str(run_dir), "verdicts": _safe(grades)}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
