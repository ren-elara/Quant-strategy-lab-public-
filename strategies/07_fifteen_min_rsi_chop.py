"""Class07: preregistered BTC-USDT prior-session liquidity sweep reversals.

The conventional slot 07 retains its RSI/z-score mean-reversion API.
Session-sweep research uses ``build_signal_variant`` or an explicit ``variant``;
H07A, H07B and H07C retain their distinct frozen hypotheses.
All decisions use completed 15m candles, completed prior UTC sessions and the
shared completed-hour ADX14/RV24/prior-720 classifier. No parameters are fitted.

Run the complete registered experiment with::

    python -m strategies.07_fifteen_min_rsi_chop --research-run RUN_DIRECTORY

Research orchestration also lives here to keep implementation in slot 07.
The shared evaluator and its risk, health, fill and cost rules are unchanged.
Shorts use synthetic directional accounting on real spot prices: borrow/funding
and live short feasibility are not established by this research engine.
"""
from __future__ import annotations

from functools import partial
from pathlib import Path
from types import SimpleNamespace
import argparse
import hashlib
import json
import math
import time

import numpy as np
import pandas as pd

from indicators.causal import atr, rsi, sma, zscore
from indicators.regime import classify_regime
from .common import result, size
from .multitimeframe import available, evidence_mask, shared_regime

REQUIRED_TIMEFRAMES = ("15m", "1h", "1m")
DECISION_TIMEFRAME = "15m"
DATA_ASSET = "BTC"
VARIANTS = {
    "H07A_prior_day_wick": {
        "session_hours": 24, "pattern": "wick", "depth_atr": .05,
        "reclaim_atr": .05, "wick_fraction": .50, "volume_multiple": None,
        "stop_atr": 2., "target_atr": 3., "max_hold_bars": 16,
    },
    "H07B_8h_volume_wick": {
        "session_hours": 8, "pattern": "volume_wick", "depth_atr": .10,
        "reclaim_atr": .05, "wick_fraction": .40, "volume_multiple": 1.50,
        "stop_atr": 2., "target_atr": 3.5, "max_hold_bars": 12,
    },
    "H07C_prior_day_two_bar": {
        "session_hours": 24, "pattern": "two_bar", "depth_atr": .10,
        "reclaim_atr": .10, "wick_fraction": None, "volume_multiple": None,
        "stop_atr": 2., "target_atr": 4., "max_hold_bars": 24,
    },
}
DEFAULT_VARIANT = "H07A_prior_day_wick"
PARAMETERS = {"rsi_period": 14, "zscore_period": 20, "sma_period": 20,
              "atr_period": 14, "oversold": 30, "overbought": 70,
              "z_entry": 2, "stop_atr": 1.5, "target_atr": 2,
              "trailing": False, "max_hold_bars": 8, "min_trades_90d": 24}
REGIMES = ("trend_up", "trend_down", "chop_highvol", "chop_lowvol")


def prior_session_levels(df, session_hours):
    """Previous complete UTC session, known at this candle's session open.

    Shift complete buckets before mapping to candle-open session keys. The
    partially observed current bucket cannot affect any past reference row.
    A missing bucket invalidates the reference, never reviving an older one.
    """
    if session_hours not in (8, 24):
        raise ValueError("Only registered UTC 8h and 24h sessions are supported")
    if (not isinstance(df.index, pd.DatetimeIndex) or df.index.tz is None
            or not df.index.is_unique or not df.index.is_monotonic_increasing):
        raise ValueError("Ordered unique timezone-aware completed candles required")
    utc_index = df.index.tz_convert("UTC")
    if not utc_index.equals(utc_index.floor("15min")):
        raise ValueError("Decision candles must use aligned 15m open labels")
    source = df.set_axis(utc_index)
    grouped = source.resample(f"{session_hours}h", origin="start_day",
                              closed="left", label="left")
    levels = grouped.agg({"High": "max", "Low": "min"})
    levels.loc[grouped.size() != session_hours * 4, :] = np.nan
    previous = levels.shift(1).reindex(utc_index.floor(f"{session_hours}h"))
    previous.index = df.index
    return previous.rename(columns={"High": "prior_high", "Low": "prior_low"})


def build_signal_variant(df, *, timeframes=None, regime=None, health=None,
                         frequency=None, round_trip_cost=.003,
                         variant=DEFAULT_VARIANT, overrides=None,
                         ablation=None, regime_only=None):
    """Frozen completed-bar rules; overrides are registered diagnostics only."""
    if variant not in VARIANTS:
        raise ValueError(f"Unknown preregistered variant: {variant}")
    if ablation not in (None, "entry_no_rejection", "exit_no_midpoint"):
        raise ValueError("Unknown registered ablation")
    if regime_only is not None and regime_only not in REGIMES:
        raise ValueError("Unknown shared regime")
    config = {**VARIANTS[variant], **(overrides or {})}
    a = atr(df.High, df.Low, df.Close, 14)
    references = prior_session_levels(df, config["session_hours"])
    high, low = references.prior_high, references.prior_low
    midpoint = (high + low) / 2
    labels = shared_regime(df, 15, timeframes, regime)
    sessions = df.index.tz_convert("UTC").floor(f"{config['session_hours']}h")
    # This final candle becomes available at the next session's open.
    within_session = sessions == (df.index.tz_convert("UTC") +
                                  pd.Timedelta(minutes=15)).floor(f"{config['session_hours']}h")
    ready = (a.notna() & (a > 0) & high.notna() & low.notna() & (high > low)
             & labels.notna() & pd.Series(within_session, index=df.index))
    eligible = (ready & evidence_mask(df, health, frequency)).fillna(False)
    if regime_only is not None:
        eligible &= labels.eq(regime_only).fillna(False)

    if config["pattern"] == "two_bar":
        session_series = pd.Series(sessions, index=df.index)
        same_session = session_series.eq(session_series.shift(1))
        consecutive = df.index.to_series().diff().eq(pd.Timedelta(minutes=15))
        long = (same_session & consecutive & (df.Low.shift(1) < low - config["depth_atr"] * a.shift(1))
                & (df.Close.shift(1) < low))
        short = (same_session & consecutive & (df.High.shift(1) > high + config["depth_atr"] * a.shift(1))
                 & (df.Close.shift(1) > high))
        if ablation != "entry_no_rejection":
            long &= ((df.Close >= low + config["reclaim_atr"] * a)
                     & (df.Close > df.High.shift(1)))
            short &= ((df.Close <= high - config["reclaim_atr"] * a)
                      & (df.Close < df.Low.shift(1)))
    else:
        long = df.Low < low - config["depth_atr"] * a
        short = df.High > high + config["depth_atr"] * a
        if ablation != "entry_no_rejection":
            span = (df.High - df.Low).replace(0, np.nan)
            lower_wick = (df[["Open", "Close"]].min(axis=1) - df.Low) / span
            upper_wick = (df.High - df[["Open", "Close"]].max(axis=1)) / span
            long &= ((df.Close >= low + config["reclaim_atr"] * a) & (df.Close > df.Open)
                     & (lower_wick >= config["wick_fraction"]))
            short &= ((df.Close <= high - config["reclaim_atr"] * a) & (df.Close < df.Open)
                      & (upper_wick >= config["wick_fraction"]))
        if config["pattern"] == "volume_wick":
            volume_reference = df.Volume.shift(1).rolling(20, min_periods=20).mean()
            unusual_volume = df.Volume >= config["volume_multiple"] * volume_reference
            long &= unusual_volume
            short &= unusual_volume

    room = config["target_atr"] * a / df.Close > 2 * round_trip_cost
    signal = pd.Series(0, index=df.index, dtype=int)
    signal.loc[eligible & room & long.fillna(False) & ~short.fillna(False)] = 1
    signal.loc[eligible & room & short.fillna(False) & ~long.fillna(False)] = -1
    close_long = df.Close >= midpoint
    close_short = df.Close <= midpoint
    if ablation == "exit_no_midpoint":
        close_long = close_short = pd.Series(False, index=df.index)
    return pd.DataFrame({
        "signal": signal, "atr": a, "stop_distance": config["stop_atr"] * a,
        "target_distance": config["target_atr"] * a, "regime": labels,
        "eligible_long": eligible, "eligible_short": eligible,
        "close_long": close_long.fillna(False), "close_short": close_short.fillna(False),
        "max_hold_minutes": config["max_hold_bars"] * 15,
    }, index=df.index).assign(position_size=size(df))


def build_signal(df, *, timeframes=None, regime=None, health=None, frequency=None,
                 round_trip_cost=.003, variant=None, overrides=None,
                 ablation=None, regime_only=None):
    """Stable RSI launcher API; session-sweep research requires an explicit variant."""
    if variant is not None:
        return build_signal_variant(
            df, timeframes=timeframes, regime=regime, health=health,
            frequency=frequency, round_trip_cost=round_trip_cost, variant=variant,
            overrides=overrides, ablation=ablation, regime_only=regime_only)
    if overrides is not None or ablation is not None or regime_only is not None:
        raise ValueError("Session-sweep diagnostics require an explicit variant")
    strength, z, mean = rsi(df.Close, 14), zscore(df.Close, 20), sma(df.Close, 20)
    labels = shared_regime(df, 15, timeframes, regime)
    out = result(df, pd.Series(0, index=df.index), 1.5, 2)
    ready = strength.notna() & z.notna() & out.atr.notna()
    eligible = (evidence_mask(df, health, frequency) & ready & labels.eq("chop_lowvol")).fillna(False)
    room = ((df.Close - mean).abs() / df.Close > 2 * round_trip_cost) & (out.target_distance / df.Close > 2 * round_trip_cost)
    out.loc[eligible & room & (strength < 30) & (z < -2), "signal"] = 1
    out.loc[eligible & room & (strength > 70) & (z > 2), "signal"] = -1
    return out.assign(position_size=size(df), regime=labels,
                      eligible_long=eligible, eligible_short=eligible,
                      close_long=(z >= 0) | (strength >= 50),
                      close_short=(z <= 0) | (strength <= 50), max_hold_minutes=8 * 15)


def research_module(variant, *, overrides=None, ablation=None, regime_only=None):
    """Distinct frozen identity for the unchanged evaluate_fold API."""
    return SimpleNamespace(
        __name__=f"strategies.07_{variant}", DATA_ASSET=DATA_ASSET,
        REQUIRED_TIMEFRAMES=REQUIRED_TIMEFRAMES, DECISION_TIMEFRAME=DECISION_TIMEFRAME,
        PARAMETERS={**VARIANTS[variant], **(overrides or {}), "atr_period": 14,
                    "min_trades_90d": 24, "trailing": False},
        build_signal=partial(build_signal_variant, variant=variant, overrides=overrides,
                             ablation=ablation, regime_only=regime_only),
    )


def _clean(value):
    """Portable JSON: unknown is null; a known infinite PF is explicit."""
    if isinstance(value, dict):
        return {str(k): _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    if isinstance(value, (np.integer, np.bool_)):
        return value.item()
    if isinstance(value, (float, np.floating)):
        return None if math.isnan(value) else ("inf" if value == math.inf else
               "-inf" if value == -math.inf else float(value))
    return value


def _write_json(path, payload):
    Path(path).write_text(json.dumps(_clean(payload), indent=2, sort_keys=True,
                                    allow_nan=False) + "\n")


def _progress(message):
    from datetime import datetime, timezone
    stamp = datetime.now(timezone.utc).isoformat()
    with Path("/tmp/codex_progress_class07.md").open("a") as handle:
        handle.write(f"[{stamp}] {message}\n")
    print(f"[{stamp}] {message}", flush=True)


def _sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _freeze_sources(root, run):
    paths = [Path(__file__).resolve().relative_to(root),
             Path("research/rolling_folds.py"), Path("backtest/runner.py"),
             Path("backtest/health.py"), Path("data/fetch_data.py"),
             Path("data/assets.py"), Path("indicators/causal.py"),
             Path("indicators/regime.py"), Path("strategies/common.py"),
             Path("strategies/multitimeframe.py")]
    sources = {str(p): {"sha256": _sha(root / p), "source": (root / p).read_text()}
               for p in paths}
    _write_json(run / "frozen_sources.json", sources)
    return {name: item["sha256"] for name, item in sources.items()}


def _data_audit(root, frames, history, folds):
    """Audit genuine manifest-linked history, including all 24 archive hashes."""
    from research.rolling_folds import MINUTES
    if (history["start"] != "2024-11-01T00:00:00+00:00"
            or history["end"] != "2026-11-01T00:00:00+00:00"
            or history["rows_1m"] != 1051200
            or "Binance spot BTC-USDT" not in history["source"]):
        raise ValueError("Required genuine full two-year Binance BTC-USDT history unavailable")
    expected = [("2025-11-01", "2026-02-01"), ("2026-02-01", "2026-05-01"),
                ("2026-05-01", "2026-08-01")]
    if [(f.oos_start.strftime("%Y-%m-%d"), f.oos_end.strftime("%Y-%m-%d"))
            for f in folds] != expected:
        raise ValueError("History does not generate exactly the three registered folds")
    paths = {}
    for interval, record in history["timeframes"].items():
        path = root / record["path"]
        if not path.resolve().is_relative_to((root / "data/history").resolve()):
            raise ValueError("History must come from data/history")
        paths[record["path"]] = _sha(path)
        if (frames[interval].index + pd.Timedelta(minutes=MINUTES[interval])
                > pd.Timestamp("2026-08-01T00:00Z")).any():
            raise AssertionError("Reserved final quarter leaked into plugin inputs")
    sources = history.get("sources", [])
    if len(sources) != 24:
        raise ValueError("Require provenance for all 24 real monthly archives")
    for source in sources:
        path = root / "data/archive" / source["archive"]
        actual = _sha(path)
        if actual != source["sha256"]:
            raise ValueError(f"Real archive fingerprint mismatch: {path.name}")
        paths[str(path.relative_to(root))] = actual
    return {"history": history, "file_sha256": paths,
            "plugin_rows": {key: len(value) for key, value in frames.items()},
            "folds": [fold.record() for fold in folds], "real_months_verified": 24,
            "final_quarter_withheld": True}


def _causal_checks(frames, folds):
    """Real-input prefix/future and execution-availability checks, no scoring."""
    from backtest.runner import execution_signals
    from research.rolling_folds import MINUTES, fold_frames
    context = fold_frames(frames, folds[0])
    checks = []
    for variant in VARIANTS:
        full = build_signal_variant(context["15m"], timeframes=context, health=True,
                            frequency=True, variant=variant)
        for boundary in (pd.Timestamp("2025-11-01T00:00Z"),
                         pd.Timestamp("2025-11-03T07:15Z")):
            prefix = {interval: frame.loc[frame.index + pd.Timedelta(minutes=MINUTES[interval])
                                          <= boundary] for interval, frame in context.items()}
            past = build_signal_variant(prefix["15m"], timeframes=prefix, health=True,
                                frequency=True, variant=variant)
            pd.testing.assert_frame_equal(full.loc[past.index], past)
            changed = {interval: frame.copy() for interval, frame in context.items()}
            for frame in changed.values():
                frame.loc[frame.index >= boundary, ["Open", "High", "Low", "Close"]] *= 1.25
                frame.loc[frame.index >= boundary, "Volume"] *= 3
            perturbed = build_signal_variant(changed["15m"], timeframes=changed, health=True,
                                     frequency=True, variant=variant)
            pd.testing.assert_frame_equal(full.loc[past.index], perturbed.loc[past.index])
            checks.append(f"{variant}: prefix and future invariance at {boundary}")
        denied = build_signal_variant(context["15m"], timeframes=context, variant=variant)
        assert not denied.signal.any() and not denied.eligible_long.any()
        checks.append(f"{variant}: missing health/frequency fail closed")
        expanded = execution_signals(context["1m"], full, 15)
        events = expanded.index[expanded.signal.ne(0)] + pd.Timedelta(minutes=1)
        assert events.isin(full.index + pd.Timedelta(minutes=15)).all()
        for t in events[:50]:
            decision = t - pd.Timedelta(minutes=15)
            assert expanded.loc[t - pd.Timedelta(minutes=1), "signal"] == full.loc[decision, "signal"]
            assert (expanded.loc[decision:t - pd.Timedelta(minutes=2), "signal"] == 0).all()
        checks.append(f"{variant}: next-open impulse clock ({len(events)} real-context impulses)")
        hours = VARIANTS[variant]["session_hours"]
        last = ((full.index.tz_convert("UTC") + pd.Timedelta(minutes=15)).floor(f"{hours}h")
                != full.index.tz_convert("UTC").floor(f"{hours}h"))
        assert not full.loc[last, "eligible_long"].any()
        checks.append(f"{variant}: no entries/holding across session boundary")
    return {"passed": True, "checks": checks, "performance_scored": False,
            "future_perturbation_is_causality_test_only": True}


_WORK_FRAMES = None
_WORK_FOLDS = None
_WORK_RUN = None


def _evaluate_task(task):
    from research.rolling_folds import evaluate_fold
    module = research_module(task["variant"], overrides=task.get("overrides"),
                             ablation=task.get("ablation"), regime_only=task.get("regime_only"))
    directory = _WORK_RUN / "ledgers" / task["task_id"] / f"F{task['fold']}_{task['scenario']}"
    row = evaluate_fold(module, _WORK_FRAMES, _WORK_FOLDS[task["fold"] - 1],
                        task["scenario"], initial_equity=100000., artifact_dir=directory)
    return {**row, **task, "artifact_dir": str(directory.relative_to(_WORK_RUN)),
            "round_trip_cost_bps": 30 if task["scenario"] == "base" else 60}


def _tasks_for(spec):
    return [{**spec, "fold": fold, "scenario": scenario}
            for fold in (1, 2, 3) for scenario in ("base", "stress")]


def _run_tasks(tasks, workers, run, phase):
    from concurrent.futures import ProcessPoolExecutor, as_completed
    import multiprocessing
    rows, began = [], time.monotonic()
    _progress(f"{phase}: starting {len(tasks)} full-fold evaluate_fold calls; workers={workers}")
    # Fork retains already loaded real inputs with the final quarter removed.
    # Each call still slices its independent 12m-context/3m-OOS fold.
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("fork")) as pool:
        pending = {pool.submit(_evaluate_task, task): task for task in tasks}
        for future in as_completed(pending):
            task = pending[future]
            try:
                row = future.result()
            except Exception as exc:
                row = {**task, "strategy": f"07_{task['variant']}", "trades": 0,
                       "profit_factor": np.nan, "status": f"blocked: {type(exc).__name__}: {exc}"}
            rows.append(row)
            with (run / "evaluation_rows.jsonl").open("a") as handle:
                handle.write(json.dumps(_clean(row), sort_keys=True, allow_nan=False) + "\n")
            if phase == "BASELINE" or len(rows) % 6 == 0 or len(rows) == len(tasks):
                _progress(f"{phase}: {len(rows)}/{len(tasks)}; {task['variant']} F{task['fold']} "
                          f"{task['scenario']}; active N={row['trades']} PF={row['profit_factor']}; "
                          f"elapsed={time.monotonic()-began:.1f}s")
    return pd.DataFrame(rows).sort_values(["variant", "task_id", "fold", "scenario"]).reset_index(drop=True)


def _summary(group):
    base = group.loc[group.scenario.eq("base")]
    stress = group.loc[group.scenario.eq("stress")]
    complete = all(len(x) == 3 and sorted(x.fold.tolist()) == [1, 2, 3] for x in (base, stress))
    known = bool(complete and group.profit_factor.notna().all() and group.trades.gt(0).all())
    median = float(base.profit_factor.median()) if complete and base.profit_factor.notna().all() else np.nan
    stress_wins = int(stress.profit_factor.gt(1.).sum()) if complete else 0
    base_n, stress_n = int(base.trades.sum()), int(stress.trades.sum())
    blocked = bool(group.status.str.startswith("blocked").any())
    passed = bool(complete and known and not blocked and median > 1. and stress_wins >= 2
                  and base_n >= 20 and stress_n >= 20)
    return {"complete_3x2_rows": complete, "all_six_pf_known_and_nonempty": known,
            "median_base_fold_pf": median, "stress_pf_gt_one_folds": stress_wins,
            "base_executable_trades": base_n, "stress_executable_trades": stress_n,
            "graduation_pass": passed, "verdict": "blocked" if blocked else "PASS" if passed else "FAIL"}


def _summaries(frame, columns):
    rows = []
    for keys, group in frame.groupby(columns, dropna=False, sort=True):
        keys = keys if isinstance(keys, tuple) else (keys,)
        rows.append({**dict(zip(columns, keys)), **_summary(group)})
    return pd.DataFrame(rows)


def _exit_regime_breakdown(baseline, run, frames, folds):
    """Exact ledger decomposition by EXIT availability regime, not entry."""
    from research.rolling_folds import fold_frames, trade_metrics
    rows = []
    for row in baseline.to_dict("records"):
        hourly = fold_frames(frames, folds[row["fold"] - 1])["1h"]
        regimes = classify_regime(hourly.High, hourly.Low, hourly.Close).regime
        for lane, filename in (("executable", "active_trades.json"), ("shadow", "shadow_trades.json")):
            records = json.loads((run / row["artifact_dir"] / filename).read_text())
            times = pd.DatetimeIndex(pd.to_datetime([r["available_at"] for r in records], utc=True))
            labels = available(regimes, 60, times).fillna("unknown").tolist()
            for label in (*REGIMES, "unknown"):
                selected = [r for r, lab in zip(records, labels) if lab == label]
                rows.append({"variant": row["variant"], "fold": row["fold"], "scenario": row["scenario"],
                             "lane": lane, "exit_availability_regime": label,
                             **trade_metrics(selected), "net_pnl_usd": sum(r["pnl"] for r in selected)})
    return pd.DataFrame(rows)


def _audit_ledgers(results, run, frames, folds):
    from backtest.health import daily_health
    from research.rolling_folds import trade_metrics
    checks = []
    for row in results.to_dict("records"):
        if str(row["status"]).startswith("blocked"):
            checks.append({"task_id": row["task_id"], "fold": row["fold"], "scenario": row["scenario"],
                           "passed": False, "reason": row["status"]})
            continue
        directory = run / row["artifact_dir"]
        fold = folds[row["fold"] - 1]
        lanes = {}
        for lane, filename, count_key, pf_key in (
                ("executable", "active_trades.json", "trades", "profit_factor"),
                ("shadow", "shadow_trades.json", "shadow_trades", "shadow_profit_factor")):
            records = json.loads((directory / filename).read_text())
            metrics = trade_metrics(records)
            expected, actual = row[pf_key], metrics["profit_factor"]
            assert len(records) == row[count_key]
            assert ((pd.isna(expected) and pd.isna(actual)) or expected == actual
                    or np.isclose(expected, actual, rtol=1e-12, atol=1e-12))
            for record in records:
                exit_time, available_at = pd.Timestamp(record["exit"]), pd.Timestamp(record["available_at"])
                assert fold.oos_start <= exit_time < fold.oos_end
                assert exit_time <= available_at <= fold.oos_end
            lanes[lane] = records
        active_return = sum(r["pnl"] for r in lanes["executable"]) / 100000. * 100
        assert np.isclose(active_return, row["net_return_pct"], rtol=1e-10, atol=1e-10)
        gates = pd.read_csv(directory / "daily_health.csv", index_col=0, parse_dates=True)
        rebuilt = daily_health(lanes["shadow"], fold.oos_start,
                               fold.oos_end - pd.Timedelta(minutes=1) + pd.Timedelta(nanoseconds=1), 24)
        assert not bool(gates.healthy.iloc[0])
        assert gates.healthy.tolist() == rebuilt.healthy.tolist()
        assert int(gates.healthy.sum()) == row["health_eligible_days"]
        assert row["fee_bps"] == (10 if row["scenario"] == "base" else 20)
        assert row["slippage_bps"] == (5 if row["scenario"] == "base" else 10)
        checks.append({"task_id": row["task_id"], "fold": row["fold"], "scenario": row["scenario"],
                       "passed": True, "active_trades": len(lanes["executable"]),
                       "shadow_trades": len(lanes["shadow"])})
    return {"passed": all(x["passed"] for x in checks), "rows_audited": len(checks), "checks": checks}


def _table(frame, columns):
    def fmt(value):
        if isinstance(value, (float, np.floating)):
            return "unknown" if pd.isna(value) else "inf" if value == np.inf else f"{value:.6g}"
        return str(value).replace("|", "/").replace("\n", " ")
    return "\n".join(["| " + " | ".join(columns) + " |",
                       "| " + " | ".join("---" for _ in columns) + " |"] +
                      ["| " + " | ".join(fmt(row.get(col, "")) for col in columns) + " |"
                       for row in frame.to_dict("records")])


def _report(run, registration, baseline, graduation, sensitivity, ablations,
            regime_rows, exit_regimes, audit, integrity):
    from datetime import datetime, timezone
    from research.rolling_folds import append_log
    stamp = datetime.now(timezone.utc).isoformat()
    blocks = [f"## Class07 HEAVYWEIGHT results — {stamp} — `{registration['run_id']}`",
              "All three frozen hypotheses were replayed with the unchanged `research.rolling_folds.evaluate_fold` "
              "on all three full calendar folds and both 30/60bps round-trip scenarios. "
              "The manifest-linked two-year real history and all 24 archive hashes were validated; "
              "the reserved 2026-08-01..2026-11-01 quarter was withheld. "
              "Unknown or no-trade folds fail; no shadow PF or diagnostic point substitutes for executable evidence.",
              _table(graduation, ["variant", "complete_3x2_rows", "all_six_pf_known_and_nonempty",
                                  "median_base_fold_pf", "stress_pf_gt_one_folds",
                                  "base_executable_trades", "stress_executable_trades", "verdict"]),
              "Full preregistered per-variant/per-fold/per-cost results (active = executable shared directional lane):",
              _table(baseline, ["variant", "fold", "scenario", "trades", "profit_factor", "net_return_pct",
                                "max_drawdown_pct", "expectancy_usd", "shadow_trades", "shadow_profit_factor",
                                "health_eligible_days", "status"]),
              "Sensitivity diagnostics: one factor at a time, five frozen values for each numeric alpha/exit parameter "
              "(A: six, B: seven, C: five); all three folds and both costs at every point. Baseline-identical points reuse the "
              "exact baseline row. These are diagnostic gate calculations only and cannot grant graduation.",
              _table(sensitivity, ["variant", "parameter", "value", "median_base_fold_pf", "stress_pf_gt_one_folds",
                                   "base_executable_trades", "stress_executable_trades", "verdict"]),
              "Entry/exit ablations, each with the original risk/time/session/health rules and both costs on all folds:",
              _table(ablations, ["variant", "ablation", "median_base_fold_pf", "stress_pf_gt_one_folds",
                                 "base_executable_trades", "stress_executable_trades", "verdict"]),
              "Shared-regime conditional replays restrict BOTH entry and holding to the named completed-hour regime; "
              "each replay rebuilds its own prospective health ledger. They are separate strategies for diagnostics, "
              "not an additive trade attribution and not eligible for graduation.",
              _table(regime_rows, ["variant", "regime_only", "median_base_fold_pf", "stress_pf_gt_one_folds",
                                   "base_executable_trades", "stress_executable_trades", "verdict"])]
    attribution = exit_regimes.groupby(["variant", "scenario", "lane", "exit_availability_regime"],
                                        as_index=False).agg(trades=("trades", "sum"), net_pnl_usd=("net_pnl_usd", "sum"))
    blocks.extend(["Exact baseline ledger attribution by latest completed hourly regime at EXIT availability "
                   "(entry timestamps are not provided by this shared engine). All five labels, including unknown, "
                   "are retained in exit_regime_breakdown.csv; zero groups are omitted only from this compact display.",
                   _table(attribution.loc[attribution.trades.gt(0)], ["variant", "scenario", "lane",
                          "exit_availability_regime", "trades", "net_pnl_usd"]),
                   f"Artifact audit: {audit['rows_audited']} unique evaluate_fold rows; passed={audit['passed']}. "
                   f"Source/data/registration integrity: passed={integrity['passed']}. "
                   "Ledger counts, PF and P&L reconcile; exit timestamps remain inside each OOS fold; "
                   "each first-day health decision is off and daily gates reproduce from strictly prior OOS shadow exits. "
                   "Causal prefix/future/availability checks passed before scoring. "
                   "Every diagnostic still uses complete folds, never 30-day windows.",
                   "Honest interpretation: valid real history is present. A zero-trade result is a FAIL of executable "
                   "evidence, not 'insufficient real data'. FAIL hypotheses are not promoted. PASS, if any, is a frozen "
                   "research numeric gate only: this default directional engine uses synthetic short accounting on "
                   "real spot prices and omits borrow/funding, exchange quantity rules, liquidity/queue effects and "
                   "live feasibility. Its 30/60bps convention is the unchanged evaluator's per-side fee/slippage model. "
                   "No fitting, threshold changes or best-point selection followed registration.",
                   f"Artifacts: `{run.relative_to(Path(__file__).resolve().parents[1])}`. "
                   "See baseline_results.csv, graduation.csv, sensitivity_results.csv, sensitivity_summary.csv, "
                   "ablation_results.csv, regime_conditional_results.csv, exit_regime_breakdown.csv, frozen_sources.json, "
                   "data_audit.json, causal_checks.json, artifact_audit.json and integrity.json; all active/shadow/daily "
                   "health ledgers are retained. Implementation is only in strategies/07_*.py. No git commit/push."])
    report = "\n\n".join(blocks) + "\n"
    (run / "report.md").write_text(report)
    append_log(Path(__file__).resolve().parents[1] / "research/RESEARCH_LOG.md", report)


def run_research(run, workers=2):
    """Execute the registered baseline first, then frozen diagnostics."""
    global _WORK_FRAMES, _WORK_FOLDS, _WORK_RUN
    from research.rolling_folds import COSTS, append_log, load_history
    root = Path(__file__).resolve().parents[1]
    run = Path(run).resolve()
    if not run.is_relative_to((root / "research/runs").resolve()):
        raise ValueError("Artifacts must use this cycle's own research/runs directory")
    if (run / "evaluation_rows.jsonl").exists():
        raise ValueError("Refuse to overwrite or repeat an already started experiment")
    registration_path = run / "preregistration.json"
    registration_sha = _sha(registration_path)
    registration = json.loads(registration_path.read_text())
    supplement_path = run / "diagnostic_preregistration_supplement.json"
    supplement_sha = _sha(supplement_path)
    supplement = json.loads(supplement_path.read_text())
    if supplement["run_id"] != registration["run_id"] or supplement["baseline_rules_changed"]:
        raise ValueError("Diagnostic supplement must belong to the frozen baseline")
    if registration["variants"] != VARIANTS or registration["min_trades_90d"] != 24:
        raise ValueError("Implementation disagrees with frozen preregistration")
    assert COSTS == {"base": {"fee_bps": 10, "slippage_bps": 5},
                     "stress": {"fee_bps": 20, "slippage_bps": 10}}
    source_hashes = _freeze_sources(root, run)
    _progress(f"Source frozen for {registration['run_id']}; loading and validating full real history")
    try:
        frames, history, folds = load_history(root, asset="BTC")
        data_audit = _data_audit(root, frames, history, folds)
    except (OSError, ValueError, KeyError) as exc:
        verdict = "insufficient real data"
        _write_json(run / "blocked.json", {"verdict": verdict, "reason": str(exc)})
        blocked = pd.DataFrame([{**task, "status": "blocked", "verdict": verdict}
                               for variant in VARIANTS for task in _tasks_for({"variant": variant})])
        blocked.to_csv(run / "baseline_results.csv", index=False)
        append_log(root / "research/RESEARCH_LOG.md",
                   f"## Class07 results — `{registration['run_id']}`\n\nVerdict: {verdict}\n\n"
                   f"Reason: {exc}\n\n" + _table(blocked, ["variant", "fold", "scenario", "status", "verdict"]))
        _progress(f"Verdict: {verdict}; {exc}")
        return
    _write_json(run / "data_audit.json", data_audit)
    _write_json(run / "causal_checks.json", _causal_checks(frames, folds))
    _progress("Real-history and preregistration checks passed; causal checks passed; no performance scoring yet")
    _WORK_FRAMES, _WORK_FOLDS, _WORK_RUN = frames, folds, run
    baseline_tasks = [task for variant in VARIANTS for task in _tasks_for(
        {"variant": variant, "phase": "baseline", "task_id": f"{variant}/baseline"})]
    baseline = _run_tasks(baseline_tasks, workers, run, "BASELINE")
    baseline.to_csv(run / "baseline_results.csv", index=False)
    graduation = _summaries(baseline, ["variant"])
    graduation.to_csv(run / "graduation.csv", index=False)
    append_log(root / "research/RESEARCH_LOG.md",
               f"## Class07 baseline results checkpoint — `{registration['run_id']}`\n\n"
               "Frozen baseline completed before diagnostics; thresholds remain unchanged.\n\n" +
               _table(graduation, ["variant", "median_base_fold_pf", "stress_pf_gt_one_folds",
                                  "base_executable_trades", "stress_executable_trades", "verdict"]) + "\n\n" +
               _table(baseline, ["variant", "fold", "scenario", "trades", "profit_factor", "net_return_pct",
                                 "shadow_trades", "shadow_profit_factor", "health_eligible_days", "status"]))
    if baseline.status.str.startswith("blocked").any():
        raise RuntimeError("Baseline evaluation blocked; checkpoint preserved, no diagnostic substitution")

    sensitivity_tasks, reused = [], []
    for variant, grids in registration["sensitivity_grids"].items():
        all_grids = {**grids, **supplement["additional_sensitivity_grids"][variant]}
        for parameter, values in all_grids.items():
            assert len(set(values)) >= 5
            for value in values:
                spec = {"variant": variant, "phase": "sensitivity", "parameter": parameter, "value": value,
                        "overrides": {parameter: value}, "task_id": f"{variant}/sensitivity/{parameter}_{value:g}"}
                if value == VARIANTS[variant][parameter]:
                    reused.extend({**row, **spec, "reused_baseline": True}
                                  for row in baseline.loc[baseline.variant.eq(variant)].to_dict("records"))
                else:
                    sensitivity_tasks.extend(_tasks_for(spec))
    sensitivity_new = _run_tasks(sensitivity_tasks, workers, run, "SENSITIVITY")
    sensitivity_new["reused_baseline"] = False
    sensitivity = pd.concat([sensitivity_new, pd.DataFrame(reused)], ignore_index=True)
    sensitivity.to_csv(run / "sensitivity_results.csv", index=False)
    sensitivity_summary = _summaries(sensitivity, ["variant", "parameter", "value"])
    sensitivity_summary.to_csv(run / "sensitivity_summary.csv", index=False)

    ablation_tasks = [task for variant in VARIANTS for ablation in registration["ablation_modes"]
                      for task in _tasks_for({"variant": variant, "phase": "ablation", "ablation": ablation,
                                             "task_id": f"{variant}/ablation/{ablation}"})]
    ablations = _run_tasks(ablation_tasks, workers, run, "ABLATION")
    ablations.to_csv(run / "ablation_results.csv", index=False)
    ablation_summary = _summaries(ablations, ["variant", "ablation"])
    ablation_summary.to_csv(run / "ablation_summary.csv", index=False)

    regime_tasks = [task for variant in VARIANTS for label in REGIMES for task in _tasks_for(
        {"variant": variant, "phase": "regime", "regime_only": label,
         "task_id": f"{variant}/regime/{label}"})]
    regime_rows = _run_tasks(regime_tasks, workers, run, "REGIME")
    regime_rows.to_csv(run / "regime_conditional_results.csv", index=False)
    regime_summary = _summaries(regime_rows, ["variant", "regime_only"])
    regime_summary.to_csv(run / "regime_conditional_summary.csv", index=False)
    exit_regimes = _exit_regime_breakdown(baseline, run, frames, folds)
    exit_regimes.to_csv(run / "exit_regime_breakdown.csv", index=False)

    results = pd.concat([baseline, sensitivity_new, ablations, regime_rows], ignore_index=True)
    assert len(results) == 558
    assert not results.duplicated(["task_id", "fold", "scenario"]).any()
    results.to_csv(run / "all_evaluations.csv", index=False)
    _progress("All 558 full-fold evaluations completed; auditing ledgers and frozen source/data fingerprints")
    audit = _audit_ledgers(results, run, frames, folds)
    _write_json(run / "artifact_audit.json", audit)
    source_ok = all(_sha(root / name) == digest for name, digest in source_hashes.items())
    data_ok = all(_sha(root / name) == digest for name, digest in data_audit["file_sha256"].items())
    registration_ok = (_sha(registration_path) == registration_sha
                       and _sha(supplement_path) == supplement_sha)
    integrity = {"passed": source_ok and data_ok and registration_ok,
                 "source_sha256_unchanged": source_ok, "data_sha256_unchanged": data_ok,
                 "registration_sha256_unchanged": registration_ok,
                 "source_sha256": source_hashes, "registration_sha256": registration_sha,
                 "diagnostic_supplement_sha256": supplement_sha,
                 "unique_evaluate_fold_calls": len(results), "sensitivity_rows_including_reuse": len(sensitivity)}
    _write_json(run / "integrity.json", integrity)
    if not audit["passed"] or not integrity["passed"]:
        graduation["verdict"] = "blocked"
        graduation["graduation_pass"] = False
        graduation.to_csv(run / "graduation.csv", index=False)
    _report(run, registration, baseline, graduation, sensitivity_summary, ablation_summary,
            regime_summary, exit_regimes, audit, integrity)
    _progress("COMPLETE: " + "; ".join(f"{row.variant}={row.verdict}" for row in graduation.itertuples()) +
              f"; ledger audit={audit['passed']}; integrity={integrity['passed']}; no tuning or commits")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--research-run", type=Path, required=True,
                        help="Own directory containing the already appended preregistration")
    parser.add_argument("--workers", type=int, default=2, choices=(1, 2, 3))
    args = parser.parse_args()
    run_research(args.research_run, args.workers)


if __name__ == "__main__":
    main()
