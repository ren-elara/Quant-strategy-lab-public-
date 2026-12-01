"""Frozen H12A-C: causal intraday anchored VWAP discount reversion on BTC spot.

Registered before evaluation in research/RESEARCH_LOG.md on 2026-11-27 under
class12_vwap_20261127. Research entry point:
    .venv/bin/python -m strategies.12_vwap_deviation_reversion --research

The research runner freezes its dependencies in a unique /tmp directory and
calls the unmodified research.rolling_folds.evaluate_fold for every experiment.
It never writes shared result CSVs or changes another strategy's files.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd

from .common import size

from indicators.causal import atr
from .multitimeframe import evidence_mask, shared_regime

DATA_ASSET = "BTC"
REQUIRED_TIMEFRAMES = ("15m", "1h", "1m")
DECISION_TIMEFRAME = "15m"
REGIMES = ("chop_lowvol", "chop_highvol", "trend_up", "trend_down")
COMMON = {"atr_period": 14, "min_anchor_bars": 8, "stop_atr": 2.0,
          "exit_z": -.25, "trailing": False, "min_trades_90d": 6,
          "long_only": True}
PARAMETERS_BY_VARIANT = {
    "daily_dislocation": {**COMMON, "hypothesis": "H12A", "anchor_hours": 24,
                           "entry_z": 1.75, "max_hold_minutes": 240,
                           "regimes": ("chop_lowvol", "chop_highvol")},
    "session_rejection": {**COMMON, "hypothesis": "H12B", "anchor_hours": 8,
                          "entry_z": 2.0, "max_hold_minutes": 120,
                          "regimes": ("chop_highvol",)},
    "daily_band_recross": {**COMMON, "hypothesis": "H12C", "anchor_hours": 24,
                           "entry_z": 2.0, "max_hold_minutes": 240,
                           "regimes": ("chop_lowvol",)},
}
PARAMETERS = PARAMETERS_BY_VARIANT["daily_dislocation"]
SENSITIVITY = {
    "anchor_hours": [4, 6, 8, 12, 24],
    "min_anchor_bars": [4, 6, 8, 12, 16],
    "entry_z": [1.25, 1.5, 1.75, 2.0, 2.5],
    "stop_atr": [1.0, 1.5, 2.0, 2.5, 3.0],
    "exit_z": [-.75, -.5, -.25, 0.0, .25],
    "max_hold_minutes": [60, 120, 180, 240, 360],
}
ABLATIONS = ("no_regime_filter", "no_entry_trigger", "no_z_exit",
             "no_time_exit", "no_anchor_flatten")
PROGRESS = Path("/tmp/codex_progress_class12.md")
_FRAMES = _FOLDS = _RUN_DIR = None


def anchored_observations(df, anchor_hours):
    """Cumulative moments within UTC anchors, using a stable first-price origin."""
    if anchor_hours not in SENSITIVITY["anchor_hours"]:
        raise ValueError("Anchor hours must be a preregistered divisor of 24")
    if not isinstance(df.index, pd.DatetimeIndex) or df.index.tz is None:
        raise ValueError("UTC-aware completed candles required")
    if not df.index.is_unique or not df.index.is_monotonic_increasing:
        raise ValueError("Candle opens must be unique and increasing")
    index = df.index.tz_convert("UTC")
    anchor = pd.Series(index.floor(f"{anchor_hours}h"), index=df.index)
    typical = (df.High + df.Low + df.Close) / 3.
    origin = typical.groupby(anchor, sort=False).transform("first")
    offset = typical - origin
    volume = df.Volume.groupby(anchor, sort=False).cumsum().where(lambda x: x > 0)
    mean_offset = (offset * df.Volume).groupby(anchor, sort=False).cumsum() / volume
    second = (offset.pow(2) * df.Volume).groupby(anchor, sort=False).cumsum() / volume
    vwap = origin + mean_offset
    sigma = (second - mean_offset.pow(2)).clip(lower=0).pow(.5)
    count = df.groupby(anchor, sort=False).cumcount() + 1
    end = (pd.Series(index + pd.Timedelta(minutes=15), index=df.index)
           .eq(anchor + pd.Timedelta(hours=anchor_hours)))
    return pd.DataFrame({"vwap": vwap, "sigma": sigma,
                         "z": (df.Close - vwap) / sigma.where(sigma > 0),
                         "anchor_bars": count, "anchor_end": end,
                         "anchor": anchor}, index=df.index)


def build_signal_variant(df, variant, *, overrides=None, ablation=None,
                         regime_override=None, timeframes=None, regime=None,
                         health=None, frequency=None, round_trip_cost=.003):
    """Close-known decisions; the native evaluator owns health and execution."""
    if variant not in PARAMETERS_BY_VARIANT:
        raise ValueError(f"Unknown frozen variant: {variant}")
    if ablation is not None and ablation not in ABLATIONS:
        raise ValueError(f"Unknown registered ablation: {ablation}")
    p = {**PARAMETERS_BY_VARIANT[variant], **(overrides or {})}
    obs = anchored_observations(df, p["anchor_hours"])
    labels = shared_regime(df, 15, timeframes, regime)
    a = atr(df.High, df.Low, df.Close, p["atr_period"])
    known = (obs.z.notna() & np.isfinite(obs.z) & a.gt(0)
             & obs.anchor_bars.ge(p["min_anchor_bars"]))
    permitted = (tuple(regime_override) if regime_override is not None else
                 REGIMES if ablation == "no_regime_filter" else p["regimes"])
    eligible = (known & labels.isin(permitted)
                & evidence_mask(df, health, frequency))
    if ablation != "no_anchor_flatten":
        eligible &= ~obs.anchor_end
    if variant == "daily_dislocation":
        trigger = obs.z.le(-p["entry_z"])
    elif variant == "session_rejection":
        trigger = obs.z.le(-p["entry_z"]) & df.Close.gt(df.Open)
    else:
        trigger = (obs.z.shift(1).lt(-p["entry_z"])
                   & obs.z.ge(-p["entry_z"]) & obs.z.lt(p["exit_z"])
                   & df.Close.gt(df.Close.shift(1))
                   & obs.anchor.eq(obs.anchor.shift(1)))
    if ablation == "no_entry_trigger":
        trigger = obs.z.lt(p["exit_z"])
    # This distance is frozen at entry by the shared engine, relative to its
    # actual next-open fill. Its own cost guard checks that actual fill price.
    target = obs.vwap - df.Close
    close_long = obs.z.ge(p["exit_z"])
    if ablation == "no_z_exit":
        close_long = pd.Series(False, index=df.index)
    # 1,000,000 minutes exceeds every full fold; avoids an infinite Timedelta.
    hold = 1_000_000 if ablation == "no_time_exit" else p["max_hold_minutes"]
    return pd.DataFrame({
        "signal": (eligible & trigger).fillna(False).astype(int),
        "atr": a, "stop_distance": a * p["stop_atr"],
        "target_distance": target, "eligible_long": eligible.fillna(False),
        "eligible_short": False, "close_long": close_long.fillna(False),
        "close_short": False, "max_hold_minutes": hold, "regime": labels,
        "vwap": obs.vwap, "vwap_sigma": obs.sigma, "vwap_z": obs.z,
        "anchor_bars": obs.anchor_bars, "anchor_end": obs.anchor_end,
        "raw_long": trigger.fillna(False),
    }, index=df.index).assign(position_size=size(df))


def build_signal(df, **kwargs):
    return build_signal_variant(df, "daily_dislocation", **kwargs)


def _json_value(value):
    if isinstance(value, dict):
        return {str(k): _json_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(v) for v in value]
    if isinstance(value, (np.integer, np.bool_)):
        return value.item()
    if isinstance(value, (float, np.floating)) and not math.isfinite(value):
        return "Infinity" if value > 0 else "-Infinity" if value < 0 else None
    return value


def _write_json(path, value):
    Path(path).write_text(json.dumps(_json_value(value), indent=2, allow_nan=False) + "\n")


def _progress(message):
    now = pd.Timestamp.now(tz="UTC").isoformat()
    with PROGRESS.open("a", encoding="utf-8") as handle:
        handle.write(f"\n- {now}: {message}\n")
    print(message, flush=True)


def _sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _source_paths(project):
    paths = []
    for directory in ("backtest", "indicators", "portfolio"):
        paths.extend(sorted((project / directory).glob("*.py")))
    paths.extend(project / name for name in (
        "data/__init__.py", "data/assets.py", "data/fetch_data.py",
        "research/__init__.py", "research/rolling_folds.py",
        "strategies/__init__.py", "strategies/common.py", "strategies/multitimeframe.py",
        "strategies/12_vwap_deviation_reversion.py"))
    return paths


def _input_hashes(project):
    manifest = json.loads((project / "data/manifest.json").read_text())
    history = manifest["history"]["BTC"]
    files = {record["path"]: _sha(project / record["path"])
             for record in history["timeframes"].values()}
    files["data/manifest.json"] = _sha(project / "data/manifest.json")
    return {"btc_history": history, "file_sha256": files}


def _adapter(config):
    p = {**PARAMETERS_BY_VARIANT[config["variant"]], **config["overrides"]}
    return SimpleNamespace(
        __name__="strategies.12_" + config["id"], DATA_ASSET=DATA_ASSET,
        REQUIRED_TIMEFRAMES=REQUIRED_TIMEFRAMES, DECISION_TIMEFRAME=DECISION_TIMEFRAME,
        PARAMETERS=p,
        build_signal=lambda df, **kwargs: build_signal_variant(
            df, config["variant"], overrides=config["overrides"],
            ablation=config["ablation"], regime_override=config["regime_override"], **kwargs),
    )


def _experiments():
    """Deduplicate exact registered-center cases without choosing on outcomes."""
    configs, references, lookup = [], [], {}

    def add(variant, category, parameter="", value="", overrides=None,
            ablation=None, regime_override=None):
        effective = {**PARAMETERS_BY_VARIANT[variant], **(overrides or {})}
        effective["regimes"] = tuple(regime_override or
                                    (REGIMES if ablation == "no_regime_filter" else effective["regimes"]))
        # An unrestricted regime ablation and the same regime override have
        # identical rules. Preserve their separate reporting references.
        normalized_ablation = None if ablation == "no_regime_filter" else ablation
        key = json.dumps([variant, effective, normalized_ablation], sort_keys=True)
        if key not in lookup:
            identity = f"c{len(configs):03d}_{variant}"
            lookup[key] = identity
            configs.append({"id": identity, "variant": variant,
                            "overrides": overrides or {}, "ablation": ablation,
                            "regime_override": regime_override,
                            "primary": category == "primary"})
        references.append({"config_id": lookup[key], "variant": variant,
                           "category": category, "parameter": parameter, "value": value})

    for variant in PARAMETERS_BY_VARIANT:
        add(variant, "primary")
    for variant in PARAMETERS_BY_VARIANT:
        for parameter, values in SENSITIVITY.items():
            for value in values:
                add(variant, "sensitivity", parameter, value, overrides={parameter: value})
        for ablation in ABLATIONS:
            add(variant, "ablation", "ablation", ablation, ablation=ablation)
        for regime in REGIMES:
            add(variant, "regime_intervention", "permitted_regime", regime,
                regime_override=(regime,))
    return configs, references


def _checks(frames, folds):
    """Financially meaningful checks on real observations, before replay."""
    from backtest.runner import execution_signals
    sample = frames["15m"].iloc[:400]
    hourly = frames["1h"]
    # At UTC00 each anchor resets; cumulative statistics equal a direct
    # independent weighted calculation on the actual first session's prices.
    obs = anchored_observations(sample, 24)
    for count in (2, 8, 20, 96):
        part = sample.iloc[:count]
        prices = (part.High + part.Low + part.Close) / 3
        mean = np.average(prices, weights=part.Volume)
        sigma = np.sqrt(np.average((prices - mean) ** 2, weights=part.Volume))
        assert np.isclose(obs.vwap.iloc[count - 1], mean, rtol=1e-12)
        assert np.isclose(obs.sigma.iloc[count - 1], sigma, rtol=1e-9, atol=1e-9)
    results = {"direct_weighted_moments": True}
    # Boundaries include the real train/OOS join and anchor endings. Prefix
    # invariance is checked with both natural and permitted diagnostic labels
    # so sparse natural entries cannot hide a signal timing defect.
    last = folds[0].oos_start + pd.Timedelta(days=2)
    actual = frames["15m"].loc[lambda x: x.index < last]
    for variant, p in PARAMETERS_BY_VARIANT.items():
        label = pd.Series(p["regimes"][0], index=hourly.index, dtype="string")
        for regime in (None, label):
            full = build_signal_variant(actual, variant, timeframes=frames,
                                        regime=regime, health=True, frequency=True)
            for boundary in (folds[0].oos_start, folds[0].oos_start + pd.Timedelta(hours=12)):
                prefix_frames = {name: frame.loc[frame.index + pd.Timedelta(minutes={
                    "1m": 1, "15m": 15, "1h": 60, "4h": 240}[name]) <= boundary]
                                 for name, frame in frames.items()}
                prefix = build_signal_variant(prefix_frames["15m"], variant,
                    timeframes=prefix_frames, regime=regime, health=True, frequency=True)
                pd.testing.assert_frame_equal(full.loc[prefix.index], prefix)
            assert set(full.signal.unique()) <= {0, 1}
            assert not full.eligible_short.any()
            assert not full.loc[full.anchor_end, "eligible_long"].any()
            assert not full.loc[full.anchor_bars < p["min_anchor_bars"], "eligible_long"].any()
        unknown = build_signal_variant(sample, variant, health=True, frequency=True)
        no_health = build_signal_variant(sample, variant, timeframes=frames,
                                        regime=label, frequency=True)
        assert not unknown.eligible_long.any() and not no_health.signal.any()
    # Explicit observation availability: the first complete 15m observation
    # maps to the prior execution row at 00:14, consumed at the 00:15 open.
    decision = build_signal_variant(sample.iloc[:1], "daily_dislocation",
                                    timeframes=frames, health=True, frequency=True)
    decision = decision.assign(signal=1, eligible_long=True, eligible_short=False)
    replay = execution_signals(frames["1m"].iloc[:31], decision, 15)
    assert replay.signal[replay.signal != 0].index.tolist() == [frames["1m"].index[14]]
    assert not replay.eligible_long.iloc[13] and replay.eligible_long.iloc[14]
    assert replay.eligible_long.iloc[28] and not replay.eligible_long.iloc[29]
    results.update(prefix_invariance=True, anchor_and_readiness_guards=True,
                   fail_closed_health_and_regime=True, long_only=True,
                   next_open_availability_and_expiry=True,
                   no_final_quarter_in_frames=all(frame.index[-1] < pd.Timestamp("2026-08-01T00:00Z")
                                                 for frame in frames.values()))
    return results


def _attribution(config, fold, scenario, artifact):
    """Use regime at recorded exit time; the shared ledger omits entry time."""
    from indicators.regime import classify_regime
    from research.rolling_folds import fold_frames, trade_metrics
    context = fold_frames(_FRAMES, fold)
    hourly = context["1h"]
    labels = classify_regime(hourly.High, hourly.Low, hourly.Close).regime
    labels.index = labels.index + pd.Timedelta(hours=1)
    rows = []
    for lane, filename in (("executable", "active_trades.json"), ("shadow", "shadow_trades.json")):
        records = json.loads((artifact / filename).read_text())
        stamps = pd.to_datetime([r["exit"] for r in records], utc=True)
        aligned = labels.reindex(stamps, method="ffill", tolerance=pd.Timedelta(hours=1) - pd.Timedelta(nanoseconds=1))
        groups = {regime: [] for regime in (*REGIMES, "unknown")}
        for record, regime in zip(records, aligned):
            groups[regime if pd.notna(regime) else "unknown"].append(record)
        assert sum(map(len, groups.values())) == len(records)
        assert np.isclose(sum(r["pnl"] for group in groups.values() for r in group),
                          sum(r["pnl"] for r in records))
        for regime, group in groups.items():
            rows.append({"variant": config["variant"], "fold": fold.fold,
                         "scenario": scenario, "lane": lane, "exit_regime": regime,
                         **trade_metrics(group), "net_pnl_usd": sum(r["pnl"] for r in group),
                         "gross_profit_usd": sum(max(r["pnl"], 0) for r in group),
                         "gross_loss_usd": -sum(min(r["pnl"], 0) for r in group)})
    return rows


def _evaluate_config(config):
    from research.rolling_folds import evaluate_fold
    rows, attribution = [], []
    module = _adapter(config)
    for fold in _FOLDS:
        for scenario in ("base", "stress"):
            artifact = _RUN_DIR / "ledgers" / config["id"] / f"F{fold.fold}_{scenario}"
            try:
                row = evaluate_fold(module, _FRAMES, fold, scenario,
                                    artifact_dir=artifact if config["primary"] else None)
                row.update(config_id=config["id"], variant=config["variant"], evaluation="complete")
                if config["primary"]:
                    attribution.extend(_attribution(config, fold, scenario, artifact))
            except Exception as exc:
                row = {"config_id": config["id"], "variant": config["variant"],
                       "fold": fold.fold, "scenario": scenario, "evaluation": "blocked",
                       "profit_factor": np.nan, "trades": 0,
                       "shadow_profit_factor": np.nan, "shadow_trades": 0,
                       "status": f"blocked: {type(exc).__name__}: {exc}"}
            rows.append(row)
    return {"config": config, "rows": rows, "attribution": attribution}


def _gate(rows):
    """Frozen rule, with explicit expected folds and no dropping unknowns."""
    frame = pd.DataFrame(rows)
    base = frame.loc[frame.scenario == "base"].sort_values("fold")
    stress = frame.loc[frame.scenario == "stress"].sort_values("fold")
    complete = (len(base) == len(stress) == 3 and base.fold.tolist() == [1, 2, 3]
                and stress.fold.tolist() == [1, 2, 3]
                and frame.evaluation.eq("complete").all())
    known = complete and frame.profit_factor.notna().all() and frame.trades.gt(0).all()
    base_known = complete and base.profit_factor.notna().all() and base.trades.gt(0).all()
    median = float(base.profit_factor.median()) if base_known else np.nan
    stress_pass = int(stress.profit_factor.gt(1).sum()) if complete else 0
    counts = {"base": int(base.trades.sum()), "stress": int(stress.trades.sum())}
    passed = bool(known and median > 1 and stress_pass >= 2 and min(counts.values()) >= 20)
    return {"complete": bool(complete), "all_folds_known_nonempty": bool(known),
            "median_base_pf": median, "stress_pf_gt_one_folds": stress_pass,
            "base_trades": counts["base"], "stress_trades": counts["stress"],
            "min_20_per_scenario": min(counts.values()) >= 20,
            "verdict": "PASS" if passed else "FAIL" if complete else "blocked"}


def _markdown(frame, columns=None):
    if columns is not None:
        frame = frame.reindex(columns=columns)
    def fmt(value):
        if pd.isna(value):
            return "unknown"
        if isinstance(value, (float, np.floating)):
            return f"{value:.6g}"
        return str(value).replace("|", "/").replace("\n", " ")
    return "\n".join(["| " + " | ".join(map(str, frame.columns)) + " |",
                       "| " + " | ".join(["---"] * len(frame.columns)) + " |",
                       *["| " + " | ".join(fmt(v) for v in row) + " |"
                         for row in frame.itertuples(index=False, name=None)]])


def _report(run_dir, configs, references, results, attribution):
    from research.rolling_folds import append_log
    rows = [row for result in results for row in result["rows"]]
    data = pd.DataFrame(rows)
    data.to_csv(run_dir / "all_evaluations.csv", index=False)
    reference_frame = pd.DataFrame(references)
    expanded = reference_frame.merge(data, left_on=["config_id", "variant"],
                                     right_on=["config_id", "variant"], validate="many_to_many")
    expanded.to_csv(run_dir / "all_diagnostic_references.csv", index=False)
    primary = expanded.loc[expanded.category == "primary"].copy()
    primary.to_csv(run_dir / "primary_results.csv", index=False)
    gates = pd.DataFrame([{"variant": variant, **_gate(primary.loc[primary.variant == variant].to_dict("records"))}
                          for variant in PARAMETERS_BY_VARIANT])
    gates.to_csv(run_dir / "graduation.csv", index=False)
    summaries = []
    for (variant, category, parameter, value), group in expanded.groupby(
            ["variant", "category", "parameter", "value"], sort=False, dropna=False):
        summaries.append({"variant": variant, "category": category, "parameter": parameter,
                          "value": value, **_gate(group.to_dict("records")),
                          "base_shadow_trades": int(group.loc[group.scenario == "base", "shadow_trades"].sum()),
                          "stress_shadow_trades": int(group.loc[group.scenario == "stress", "shadow_trades"].sum())})
    diagnostics = pd.DataFrame(summaries)
    diagnostics.to_csv(run_dir / "diagnostic_summary.csv", index=False)
    attribution_frame = pd.DataFrame(attribution, columns=[
        "variant", "fold", "scenario", "lane", "exit_regime", "profit_factor", "trades",
        "expectancy_usd", "net_return_pct", "win_rate_pct", "net_pnl_usd",
        "gross_profit_usd", "gross_loss_usd"])
    attribution_frame.to_csv(run_dir / "regime_exit_attribution.csv", index=False)
    aggregate = attribution_frame.groupby(["variant", "scenario", "lane", "exit_regime"],
                                          sort=False, dropna=False).agg(
        trades=("trades", "sum"), net_pnl_usd=("net_pnl_usd", "sum"),
        gross_profit_usd=("gross_profit_usd", "sum"), gross_loss_usd=("gross_loss_usd", "sum")).reset_index()
    aggregate["profit_factor"] = np.where(aggregate.gross_loss_usd > 0,
        aggregate.gross_profit_usd / aggregate.gross_loss_usd,
        np.where(aggregate.gross_profit_usd > 0, np.inf, np.nan))
    aggregate.to_csv(run_dir / "regime_exit_aggregate.csv", index=False)
    frozen = json.loads((run_dir / "freeze.json").read_text())
    integrity = json.loads((run_dir / "integrity.json").read_text())
    columns = ["variant", "fold", "scenario", "profit_factor", "trades", "net_return_pct",
               "max_drawdown_pct", "expectancy_usd", "shadow_profit_factor", "shadow_trades",
               "health_eligible_days", "evaluation"]
    diag_columns = ["variant", "parameter", "value", "median_base_pf", "stress_pf_gt_one_folds",
                    "base_trades", "stress_trades", "all_folds_known_nonempty",
                    "base_shadow_trades", "stress_shadow_trades"]
    report = (
        f"## Class12 preregistered VWAP results — {pd.Timestamp.now(tz='UTC').isoformat()}\n\n"
        f"Registration `class12_vwap_20261127`; run `{run_dir.name}`. "
        f"Artifacts: `{run_dir}`. Strategy and all evaluator dependencies were frozen before replay; "
        f"source bundle SHA256 `{frozen['source_bundle_sha256']}`. Input and dependency digests, "
        "the exact preregistration, commands, causal checks and ledgers are preserved there. "
        f"Completed {len(data)}/{len(configs)*6} unique full fold/scenario evaluations and "
        f"{len(expanded)} registered experiment references (identical centers reused without selection).\n\n"
        "The manifest's full two-year real Binance BTC-USDT history was validated. Each fold uses "
        "its full 12m context and 3m score. Final 2026-08-01..2026-11-01 was withheld before plugin calls. "
        "All primary and diagnostic costs are 30/60 bps RT; executable columns use native independent "
        "daily OOS health, never shadow PF substituted for executable PF. Long-only spot; no short/funding P&L.\n\n"
        "### Full primary per-fold results (PF unknown is a failure)\n\n" + _markdown(primary, columns) +
        "\n\n### Frozen graduation decisions\n\n" + _markdown(gates) +
        "\n\nRule: median base executable PF >1 across all 3 folds, stress PF >1 on >=2/3 folds, "
        ">=20 executable closed trades summed across folds in each scenario; every scenario/fold must "
        "be nonempty with known PF. Unknown/no-trade folds fail. No rule was fitted or changed after registration.\n\n"
        "### Parameter sensitivity (diagnostics only)\n\n"
        "One parameter changes at a time; all five values of each of six keys are reported for every "
        "variant, each over all three folds and both costs. Unknown medians retain empty/unknown folds. "
        "Full per-fold rows are in all_diagnostic_references.csv.\n\n" +
        _markdown(diagnostics.loc[diagnostics.category == "sensitivity"], diag_columns) +
        "\n\n### Entry/exit ablations (diagnostics only)\n\n" +
        _markdown(diagnostics.loc[diagnostics.category == "ablation"], diag_columns) +
        "\n\nThe no_anchor_flatten ablation removes boundary flattening but next anchor's insufficient "
        "readiness still closes holdings after its first completed 15m candle. The no_time_exit sentinel "
        "exceeds every fold. Native stops, fixed targets, health and target cost guard remain active.\n\n"
        "### Regime eligibility interventions (diagnostics only)\n\n" +
        _markdown(diagnostics.loc[diagnostics.category == "regime_intervention"], diag_columns) +
        "\n\nEach intervention permits just that one shared regime for entry and holding; outcomes are "
        "separate replays and are not additive. No regime result changes graduation.\n\n"
        "### Regime-conditional trade breakdown (all folds, exit attribution)\n\n" +
        _markdown(aggregate, ["variant", "scenario", "lane", "exit_regime", "trades", "profit_factor", "net_pnl_usd"]) +
        "\n\nThe classifier is the unmodified completed-hour ADX14/RV24/prior-720 implementation. "
        "Trade regimes use only hourly labels available at the recorded exit timestamp. The shared "
        "directional ledger does not record entry timestamps, so this table cannot identify entry-regime "
        "edge or within-trade regime exposure. Unknown and zero-count cells are retained. Counts/P&L "
        "reconcile per primary fold/scenario/lane; detailed attribution is archived.\n\n"
        "### Integrity, verification and limits\n\n" +
        f"Input/frozen-source integrity: `{json.dumps(integrity, sort_keys=True)}`. "
        "Independent direct weighted-moment calculations, real-data prefix invariance across train/OOS "
        "and intraday boundaries, fail-closed missing health/regime, long-only decisions, anchor readiness "
        "and flatten guards, next-open availability and state expiry were checked before replay. "
        "The typical-price OHLCV VWAP is an approximation, and fill/liquidity assumptions remain historical "
        "engine assumptions. These are repeated retrospective diagnostics, not new holdout evidence; "
        "no live promotion or statistical significance is claimed.\n"
    )
    (run_dir / "report.md").write_text(report)
    project = Path(frozen["project_root"])
    append_log(project / "research/RESEARCH_LOG.md", report)
    _write_json(run_dir / "completion.json", {"complete": True, "primary_rows": len(primary),
                "unique_evaluations": len(data), "registered_references": len(expanded),
                "verdicts": gates.to_dict("records")})
    _progress(f"Completed run {run_dir.name}: all {len(data)} unique evaluations; "
              f"primary verdicts {dict(zip(gates.variant, gates.verdict))}. Full results/diagnostics appended under flock.")
    print(_markdown(gates), flush=True)


def _frozen_research(run_dir, project, workers):
    global _FRAMES, _FOLDS, _RUN_DIR
    from concurrent.futures import ProcessPoolExecutor, as_completed
    import multiprocessing
    from research.rolling_folds import append_log, load_history
    _RUN_DIR = run_dir
    try:
        _FRAMES, history, _FOLDS = load_history(root=project, asset="BTC")
        assert [(f.oos_start.strftime("%Y-%m-%d"), f.oos_end.strftime("%Y-%m-%d")) for f in _FOLDS] == [
            ("2025-11-01", "2026-02-01"), ("2026-02-01", "2026-05-01"), ("2026-05-01", "2026-08-01")]
        assert history["start"] == "2024-11-01T00:00:00+00:00"
        assert history["end"] == "2026-11-01T00:00:00+00:00"
    except (OSError, ValueError, KeyError, AssertionError) as exc:
        reason = f"{type(exc).__name__}: {exc}"
        blocked = [{"variant": variant, "fold": fold, "scenario": scenario,
                    "PF": "unavailable", "trades": "unavailable", "status": "blocked"}
                   for variant in PARAMETERS_BY_VARIANT for fold in (1, 2, 3) for scenario in ("base", "stress")]
        entry = ("## Class12 VWAP data verdict — " + pd.Timestamp.now(tz="UTC").isoformat() +
                 "\n\ninsufficient real data\n\n" + reason + "\n\n" + _markdown(pd.DataFrame(blocked)))
        append_log(project / "research/RESEARCH_LOG.md", entry)
        _write_json(run_dir / "completion.json", {"verdict": "insufficient real data", "reason": reason})
        _progress("insufficient real data")
        return
    checks = _checks(_FRAMES, _FOLDS)
    _write_json(run_dir / "causal_checks.json", checks)
    configs, references = _experiments()
    _write_json(run_dir / "experiments.json", {"configs": configs, "references": references,
                "folds": [fold.record() for fold in _FOLDS]})
    _progress(f"Validated complete real 2-year history; final quarter withheld. Causal checks passed. "
              f"Starting {len(configs)} unique configurations x 3 folds x 2 costs with {workers} workers.")
    results, attribution = [], []
    # Primary evaluations first. Publish their full frozen verdict before the
    # longer diagnostics, so interruptions cannot hide the main results.
    for config in configs[:3]:
        result = _evaluate_config(config)
        results.append(result)
        attribution.extend(result["attribution"])
        _write_json(run_dir / f"{config['id']}.json", result)
        _progress(f"Primary {config['variant']} completed 6/6 evaluations: "
                  f"{json.dumps(_json_value(_gate(result['rows'])), sort_keys=True)}")
    primary_rows = [row for result in results for row in result["rows"]]
    primary_frame = pd.DataFrame(primary_rows)
    primary_frame.to_csv(run_dir / "primary_results.csv", index=False)
    gate_frame = pd.DataFrame([{"variant": result["config"]["variant"], **_gate(result["rows"])}
                               for result in results])
    append_log(project / "research/RESEARCH_LOG.md",
        "## Class12 primary fold evaluation checkpoint — " + pd.Timestamp.now(tz="UTC").isoformat() +
        f"\n\nRegistration class12_vwap_20261127; run `{run_dir.name}`, before diagnostics.\n\n" +
        _markdown(primary_frame, ["variant", "fold", "scenario", "profit_factor", "trades",
                  "net_return_pct", "max_drawdown_pct", "expectancy_usd", "shadow_profit_factor",
                  "shadow_trades", "health_eligible_days", "evaluation", "status"]) +
        "\n\nFrozen graduation (unknown/empty fold fails):\n\n" + _markdown(gate_frame))
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("fork")) as pool:
        pending = {pool.submit(_evaluate_config, config): config for config in configs[3:]}
        for future in as_completed(pending):
            result = future.result()
            results.append(result)
            attribution.extend(result["attribution"])
            _write_json(run_dir / f"{result['config']['id']}.json", result)
            _progress(f"Diagnostics {len(results)}/{len(configs)} configurations complete; "
                      f"latest {result['config']['id']}.")
    frozen = json.loads((run_dir / "freeze.json").read_text())
    source_ok = all(_sha(run_dir / "frozen_sources" / name) == digest
                    for name, digest in frozen["source_sha256"].items())
    inputs_ok = _input_hashes(project) == frozen["inputs"]
    integrity = {"frozen_sources_unchanged": source_ok, "inputs_unchanged": inputs_ok}
    _write_json(run_dir / "integrity.json", integrity)
    if not all(integrity.values()):
        raise RuntimeError("Frozen source/input integrity changed; do not publish graduation")
    results.sort(key=lambda result: result["config"]["id"])
    _report(run_dir, configs, references, results, attribution)


def _start_research(project, run_dir, workers):
    from research.rolling_folds import append_log
    run_dir.mkdir(parents=True, exist_ok=False)
    source = run_dir / "frozen_sources"
    hashes = {}
    for path in _source_paths(project):
        relative = path.relative_to(project)
        destination = source / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, destination)
        hashes[str(relative)] = _sha(destination)
    protocol = Path("/tmp/class12_preregistration.md")
    if not protocol.exists():
        raise RuntimeError("The dated class12 preregistration artifact is required before replay")
    shutil.copyfile(protocol, run_dir / "preregistration.md")
    try:
        inputs = _input_hashes(project)
    except (OSError, ValueError, KeyError) as exc:
        append_log(project / "research/RESEARCH_LOG.md",
                   "## Class12 VWAP data verdict\n\ninsufficient real data\n\n" + str(exc))
        _progress("insufficient real data")
        return
    digest = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()
    command = [sys.executable, "-m", "strategies.12_vwap_deviation_reversion", "--frozen-run",
               "--run-dir", str(run_dir), "--project-root", str(project), "--workers", str(workers)]
    _write_json(run_dir / "freeze.json", {"project_root": str(project), "source_sha256": hashes,
                "source_bundle_sha256": digest, "inputs": inputs,
                "protocol_sha256": _sha(protocol), "command": command,
                "parameters": PARAMETERS_BY_VARIANT, "sensitivity": SENSITIVITY})
    append_log(project / "research/RESEARCH_LOG.md",
        "## Class12 implementation freeze — " + pd.Timestamp.now(tz="UTC").isoformat() +
        f"\n\nRegistration class12_vwap_20261127. Frozen source bundle `{digest}`; "
        f"protocol SHA256 `{_sha(protocol)}`. Before evaluation, frozen sources/manifest/inputs and "
        f"all diagnostic grids archived at `{run_dir}`. No evaluator changes. "
        "Exact plugin: strategies.12_vwap_deviation_reversion (three named variant adapters); "
        "the pre-existing 12_4h_lowvol_extreme_reversal module is not evaluated or edited by this cycle. "
        "No global strategy-prefix lookup is used.\n")
    _progress(f"Implementation frozen: {run_dir}; source SHA256 {digest}. Launching validated evaluator.")
    environment = dict(os.environ)
    environment["PYTHONPATH"] = str(source)
    environment["OPENBLAS_NUM_THREADS"] = "1"
    environment["OMP_NUM_THREADS"] = "1"
    completed = subprocess.run(command, cwd=source, env=environment, check=False)
    if completed.returncode:
        raise RuntimeError(f"Frozen research runner failed ({completed.returncode}); see archived checkpoint/progress")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--research", action="store_true")
    parser.add_argument("--frozen-run", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    if not args.research and not args.frozen_run:
        parser.error("Pass --research to run the preregistered cycle")
    if not 1 <= args.workers <= 3:
        parser.error("workers must be 1..3")
    run_dir = args.run_dir or Path("/tmp") / ("class12_vwap_" + pd.Timestamp.now(tz="UTC").strftime("%Y%m%dT%H%M%S%fZ"))
    if args.frozen_run:
        _frozen_research(run_dir.resolve(), args.project_root.resolve(), args.workers)
    else:
        _start_research(args.project_root.resolve(), run_dir.resolve(), args.workers)


if __name__ == "__main__":
    main()
