"""Frozen rolling-fold evaluation of the spot edge research hypothesis.

Run: .venv/bin/python -m pricing.eval
Uses the SAME 2-year BTC-USDT source, 12m context/3m OOS folds and reserved
final quarter as research.rolling_folds. Training is warmup only. The scored
OOS period is 9 months, NOT all 24 months; no final-quarter results are read
by the model. Three horizons are separate experiments, never a portfolio.

The base backtest engine hardcodes 1% stop-risk/100% notional, so this small
adapter implements its next-open, adverse taker fills, gap rules, stop-first
collisions and time limits with explicit quarter-Kelly/3%-notional sizing.
No health overlay is claimed. Synthetic short results omit borrow/funding.
The protocol is appended BEFORE any signal generation or P&L evaluation.
"""
from __future__ import annotations

from dataclasses import asdict
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from backtest.runner import ROOT, table
from research.rolling_folds import COSTS, append_log, load_history
from .edge import EdgeConfig, build_signal
from .volmodel import HORIZONS, volatility_frame

INITIAL_EQUITY = 100_000.


def replay(candles, signals, *, start=0, fee_bps=10, slippage_bps=5):
    """Single position, no same-bar reentry; entry distances frozen at decision.

    Equity fraction caps gross notional, not loss at stop. A gap can exceed
    intended stop loss. Signal at i-1 can first execute at open i; no future
    prices enter sizing. This adapter deliberately has no funding/health logic.
    """
    if not candles.index.equals(signals.index):
        raise ValueError("Signals and candles must align exactly")
    if not 0 <= start < len(candles):
        raise ValueError("Invalid replay start")
    if not all(np.isfinite(v) and 0 <= v < 10000 for v in (fee_bps, slippage_bps)):
        raise ValueError("Invalid transaction costs")
    prices = candles[["Open", "High", "Low", "Close"]].to_numpy(float)
    if (not np.isfinite(prices).all() or (prices <= 0).any() or
            (prices[:, 1] < prices.max(axis=1)).any() or
            (prices[:, 2] > prices.min(axis=1)).any()):
        raise ValueError("Invalid OHLC execution prices")
    columns = ["signal", "stop_distance", "target_distance", "equity_fraction",
               "max_hold_minutes", "conservative_probability"]
    values = signals[columns].to_numpy(float)
    fee, slip = fee_bps / 10000, slippage_bps / 10000
    cash, quantity = INITIAL_EQUITY, 0.
    entry = entry_fee = stop = target = 0.
    entry_time = expiry = None
    records, curve = [], [cash]
    index = candles.index
    entry_fraction = entry_probability = 0.

    def close(price, i, reason, at_close=False):
        nonlocal cash, quantity
        fill = price * (1 - np.sign(quantity) * slip)
        exit_fee = abs(quantity) * fill * fee
        pnl = quantity * (fill - entry) - entry_fee - exit_fee
        cash += quantity * (fill - entry) - exit_fee
        records.append({"entry": entry_time.isoformat(), "exit": index[i].isoformat(),
            "available_at": (index[i] + (pd.Timedelta(minutes=1) if at_close else
                                         pd.Timedelta(0))).isoformat(),
            "direction": int(np.sign(quantity)), "entry_fill": entry, "exit_fill": fill,
            "quantity": abs(quantity), "equity_fraction": entry_fraction,
            "conservative_probability": entry_probability, "pnl": pnl, "reason": reason})
        quantity = 0.

    for i in range(start, len(candles)):
        op, hi, lo, cl = prices[i]
        prev = values[i - 1] if i else None
        exited = False
        if quantity:
            direction = np.sign(quantity)
            if direction * (op - stop) <= 0:
                close(op, i, "stop-gap"); exited = True
            elif direction * (op - target) >= 0:
                close(target, i, "target-gap"); exited = True
            elif index[i] >= expiry:
                close(op, i, "time-exit"); exited = True
            elif prev is not None and prev[0] == -direction:
                close(op, i, "opposite-signal"); exited = True
        if not quantity and not exited and prev is not None and prev[0] != 0 and cash > 0:
            direction, sd, td, fraction, hold, probability = prev
            valid = (direction in (-1, 1) and np.isfinite(prev).all() and
                     0 < fraction <= .03 and sd > 0 and td > 0 and hold > 0 and
                     0 <= probability <= .95)
            if not valid:
                raise ValueError("Invalid executable candidate or sizing exceeds 3% cap")
            fill = op * (1 + direction * slip)
            # Same strict target/cost room as extended backtest signals.
            if td / fill > 4 * (fee + slip) and max(sd, td) < fill:
                entry = fill
                units = min(cash * fraction / entry, cash / (entry * (1 + fee)))
                quantity = direction * units
                entry_fee = units * entry * fee
                cash -= entry_fee
                stop, target = entry - direction * sd, entry + direction * td
                entry_time = index[i]
                expiry = entry_time + pd.Timedelta(minutes=hold)
                entry_fraction, entry_probability = fraction, probability
        if quantity:
            stop_hit = lo <= stop if quantity > 0 else hi >= stop
            target_hit = hi >= target if quantity > 0 else lo <= target
            if stop_hit:
                close(stop, i, "stop", True)
            elif target_hit:
                close(target, i, "target", True)
        if i == len(candles) - 1 and quantity:
            close(cl, i, "window-end", True)
        curve.append(cash + quantity * (cl - entry))
    pnl = np.array([r["pnl"] for r in records])
    gains, losses = pnl[pnl > 0].sum(), -pnl[pnl < 0].sum()
    equity = np.asarray(curve)
    metrics = {"trades": len(records), "net_pnl_usd": float(pnl.sum()),
        "net_return_pct": (cash / INITIAL_EQUITY - 1) * 100,
        "profit_factor": float(gains / losses) if losses else (np.inf if gains else np.nan),
        "win_rate_pct": float((pnl > 0).mean() * 100) if len(pnl) else 0.,
        "expectancy_usd": float(pnl.mean()) if len(pnl) else 0.,
        "max_drawdown_pct": float((1 - equity / np.maximum.accumulate(equity)).max() * 100)}
    return metrics, records


def graduation(results, expected_folds):
    """Unknown/missing/duplicate folds fail; counts needed in BOTH scenarios."""
    rows = []
    for horizon, group in results.groupby("horizon", sort=False):
        base = group.loc[group.scenario == "base"].set_index("fold")
        stress = group.loc[group.scenario == "stress"].set_index("fold")
        complete = all(not f.index.has_duplicates and sorted(f.index) == sorted(expected_folds)
                       for f in (base, stress))
        median = float(base.profit_factor.median()) if complete and base.profit_factor.notna().all() else np.nan
        fraction = float((stress.profit_factor > 1).sum() / len(expected_folds)) if complete else 0.
        sufficient = bool(complete and base.trades.sum() >= 20 and stress.trades.sum() >= 20)
        rows.append({"horizon": horizon, "median_base_fold_pf": median,
            "stress_pf_gt_one_fraction": fraction,
            "base_trades": int(base.trades.sum()), "stress_trades": int(stress.trades.sum()),
            "numeric_gate_pass": bool(complete and sufficient and median > 1 and fraction >= .6)})
    return pd.DataFrame(rows)


def fingerprints(history):
    sources = sorted((ROOT / "pricing").glob("*.py")) + [ROOT / path for path in
        ("backtest/runner.py", "backtest/health.py", "research/rolling_folds.py", "data/fetch_data.py")]
    rules = hashlib.sha256()
    for source in sources:
        rules.update(str(source.relative_to(ROOT)).encode())
        rules.update(source.read_bytes())
    data = hashlib.sha256(json.dumps(history, sort_keys=True).encode())
    path = ROOT / history["timeframes"]["1m"]["path"]
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            data.update(chunk)
    return rules.hexdigest(), data.hexdigest()


def main():
    frames, history, folds = load_history()
    rules_hash, data_hash = fingerprints(history)
    now = pd.Timestamp.now(tz="UTC").isoformat()
    run_id = "pricing_" + hashlib.sha256((now + rules_hash + data_hash).encode()).hexdigest()[:16]
    log = ROOT / "research/RESEARCH_LOG.md"
    configurations = [asdict(EdgeConfig(horizon=h)) for h in HORIZONS]
    append_log(log, f"## Task 11 pricing preregistration — {now} — `{run_id}`\n\n"
        f"Registered BEFORE generating signals/evaluating P&L. Rules SHA256 `{rules_hash}`; "
        f"1m data+history metadata SHA256 `{data_hash}`. Local conceptual reference: "
        "`~/projects/omnibook-taker-bot/README.md` (vol blend, +/-15% minimum, .95 cap, "
        ".03/5% edge and quarter Kelly/3% cap); no imported trading code.\n\n"
        "**Frozen necessary graduation rule per horizon:** median base executable fold PF >1.0 "
        "AND stress PF >1.0 in >=60% of ALL scheduled folds AND >=20 executable trades "
        "summed across folds in EACH cost scenario. Missing/unknown/no-trade base folds "
        "invalidate the median; missing/unknown stress folds count as failures; incomplete "
        "or duplicate coverage fails. Three folds require two stress passes. No horizon "
        "pooling, parameter search, threshold relaxation or OOS retuning. Passing is only "
        "a research screen, never live graduation on already-inspected evidence.\n\n"
        "**Frozen model:** 30s/300s/3600s-half-life EWMA minute second moments; floor 1e-12; "
        "ready after 60 returns; burst >3 prior-medium sigma after 5 returns, "
        "120s-half-life burst variance floor. Minute-only 1s/30s proxy cannot resolve "
        "intraminute motion. Horizon weights short/medium/long: 15m=.5/.3/.2, "
        "1h=.2/.3/.5, 4h=.05/.15/.8. Prior-only 60m-half-life log-price EWMA anchor, "
        "minimum 60 closes; assume full mean reversion of terminal log median to anchor. "
        "Normal log-terminal distribution; probability of directional terminal move "
        ">0.5 nominal horizon sigma, minimum over continuous +/-15% vol band (monotone "
        "so endpoint minimum exact), capped .95. This is not forecast confidence. "
        "Directional price proxy anchor*exp(-direction*.15*sigma), divide price/value by "
        "anchor, require directional edge >=max(.03,.05*normalized fair value). "
        "Thus .03 is 3% of anchor, never $0.03/BTC or binary event probability.\n\n"
        "**Execution/sizing:** independent flat $100,000 OOS accounts; quarter Kelly "
        "max(0,p-(1-p)/b)/4, b=1, capped 3% gross notional per trade. Stop and target "
        "each 0.5*sigma*decision close, frozen at decision; taker at next open, "
        "adverse entry/exit slippage and fees, stop-first collisions, conservative "
        "gap rules, no same-bar reentry, horizon-minute expiry from actual entry, "
        "window-end liquidation. Strict target/fill >4*(fee+slippage) room. Base costs "
        "per side 10/5bps; stress 20/10bps. One position per horizon experiment, "
        "no leverage/portfolio aggregation, synthetic shorts omit borrow/funding.\n\n"
        "**Interface gaps:** engine-compatible columns supplied, but `backtest.runner.simulate` "
        "ignores custom probability/size and hardcodes 1% stop-risk/100% notional. "
        "`pricing.eval.replay` is an explicit sizing adapter with tested common fill "
        "semantics, not a modification to the engine. Terminal strike probabilities "
        "are NOT stop-before-target probabilities, so quarter Kelly is a sizing "
        "heuristic; terminal calibration and barrier-model validation remain unmet. "
        "No child health/frequency gate or live integration is claimed.\n\n"
        f"**Coverage:** 2-year source [{history['start']}, {history['end']}); "
        "same rolling 12m context / 3m OOS protocol as variants, 9 months scored. "
        f"Reserved final quarter [{folds[-1].oos_end.isoformat()}, {history['end']}) "
        "is excluded from model input and scoring; previous inspection does not "
        "become untouched evidence. Training is warmup only; each fold starts flat.\n\n"
        f"Configurations: `{json.dumps(configurations, sort_keys=True)}`\n\n" +
        table(pd.DataFrame([f.record() for f in folds])))
    print(f"Preregistered {run_id}; evaluating frozen rules", flush=True)
    rows, trades = [], []
    for fold in folds:
        minute = frames["1m"].loc[(frames["1m"].index >= fold.train_start) &
            (frames["1m"].index + pd.Timedelta(minutes=1) <= fold.oos_end)]
        vol = volatility_frame(minute)
        sample = minute.loc[minute.index >= fold.oos_start - pd.Timedelta(minutes=1)]
        start = int(sample.index.searchsorted(fold.oos_start))
        for horizon in HORIZONS:
            signals = build_signal(minute, EdgeConfig(horizon=horizon), vol=vol).loc[sample.index]
            # Signal timestamps +1m are the opportunity clock, matching replay.
            executable_rows = signals.iloc[start - 1:-1]
            ready = int(executable_rows.ready.sum())
            opportunities = int(executable_rows.signal.ne(0).sum())
            for scenario, costs in COSTS.items():
                metrics, records = replay(sample, signals, start=start, **costs)
                identity = {"run_id": run_id, "horizon": horizon, **fold.record(),
                            "scenario": scenario, **costs}
                rows.append({**identity, "rules_sha256": rules_hash, "data_sha256": data_hash,
                    "ready_decisions": ready, "candidate_bars": opportunities,
                    "candidate_fraction": opportunities / ready if ready else 0., **metrics})
                trades.extend({**identity, **record} for record in records)
                print(f"{horizon} fold {fold.fold} {scenario}: {opportunities}/{ready} candidate "
                      f"bars; {metrics['trades']} trades; PF {metrics['profit_factor']:.6g}", flush=True)
    if fingerprints(history) != (rules_hash, data_hash):
        raise RuntimeError("Rules/data changed during replay; discard incomplete run")
    results = pd.DataFrame(rows)
    verdict = graduation(results, [f.fold for f in folds])
    directory = ROOT / "research/runs"
    directory.mkdir(exist_ok=True, parents=True)
    archive = directory / f"{run_id}.csv"
    results.to_csv(archive, index=False, mode="x")
    trade_path = directory / f"{run_id}_trades.csv"
    pd.DataFrame(trades, columns=["run_id", "horizon", "fold", "train_start", "train_end",
        "oos_start", "oos_end", "scenario", "fee_bps", "slippage_bps", "entry", "exit",
        "available_at", "direction", "entry_fill", "exit_fill", "quantity", "equity_fraction",
        "conservative_probability", "pnl", "reason"]).to_csv(trade_path, index=False, mode="x")
    metadata = {"run_id": run_id, "registered_at": now, "rules_sha256": rules_hash,
        "data_sha256": data_hash, "configs": configurations, "costs": COSTS,
        "folds": [f.record() for f in folds], "graduation": verdict.replace({np.nan: None, np.inf: "Infinity", -np.inf: "-Infinity"}).to_dict("records")}
    with (directory / f"{run_id}.json").open("x") as handle:
        json.dump(metadata, handle, indent=2, allow_nan=False)
    display = ["horizon", "fold", "scenario", "ready_decisions", "candidate_bars",
        "candidate_fraction", "trades", "net_pnl_usd", "net_return_pct", "profit_factor",
        "win_rate_pct", "max_drawdown_pct", "expectancy_usd"]
    append_log(log, f"## Task 11 frozen edge results — {now} — `{run_id}`\n\n"
        f"Immutable results `{archive.relative_to(ROOT)}`; fills `{trade_path.relative_to(ROOT)}`; "
        f"configuration/fingerprints `research/runs/{run_id}.json`. "
        "Source/data fingerprints rechecked unchanged after replay. Candidate bars "
        "are threshold-qualified decision rows available at OOS opens, including repeats "
        "while occupied and candidates rejected by cost room; they are NOT independent "
        "trades. Candidate fraction denominator is ready executable-time decisions. "
        "P&L uses the actual sizing adapter after costs, not uncosted event payoffs.\n\n" +
        table(results[display]) + "\n\n" + table(verdict) + "\n\n"
        "All outcomes are reported without tuning; unknown PF is not a pass. "
        "No live promotion: consumed retrospective data, uncalibrated mean-reversion "
        "anchor, terminal/barrier probability mismatch, synthetic-short financing "
        "and absent operational health gates remain limitations even if a numeric "
        "screen passes. Packaging note: editable source imports and module CLI work; "
        "the existing pyproject package allowlist excludes new pricing/, and cannot "
        "be changed within this workstream's authorized paths. Wheel inclusion is "
        "an integration follow-up, not silently modified here.")
    print(table(results[display]), flush=True)
    print(table(verdict), flush=True)


if __name__ == "__main__":
    main()
