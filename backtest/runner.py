"""Deterministic cash-accounted next-open engine, with conservative intrabar stops."""
from __future__ import annotations
import argparse
import importlib
from pathlib import Path
import json
import numpy as np
import pandas as pd

from backtest.health import daily_health, health_at

ROOT = Path(__file__).resolve().parents[1]


def execution_signals(df, signals, minutes, *, eligibility=None):
    """Replay completed decision bars on 1m opens using availability times.

    simulate reads row i-1 at open i. Map availability to that prior execution
    row, with entry impulses only at the first executable open. State (exit,
    eligibility, trailing levels) persists until the next decision, expiring
    after one decision interval if a required candle is missing. An optional
    execution eligibility overlay uses the same prior-minute row convention:
    row t is known at t+1m and can only restrict, never enable, alpha state.
    """
    available = signals.copy()
    available.index = available.index + pd.Timedelta(minutes=minutes)
    decisions = df.index + pd.Timedelta(minutes=1)
    out = available.reindex(decisions, method="ffill", tolerance=pd.Timedelta(minutes=minutes) - pd.Timedelta(nanoseconds=1))
    out.index = df.index
    out["signal"] = out.signal.where(decisions.isin(available.index), 0).fillna(0)
    for name in ["eligible_long", "eligible_short", "close_long", "close_short"]:
        out[name] = out[name].astype("boolean").fillna(False).astype(bool)
    if eligibility is not None:
        for name in ["eligible_long", "eligible_short"]:
            mask = eligibility[name].reindex(df.index).astype("boolean").fillna(False)
            out[name] = (out[name] & mask).astype(bool)
    return out


def plugins():
    return [importlib.import_module(f"strategies.{p.stem}") for p in sorted((ROOT / "strategies").glob("[0-9][0-9]_*.py"))]


def _simulate_spot_events(df, signal, start, fee_bps, slippage_bps, trailing,
                          health, initial_equity, *, risk_fraction=0.01,
                          conservative_marks=False, record_details=False):
    """Vectorize entry discovery and scan OHLC arrays only while in a trade."""
    fee, slip = fee_bps / 10000, slippage_bps / 10000
    if initial_equity <= 0 or not np.isfinite(initial_equity):
        raise ValueError("Positive initial equity required")
    if not np.isfinite(risk_fraction) or not 0 < risk_fraction <= 1:
        raise ValueError("risk_fraction must be finite and in (0, 1]")

    count = len(df)
    opens = df.Open.to_numpy(dtype=float, copy=False)
    highs = df.High.to_numpy(dtype=float, copy=False)
    lows = df.Low.to_numpy(dtype=float, copy=False)
    closes = df.Close.to_numpy(dtype=float, copy=False)
    index = df.index
    index_ns = index.as_unit("ns").asi8
    directions = signal.signal.to_numpy(dtype=float, na_value=np.nan, copy=False)
    stop_distances = signal.stop_distance.to_numpy(dtype=float, na_value=np.nan, copy=False)
    target_distances = signal.target_distance.to_numpy(dtype=float, na_value=np.nan, copy=False)
    extended = "eligible_long" in signal.columns
    healthy = (np.ones(count, dtype=bool) if health is None else
               health.reindex(index).fillna(False).astype(bool).to_numpy())

    prior_signal = np.zeros(count, dtype=float)
    prior_stop = np.full(count, np.nan)
    prior_target = np.full(count, np.nan)
    if count > 1:
        prior_signal[1:] = directions[:-1]
        prior_stop[1:] = stop_distances[:-1]
        prior_target[1:] = target_distances[:-1]
    entries_mask = (healthy & (prior_signal != 0) & np.isfinite(prior_stop) &
                    (prior_stop > 0))
    if extended:
        eligible_long = signal.eligible_long.fillna(False).to_numpy(dtype=bool)
        eligible_short = signal.eligible_short.fillna(False).to_numpy(dtype=bool)
        prior_long = np.zeros(count, dtype=bool)
        prior_short = np.zeros(count, dtype=bool)
        if count > 1:
            prior_long[1:] = eligible_long[:-1]
            prior_short[1:] = eligible_short[:-1]
        entries_mask &= np.where(prior_signal > 0, prior_long, prior_short)
        entry_prices = opens * (1 + prior_signal * slip)
        with np.errstate(divide="ignore", invalid="ignore"):
            target_room = prior_target / entry_prices > 4 * (fee + slip)
        entries_mask &= np.isfinite(prior_target) & target_room
        close_long = signal.close_long.fillna(False).to_numpy(dtype=bool)
        close_short = signal.close_short.fillna(False).to_numpy(dtype=bool)
        max_holds = signal.max_hold_minutes.to_numpy(dtype=float, na_value=np.nan, copy=False)
        trail_long = (signal.trail_stop_long.to_numpy(dtype=float, na_value=np.nan, copy=False)
                      if trailing else None)
        trail_short = (signal.trail_stop_short.to_numpy(dtype=float, na_value=np.nan, copy=False)
                       if trailing else None)
    else:
        eligible_long = eligible_short = close_long = close_short = None
        max_holds = trail_long = trail_short = None
    entries = np.flatnonzero(entries_mask)
    bar_duration = index.to_series().diff().dropna().min() if count > 1 else pd.Timedelta(minutes=1)

    cash = float(initial_equity)
    trades, records = [], []
    equity_values = np.empty(count - start + 1, dtype=float)
    equity_values[0] = cash

    def close_position(quantity, entry, entry_fee, entry_bar, price, bar, reason, *, at_close):
        nonlocal cash
        fill = price * (1 - np.sign(quantity) * slip)
        exit_fee = abs(quantity) * fill * fee
        pnl = quantity * (fill - entry) - entry_fee - exit_fee
        cash += quantity * (fill - entry) - exit_fee
        trades.append(pnl)
        timestamp = index[bar]
        records.append({"exit": str(timestamp),
                        "available_at": str(timestamp + bar_duration if at_close else timestamp),
                        "pnl": pnl, "reason": reason})
        if record_details:
            raw_entry = opens[entry_bar]
            records[-1].update(entry=str(index[entry_bar]),
                side="long" if quantity > 0 else "short", quantity=float(quantity),
                raw_entry_price=float(raw_entry), entry_price=float(entry),
                raw_exit_price=float(price), exit_price=float(fill),
                gross_pnl=float(quantity * (price - raw_entry)),
                entry_slippage_usd=float(abs(quantity) * abs(entry - raw_entry)),
                exit_slippage_usd=float(abs(quantity) * abs(fill - price)),
                entry_fee_usd=float(entry_fee), exit_fee_usd=float(exit_fee),
                entry_notional=float(abs(quantity) * raw_entry),
                duration_minutes=int((index[bar] - index[entry_bar]) / pd.Timedelta(minutes=1)))

    cursor = start
    entry_cursor = int(np.searchsorted(entries, cursor))
    while entry_cursor < len(entries):
        entry_bar = int(entries[entry_cursor])
        if entry_bar > cursor:
            equity_values[cursor - start + 1:entry_bar - start + 1] = cash

        direction = prior_signal[entry_bar]
        entry = opens[entry_bar] * (1 + direction * slip)
        stop_distance = prior_stop[entry_bar]
        target_distance = prior_target[entry_bar]
        units = min(cash * risk_fraction / stop_distance, cash / (entry * (1 + fee)))
        quantity = direction * max(0, units)
        entry_fee = abs(quantity) * entry * fee
        cash -= entry_fee
        position_cash = cash
        stop = entry - direction * stop_distance
        target = entry + direction * target_distance

        exit_bar = None
        exit_price = None
        exit_reason = None
        if (lows[entry_bar] <= stop if quantity > 0 else highs[entry_bar] >= stop):
            exit_bar, exit_price, exit_reason = entry_bar, stop, "stop"
        elif (highs[entry_bar] >= target if quantity > 0 else lows[entry_bar] <= target):
            exit_bar, exit_price, exit_reason = entry_bar, target, "target"

        future_count = count - entry_bar - 1
        if exit_bar is None and future_count:
            source = np.arange(entry_bar, count - 1)
            if trailing:
                if extended:
                    candidates = trail_long[source] if quantity > 0 else trail_short[source]
                else:
                    candidates = closes[source] - np.sign(quantity) * stop_distances[source]
                candidates = candidates.copy()
                candidates[~np.isfinite(stop_distances[source])] = np.nan
                if quantity > 0:
                    updates = np.where(np.isnan(candidates), -np.inf, candidates)
                    stop_levels = np.maximum.accumulate(np.r_[stop, updates])[1:]
                else:
                    updates = np.where(np.isnan(candidates), np.inf, candidates)
                    stop_levels = np.minimum.accumulate(np.r_[stop, updates])[1:]
            else:
                stop_levels = np.full(future_count, stop)

            future_opens = opens[entry_bar + 1:]
            stop_gap = direction * (future_opens - stop_levels) <= 0
            target_gap = direction * (future_opens - target) >= 0
            health_off = ~healthy[entry_bar + 1:]
            source_signal = directions[source]
            if extended:
                ineligible = ~(eligible_long[source] if quantity > 0 else eligible_short[source])
                rule_exit = close_long[source] if quantity > 0 else close_short[source]
                max_hold_ns = pd.Timedelta(minutes=float(max_holds[entry_bar - 1])).value
                time_exit = index_ns[entry_bar + 1:] >= index_ns[entry_bar] + max_hold_ns
            else:
                ineligible = rule_exit = time_exit = np.zeros(future_count, dtype=bool)
            opposite = source_signal == -direction
            future_lows = lows[entry_bar + 1:]
            future_highs = highs[entry_bar + 1:]
            stop_hit = future_lows <= stop_levels if quantity > 0 else future_highs >= stop_levels
            target_hit = future_highs >= target if quantity > 0 else future_lows <= target
            any_event = (stop_gap | target_gap | health_off | ineligible | rule_exit |
                         time_exit | opposite | stop_hit | target_hit)
            found = np.flatnonzero(any_event)
            if len(found):
                offset = int(found[0])
                exit_bar = entry_bar + 1 + offset
                if stop_gap[offset]:
                    exit_price, exit_reason = opens[exit_bar], "stop-gap"
                elif target_gap[offset]:
                    exit_price, exit_reason = target, "target-gap"
                elif health_off[offset]:
                    exit_price, exit_reason = opens[exit_bar], "health-off"
                elif ineligible[offset]:
                    exit_price, exit_reason = opens[exit_bar], "ineligible"
                elif rule_exit[offset]:
                    exit_price, exit_reason = opens[exit_bar], "rule-exit"
                elif time_exit[offset]:
                    exit_price, exit_reason = opens[exit_bar], "time-exit"
                elif opposite[offset]:
                    exit_price, exit_reason = opens[exit_bar], "opposite-signal"
                elif stop_hit[offset]:
                    exit_price, exit_reason = stop_levels[offset], "stop"
                else:
                    exit_price, exit_reason = target, "target"

        if exit_bar is None:
            exit_bar, exit_price, exit_reason = count - 1, closes[-1], "window-end"
        if exit_bar > entry_bar:
            marks = position_cash + quantity * (closes[entry_bar:exit_bar] - entry)
            if conservative_marks:
                marks -= abs(quantity) * closes[entry_bar:exit_bar] * (fee + slip)
            equity_values[entry_bar - start + 1:exit_bar - start + 1] = marks
        close_position(quantity, entry, entry_fee, entry_bar, exit_price, exit_bar, exit_reason,
                       at_close=exit_reason in ("stop", "target", "window-end"))
        equity_values[exit_bar - start + 1] = cash
        cursor = exit_bar + 1
        entry_cursor = int(np.searchsorted(entries, cursor, side="left"))

    if cursor < count:
        equity_values[cursor - start + 1:] = cash
    equity_index = pd.to_datetime(np.r_[index_ns[start] - 1, index_ns[start:]],
                                  unit="ns", utc=index.tz is not None)
    if index.tz is not None:
        equity_index = equity_index.tz_convert(index.tz)
    equity_index = pd.DatetimeIndex(equity_index, name=index.name)
    equity = pd.Series(equity_values, index=equity_index)
    pnl = np.asarray(trades, dtype=float)
    gains, losses = pnl[pnl > 0].sum(), -pnl[pnl < 0].sum()
    daily = equity.resample("1D").last().pct_change().dropna()
    std = daily.std(ddof=1)
    metrics = {"Win Rate %": float((pnl > 0).mean() * 100) if len(pnl) else 0.,
               "Net Return %": (cash / initial_equity - 1) * 100,
               "Profit Factor": float(gains / losses) if losses else (float("inf") if gains else float("nan")),
               "Sharpe Ratio": float(np.sqrt(365) * daily.mean() / std) if std > 0 else float("nan"),
               "Max Drawdown %": float((1 - equity / equity.cummax()).max() * 100),
               "Expectancy per Trade": float(pnl.mean()) if len(pnl) else 0.,
               "Trade Count": len(pnl), "Gross Profit": gains, "Gross Loss": losses, "Net PnL": pnl.sum()}
    return metrics, records, equity


def simulate(df, signal, start=0, fee_bps=10, slippage_bps=5, trailing=False, health=None,
             initial_equity=100000., account_model=None, perpetual_data=None,
             risk_fraction=0.01, conservative_marks=False, record_details=False):
    """Default: no leverage, 1% equity risk cap and 100% notional cap. Shorts modeled
    synthetically: funding/borrow costs are not included. Stops win ambiguous
    same-bar stop/target collisions. All exits incur fees and adverse slippage.
    An explicit isolated model dispatches to the genuine-perpetual replay.
    """
    if getattr(account_model, "isolated_margin", False):
        from portfolio.leverage_bridge import simulate_isolated
        return simulate_isolated(df, signal, start=start, trailing=trailing, health=health,
            initial_equity=initial_equity, account_model=account_model, perpetual_data=perpetual_data)
    if account_model is None:
        return _simulate_spot_events(df, signal, start, fee_bps, slippage_bps,
                                     trailing, health, initial_equity,
                                     risk_fraction=risk_fraction,
                                     conservative_marks=conservative_marks,
                                     record_details=record_details)
    fee, slip = fee_bps / 10000, slippage_bps / 10000
    cash, quantity, entry, entry_fee, stop, target = initial_equity, 0., 0., 0., 0., 0.
    if initial_equity <= 0 or not np.isfinite(initial_equity):
        raise ValueError("Positive initial equity required")
    if account_model is not None:
        fee = account_model.maker_fee_bps / 10000
        slip = 0.  # Post-only entry at its limit, exits retain adverse costs.
    diagnostics = {}
    entry_notional = entry_stop_risk = entry_timestamp = None
    rows = list(df.itertuples(index=False, name="Bar"))
    signal_rows = list(signal.itertuples(index=False, name="Signal"))
    stamps = df.index.tolist()
    closes = df.Close.to_numpy()
    trades, curve, times = [], [cash], [df.index[start] - pd.Timedelta(nanoseconds=1)]
    records = []
    extended = "eligible_long" in signal.columns
    entry_time, max_hold_minutes = None, None
    # Daily health is known at the execution open, independently of the slower
    # strategy clock. A midnight bench must not wait another decision interval.
    healthy = (pd.Series(True, index=df.index) if health is None else
               health.reindex(df.index).fillna(False).astype(bool)).to_numpy()
    bar_duration = df.index.to_series().diff().dropna().min() if len(df) > 1 else pd.Timedelta(minutes=1)

    def close(price, timestamp, reason, *, at_close=False):
        nonlocal cash, quantity
        exit_slip = account_model.exit_slippage_bps / 10000 if account_model is not None else slip
        exit_rate = account_model.exit_fee_bps / 10000 if account_model is not None else fee
        fill = price * (1 - np.sign(quantity) * exit_slip)
        if account_model is not None and not account_model.exit_valid(quantity, fill):
            diagnostics["exit-minimum-dust"] = diagnostics.get("exit-minimum-dust", 0)+1
            return False
        exit_fee = abs(quantity) * fill * exit_rate
        pnl = quantity * (fill - entry) - entry_fee - exit_fee
        cash += quantity * (fill - entry) - exit_fee
        trades.append(pnl)
        records.append({"exit": str(timestamp),
                        "available_at": str(timestamp + bar_duration if at_close else timestamp),
                        "pnl": pnl, "reason": reason})
        if account_model is not None:
            friction = entry_fee + exit_fee + abs(quantity) * abs(fill-price)
            records[-1].update(entry=str(entry_timestamp), entry_notional=entry_notional,
                entry_stop_risk=entry_stop_risk, friction_usd=friction,
                cost_position_pct=100*friction/entry_notional,
                cost_stop_risk_pct=100*friction/entry_stop_risk)
        quantity = 0.
        return True

    for i in range(start, len(df)):
        row = rows[i]
        prev = signal_rows[i - 1] if i else None
        # Prior close can tighten the stop only for this new candle onward.
        if quantity and trailing and prev is not None and np.isfinite(prev.stop_distance):
            candidate = (prev.trail_stop_long if quantity > 0 else prev.trail_stop_short) if extended else closes[i - 1] - np.sign(quantity) * prev.stop_distance
            stop = max(stop, candidate) if quantity > 0 else min(stop, candidate)
        exited = False
        if quantity:
            direction = np.sign(quantity)
            if direction * (row.Open - stop) <= 0:
                close(row.Open, df.index[i], "stop-gap"); exited = True
            elif direction * (row.Open - target) >= 0:
                close(target, df.index[i], "target-gap"); exited = True
            elif not healthy[i]:
                close(row.Open, df.index[i], "health-off"); exited = True
            elif extended and prev is not None and not (prev.eligible_long if direction > 0 else prev.eligible_short):
                close(row.Open, df.index[i], "ineligible"); exited = True
            elif extended and prev is not None and (prev.close_long if direction > 0 else prev.close_short):
                close(row.Open, df.index[i], "rule-exit"); exited = True
            elif extended and max_hold_minutes is not None and df.index[i] >= entry_time + pd.Timedelta(minutes=max_hold_minutes):
                close(row.Open, df.index[i], "time-exit"); exited = True
            elif prev is not None and prev.signal == -direction:
                close(row.Open, df.index[i], "opposite-signal"); exited = True
        can_enter = healthy[i] and prev is not None and bool(prev.signal)
        if extended and can_enter:
            can_enter = bool(prev.eligible_long if prev.signal > 0 else prev.eligible_short)
            price = ((account_model.quote(closes[i-1], prev.signal) or row.Open)
                     if account_model is not None else row.Open * (1 + prev.signal * slip))
            can_enter = can_enter and np.isfinite(prev.target_distance) and prev.target_distance / price > (2 * account_model.round_trip_fraction if account_model is not None else 4 * (fee + slip))
        if not quantity and not exited and can_enter and np.isfinite(prev.stop_distance) and prev.stop_distance > 0:
            direction = prev.signal
            entry = row.Open * (1 + direction * slip)
            # Entry-known gap price determines the notional cap, prior ATR the risk cap.
            units = min(cash * .01 / prev.stop_distance, cash / (entry * (1 + fee)))
            if account_model is not None:
                if direction < 0:
                    diagnostics["spot-short-no-borrow"] = diagnostics.get("spot-short-no-borrow", 0) + 1
                    continue_entry = False
                else:
                    continue_entry = True
                quote = account_model.quote(closes[i-1], direction)
                if continue_entry and not account_model.maker_fill(quote, direction, row.Open, row.Low, row.High):
                    diagnostics["post-only-unfilled"] = diagnostics.get("post-only-unfilled", 0) + 1
                    continue_entry = False
                if continue_entry:
                    sized = account_model.size(cash, quote, prev.stop_distance,
                                               direction=direction, at=stamps[i], research=True)
                    if not sized.feasible:
                        diagnostics[sized.reason] = diagnostics.get(sized.reason, 0) + 1
                    units = sized.quantity
                    entry = quote
                else:
                    units = 0.
            quantity = direction * max(0, units)
            if account_model is not None:
                entry_notional = abs(quantity)*entry
                entry_stop_risk = abs(quantity)*prev.stop_distance
                entry_timestamp = stamps[i]
            entry_fee = abs(quantity) * entry * fee
            cash -= entry_fee
            stop = entry - direction * prev.stop_distance
            target = entry + direction * prev.target_distance
            if extended:
                entry_time, max_hold_minutes = df.index[i], float(prev.max_hold_minutes)
        if quantity and not exited:
            stop_hit = row.Low <= stop if quantity > 0 else row.High >= stop
            target_hit = row.High >= target if quantity > 0 else row.Low <= target
            if stop_hit:
                close(stop, df.index[i], "stop", at_close=True)
            elif target_hit and (account_model is None or entry_timestamp != stamps[i]):
                close(target, df.index[i], "target", at_close=True)
        if i == len(df) - 1 and quantity:
            close(row.Close, df.index[i], "window-end", at_close=True)
        curve.append(cash + quantity * (row.Close - entry))
        times.append(df.index[i])
    equity = pd.Series(curve, index=times)
    pnl = np.array(trades)
    gains, losses = pnl[pnl > 0].sum(), -pnl[pnl < 0].sum()
    daily = equity.resample("1D").last().pct_change().dropna()
    std = daily.std(ddof=1)
    metrics = {"Win Rate %": float((pnl > 0).mean() * 100) if len(pnl) else 0.,
               "Net Return %": (cash / initial_equity - 1) * 100,
               "Profit Factor": float(gains / losses) if losses else (float("inf") if gains else float("nan")),
               "Sharpe Ratio": float(np.sqrt(365) * daily.mean() / std) if std > 0 else float("nan"),
               "Max Drawdown %": float((1 - equity / equity.cummax()).max() * 100),
               "Expectancy per Trade": float(pnl.mean()) if len(pnl) else 0.,
               "Trade Count": len(pnl), "Gross Profit": gains, "Gross Loss": losses, "Net PnL": pnl.sum()}
    if account_model is not None:
        if quantity:
            for key in ("Net Return %", "Profit Factor", "Max Drawdown %", "Expectancy per Trade"):
                metrics[key] = np.nan
        metrics["Unliquidated Notional"] = abs(quantity)*closes[-1]
        metrics["Entry Rejections"] = diagnostics
        metrics["Friction USD"] = sum(r["friction_usd"] for r in records)
        metrics["Max Cost Position %"] = max((r["cost_position_pct"] for r in records), default=np.nan)
        metrics["Max Cost Stop Risk %"] = max((r["cost_stop_risk_pct"] for r in records), default=np.nan)
    return metrics, records, equity


def simulate_with_health(df, signals, start, minimum_trades, **costs):
    """Replay a frozen OOS shadow lane and gate a separate execution lane.

    Signals bypass only health/frequency when built by the caller; regime,
    operational eligibility and execution rules still apply in shadow mode.
    Neither IS trades nor gated-lane trades enter this independent ledger.
    Daily decisions only use shadow exits available strictly before midnight.
    """
    shadow_metrics, shadow, _ = simulate(df, signals, start=start, **costs)
    gates = daily_health(shadow, df.index[start],
                         df.index[-1] + pd.Timedelta(nanoseconds=1), minimum_trades)
    metrics, records, equity = simulate(df, signals, start=start,
                                       health=health_at(gates, df.index), **costs)
    if costs.get("account_model") is not None:
        metrics["Shadow Entry Rejections"] = shadow_metrics["Entry Rejections"]
        metrics["Shadow Liquidation Events"] = shadow_metrics.get("Liquidation Events", 0)
    return metrics, records, equity, shadow, gates


def benched_metrics():
    """Cash-only result for unsupported markets; never simulate fake perps."""
    return {"Win Rate %": 0., "Net Return %": 0., "Profit Factor": np.nan,
            "Sharpe Ratio": np.nan, "Max Drawdown %": 0.,
            "Expectancy per Trade": 0., "Trade Count": 0, "Gross Profit": 0.,
            "Gross Loss": 0., "Net PnL": 0.}


def revenue_frames(manifest):
    """Use validated long BTC history when present; retain the 30-day fallback."""
    from data.fetch_data import aggregate_ohlcv, validate

    history = manifest.get("history", {}).get("BTC")
    metadata = history if history is not None else manifest
    start, end, split = (pd.Timestamp(metadata[key]) for key in ("start", "end", "split"))
    if not start < split < end:
        raise ValueError("Revenue split must lie within data coverage")
    frames = {}
    for interval, minutes in [("1m", 1), ("15m", 15), ("1h", 60), ("4h", 240)]:
        if history is not None:
            record = history["timeframes"][interval]
            frames[interval] = pd.read_csv(ROOT / record["path"], index_col="Date", parse_dates=True)
            if len(frames[interval]) != record["rows"]:
                raise ValueError(f"History {interval} row count disagrees with manifest")
        elif interval == "1m":
            frames[interval] = pd.read_csv(ROOT / "data/BTC-USDT_1m.csv.gz", index_col="Date", parse_dates=True)
        else:
            frames[interval] = aggregate_ohlcv(frames["1m"], minutes, as_of=end)
        validate(frames[interval], start, end, minutes)
    return frames, split


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--symbol", choices=["BTC", "ETH"], help="Run one symbol, preserving other cached benchmark rows")
    args = parser.parse_args()
    manifest = json.loads((ROOT / "data/manifest.json").read_text())
    split = pd.Timestamp(manifest["split"])
    rows = []
    health_rows, shadow_rows = [], []
    modules = plugins()
    legacy = [m for m in modules if not hasattr(m, "REQUIRED_TIMEFRAMES")]
    selected = [args.symbol] if args.symbol else ["BTC", "ETH"]
    for symbol in selected:
        for interval in ["1m", "15m"]:
            df = pd.read_csv(ROOT / f"data/{symbol}-USDT_{interval}.csv.gz", index_col="Date", parse_dates=True)
            for module in legacy:
                signals = module.build_signal(df)
                for window in ["IS", "OOS"]:
                    sample = df.loc[df.index < split] if window == "IS" else df
                    start = 0 if window == "IS" else int(df.index.searchsorted(split))
                    for scenario, multiplier in [("base", 1), ("stress", 2)]:
                        metrics, _, _ = simulate(sample, signals.loc[sample.index], start, 10 * multiplier, 5 * multiplier, module.PARAMETERS.get("trailing", False))
                        rows.append({"Symbol": symbol, "Interval": interval, "Window": window, "Scenario": scenario, "Strategy": module.__name__.split(".")[-1], **metrics})
                        print(f"{symbol} {interval} {window} {scenario} {module.__name__}: {metrics['Trade Count']} trades", flush=True)
        if symbol == "BTC":
            frames, revenue_split = revenue_frames(manifest)
            from indicators.regime import classify_regime
            hourly = frames["1h"]
            regimes = classify_regime(hourly.High, hourly.Low, hourly.Close).regime
            for module in [m for m in modules if hasattr(m, "REQUIRED_TIMEFRAMES")]:
                interval = module.DECISION_TIMEFRAME
                minutes = {"1h": 60, "15m": 15, "4h": 240}[interval]
                for scenario, multiplier in [("base", 1), ("stress", 2)]:
                    strategy = module.__name__.split(".")[-1]
                    identity = {"Symbol": symbol, "Interval": interval,
                                "Scenario": scenario, "Strategy": strategy}
                    # This runner has spot candles and synthetic accounting.
                    # Funding plugins require genuine perpetual bars AND a
                    # funding/margin ledger; do not substitute spot shadow fills.
                    if "perpetual_accounting" in getattr(module, "REQUIRED_DATA", ()):
                        status = "benched: missing perpetual bars, settled funding, venue access and perpetual accounting"
                        for window in ["IS", "OOS"]:
                            rows.append({**identity, "Window": window, **benched_metrics(),
                                         "Status": status, "Shadow Trade Count": 0,
                                         "Health Eligible Days": 0})
                            print(f"{symbol} {interval} {window} {scenario} {strategy}: 0 trades ({status})", flush=True)
                        continue
                    decisions = module.build_signal(frames[interval], timeframes=frames,
                        regime=regimes, health=True, frequency=True, round_trip_cost=.003 * multiplier)
                    overlay = (module.execution_eligibility(frames["1m"], timeframes=frames,
                               regime=regimes) if hasattr(module, "execution_eligibility") else None)
                    signals = execution_signals(frames["1m"], decisions, minutes,
                                                eligibility=overlay)
                    for window in ["IS", "OOS"]:
                        sample = frames["1m"].loc[frames["1m"].index < revenue_split] if window == "IS" else frames["1m"]
                        start = 0 if window == "IS" else int(sample.index.searchsorted(revenue_split))
                        costs = dict(fee_bps=10 * multiplier, slippage_bps=5 * multiplier,
                                     trailing=module.PARAMETERS.get("trailing", False))
                        shadow_count, eligible_days = 0, 0
                        if window == "OOS":
                            metrics, _, _, shadow, gates = simulate_with_health(sample,
                                signals.loc[sample.index], start, module.PARAMETERS["min_trades_90d"], **costs)
                            shadow_count, eligible_days = len(shadow), int(gates.healthy.sum())
                            health_rows.extend({**identity, **row} for row in gates.reset_index().to_dict("records"))
                            shadow_rows.extend({**identity, **row} for row in shadow)
                            status = "daily OOS shadow health gate" if eligible_days else "benched: insufficient OOS shadow health/frequency evidence"
                        else:
                            metrics = benched_metrics()
                            status = "benched: IS excluded from health evidence"
                        rows.append({**identity, "Window": window, **metrics, "Status": status,
                                     "Shadow Trade Count": shadow_count, "Health Eligible Days": eligible_days})
                        print(f"{symbol} {interval} {window} {scenario} {strategy}: {metrics['Trade Count']} trades; {shadow_count} shadow trades; {eligible_days} eligible days ({status}; {regimes.notna().sum()} ready 1h regimes)", flush=True)
    results = pd.DataFrame(rows)
    output = ROOT / "benchmark_results.csv"
    if args.symbol and output.exists():
        prior = pd.read_csv(output)
        results = pd.concat([prior.loc[~prior.Symbol.isin(selected)], results], ignore_index=True)
    results = results.sort_values(["Symbol", "Interval", "Strategy", "Window", "Scenario"], kind="stable").reset_index(drop=True)
    results.to_csv(ROOT / "benchmark_results.csv", index=False)
    if "BTC" in selected:
        pd.DataFrame(health_rows, columns=["Symbol", "Interval", "Scenario", "Strategy", "evaluation",
            "trade_count_90d", "profit_factor_90d", "frequency", "healthy", "reason"]).to_csv(ROOT / "health_gates.csv", index=False)
        pd.DataFrame(shadow_rows, columns=["Symbol", "Interval", "Scenario", "Strategy", "exit",
            "available_at", "pnl", "reason"]).to_csv(ROOT / "shadow_trades.csv", index=False)
    leaderboard(results, manifest)


def table(df):
    def fmt(v):
        if isinstance(v, (float, np.floating)):
            return "n/a" if np.isnan(v) else ("∞" if np.isinf(v) else f"{v:.3f}")
        return str(v)
    return "| " + " | ".join(df.columns) + " |\n| " + " | ".join(["---"] * len(df.columns)) + " |\n" + "\n".join("| " + " | ".join(fmt(v) for v in row) + " |" for row in df.itertuples(index=False, name=None))


def leaderboard(results, manifest):
    lines = ["# Strategy leaderboard", "", f"Data: {manifest['start']} to {manifest['end']} (exclusive); split: {manifest['split']}.", "", "Sources: " + "; ".join(v['source'] for v in manifest['symbols'].values()), "", "Fixed parameters, single chronological 21-day IS / 9-day OOS holdout. No optimization. OOS uses IS history for indicator warm-up only, starts flat with $100,000 per market/timeframe. This is one walk-forward fold, not evidence of robustness across historical regimes.", "", "Base costs per side: fee 10 bps + slippage 5 bps. Stress doubles both to 20 + 10 bps. Synthetic shorts omit funding/borrow; no leverage. Same-bar stop/target collisions resolve to the stop. Daily-return Sharpe annualizes at √365 and is highly uncertain over nine days.", "", "## OOS ranking", "", "Ranked separately for each cost scenario by pooled trade Profit Factor, then pooled Win Rate. Profit/loss and trade counts are summed across BTC/ETH and both timeframes; these overlapping experiments are not a portfolio. PF is n/a with no trades and ∞ with gains but no losses."]
    history = manifest.get("history", {}).get("BTC")
    if history:
        lines += ["", f"BTC revenue history (plugins 06–08): {history['start']} to {history['end']} (exclusive); OOS split: {history['split']}. Source: {history['source']}; {len(history['sources'])} monthly ZIPs, {history['rows_1m']:,} validated 1m bars. Prior history supplies indicator warm-up only. This is a single final three-calendar-month holdout, not the PLAN's rolling 12-month/3-month fold evaluation. The 21-day/9-day window above applies only to legacy 01–05; pooled rankings mix those evaluation windows and are descriptive only."]
    lines += ["", "Plugins 06–07 use completed 1h/15m decisions replayed on 1m candles for BTC only. An independent frozen OOS shadow lane continues hypothetical execution while benched. At 00:00 UTC, only shadow trades available strictly before evaluation in the preceding 90 calendar days count: net PF must be >=1.0 and frequency >=6 (06) or >=24 (07). Unknown PF is off. IS trades never seed health. A failed gate blocks entries and closes exposure at the next executable open. Base/stress ledgers stay separate. Daily decisions and hypothetical trades are saved in health_gates.csv and shadow_trades.csv. These child gates do not implement PLAN 09's portfolio hysteresis, matched-stress or drawdown gates.", "", "Plugin 08 is explicitly benched: the cached market is spot, with no settled funding, verified venue access or perpetual funding/margin accounting. Neither active nor shadow spot fills substitute for perpetual execution. Cash/no-trade results are not a test of profitability. Legacy 01–05 remain baseline experiments."]
    for scenario in ["base", "stress"]:
        ranks = []
        for strategy, g in results[(results.Window == "OOS") & (results.Scenario == scenario)].groupby("Strategy"):
            count, gain, loss = g['Trade Count'].sum(), g['Gross Profit'].sum(), g['Gross Loss'].sum()
            ranks.append({"Strategy": strategy, "Profit Factor": gain / loss if loss else (float('inf') if gain else float('nan')), "Win Rate %": (g['Win Rate %'] * g['Trade Count']).sum() / count if count else 0., "Trades": count, "Expectancy ($/trade)": g['Net PnL'].sum() / count if count else 0.})
        ranked = pd.DataFrame(ranks).sort_values(["Profit Factor", "Win Rate %"], ascending=False, na_position="last")
        lines += ["", f"### {scenario.title()}", "", table(ranked)]
    lines += ["", "## Full benchmark", "", "Expectancy is net dollars per closed trade; drawdown is a positive loss magnitude. All rows start at $100,000.", "", table(results.drop(columns=["Gross Profit", "Gross Loss", "Net PnL"])), "", "## Indicator formulas and parameters", "", (ROOT / "indicators/FORMULAS.md").read_text()]
    for module in plugins():
        lines += ["", f"### {module.__name__.split('.')[-1]}", "", module.__doc__, "", "```json", json.dumps(module.PARAMETERS, indent=2), "```"]
    lines += ["", "Supported strategies size units = min(equity × 0.01 / prior ATR stop distance, equity / (entry price × (1 + fee))). Entries use completed close signals at next open plus adverse slippage. Plugins 02 and 06 tighten ATR stops using completed decision closes; 06–07 also have explicit rule, eligibility and time exits. Plugin 08 remains benched pending perpetual data/accounting."]
    (ROOT / "LEADERBOARD.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
