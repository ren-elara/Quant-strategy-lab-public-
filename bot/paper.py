"""BTCUSDT PAPER runner. No credentials, private endpoints, or live orders.

REST polls completed 1m bars, 15m/1h closes and completed 4h confirmation.
Signals and next-open replay use the existing frozen plugins. Each child has
independent $100,000 shadow and gated paper accounts; these are NOT a portfolio.
06/07 shorts are synthetic research (no borrow/funding). 08 is evaluated but
always benched here: spot candles cannot supply perpetual accounting.

Run from the repository: python -m bot.paper [--once]. A fresh run warms up
indicators, starts flat, and never trades its bootstrap history. Daily UTC
summaries are once-per-day observation snapshots, not end-of-day statements.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import copy
import csv
import fcntl
import importlib
import json
import logging
import math
import os
import signal as process_signal
import tomllib
import uuid
from pathlib import Path
import time

import pandas as pd
import requests
import yaml
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from config.schema import Config, RuntimeConfig
from bot.lifecycle import Lifecycle, State
from bot.basis import BasisRunner, BasisPublic
from bot.telemetry import write_snapshot
from bot.signals import evaluate_signals as evaluate_signal_records
from bot.ping import load_notifier
from portfolio.capability import load_capability_cards
from bot import __version__
from backtest.health import daily_health
from data.fetch_data import COLS, validate
from indicators.regime import classify_regime

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
ROOT = PACKAGE_ROOT
MINUTE = pd.Timedelta(minutes=1)
INTERVALS = {"1m": 1, "15m": 15, "1h": 60, "4h": 240}
MODULES = {key: importlib.import_module("strategies." + name) for key, name in {
    "06": "06_hourly_donchian_atr_breakout",
    "07": "07_fifteen_min_rsi_chop",
    "08": "08_funding_rate_signal",
}.items()}
LANES = ("shadow", "paper")
CAPITAL, FEE, SLIP = 100000., .001, .0005
LOG = logging.getLogger(__name__)
EXIT_OK = 0
EXIT_USAGE = 2
EXIT_LOCKED = 3
EXIT_DATA = 4
EXIT_STATE = 5
TRADE_FIELDS = ["id", "Strategy", "lane", "entry", "exit", "available_at",
                "direction", "quantity", "entry_price", "exit_price", "pnl", "reason"]
GATE_FIELDS = ["id", "evaluation", "Strategy", "trade_count_90d",
               "profit_factor_90d", "frequency", "healthy", "status", "reason"]


class PaperHelpFormatter(argparse.ArgumentDefaultsHelpFormatter):
    """Show useful defaults without advertising sentinel None values."""

    def _get_help_string(self, action):
        if action.default is None:
            return action.help
        return super()._get_help_string(action)


def default_state_root():
    """Keep checkout state local and installed-wheel state user-writable."""
    # Tests and embedding callers may intentionally provide an alternate root.
    if ROOT != PACKAGE_ROOT:
        return ROOT
    if (ROOT / "research" / "PLAN.md").is_file():
        return ROOT
    return Path.home() / ".local" / "share" / "quant-strategy-lab"


def utc(value):
    stamp = pd.Timestamp(value)
    if pd.isna(stamp) or stamp.tzinfo is None:
        raise ValueError("Paper timestamps must be timezone-aware")
    return stamp.tz_convert("UTC")


def empty_frame():
    return pd.DataFrame(columns=COLS, index=pd.DatetimeIndex([], tz="UTC"), dtype=float)


class PublicBinance:
    """GET-only Binance spot data, with public REST fallback and bounded retries.

    API contract: Binance Spot REST market-data /api/v3/klines. The data-only
    host is preferred; neither host is replaced with another venue or proxy.
    """

    HOSTS = ("https://data-api.binance.vision", "https://api.binance.com")

    def __init__(self):
        self.http = requests.Session()
        self.http.mount("https://", HTTPAdapter(max_retries=Retry(
            total=2, backoff_factor=.5, status_forcelist=[429, 500, 502, 503, 504],
            allowed_methods=["GET"], respect_retry_after_header=False)))

    def close(self):
        self.http.close()

    def _page(self, params):
        errors = []
        for host in self.HOSTS:
            try:
                response = self.http.get(host + "/api/v3/klines", params=params, timeout=10)
                response.raise_for_status()
                rows = response.json()
                if not isinstance(rows, list):
                    raise ValueError("Unexpected Binance kline response")
                return rows
            except (requests.RequestException, ValueError) as exc:
                errors.append(f"{host}: {exc}")
        raise RuntimeError("Public Binance data unavailable: " + "; ".join(errors))

    def klines(self, interval, start, end):
        """Validated [start,end) completed bars; paginate without filling gaps."""
        start, end = utc(start), utc(end)
        minutes = INTERVALS[interval]
        if start >= end:
            return empty_frame()
        cursor, finish = start.value // 1000000, end.value // 1000000
        rows = []
        while cursor < finish:
            page = self._page({"symbol": "BTCUSDT", "interval": interval,
                               "startTime": int(cursor), "endTime": int(finish - 1),
                               "limit": 1000})
            if not page:
                raise ValueError(f"Missing {interval} Binance candles")
            for row in page:
                opened = int(row[0])
                if opened < cursor or opened >= finish or int(row[6]) != opened + minutes * 60000 - 1:
                    raise ValueError("Unexpected candle boundary or unfinished candle")
                rows.append([opened, *map(float, row[1:6])])
            next_cursor = int(page[-1][0]) + minutes * 60000
            if next_cursor <= cursor:
                raise ValueError("Kline pagination stalled")
            cursor = next_cursor
        frame = pd.DataFrame(rows, columns=["timestamp", *COLS])
        frame.index = pd.to_datetime(frame.pop("timestamp"), unit="ms", utc=True)
        return validate(frame, start, end, minutes)


def evaluate_signals(frames, as_of):
    """Evaluate 06/07/08 using completed candles, bypassing only shadow health.

    The 08 plugin sees the actual spot provenance and no funding/venue access;
    its fail-closed signal is retained for diagnostics, never substituted.
    """
    completed = {}
    for interval in ("15m", "1h", "4h"):
        frame = frames[interval]
        frame = frame.loc[frame.index + pd.Timedelta(minutes=INTERVALS[interval]) <= utc(as_of)].copy()
        if frame.empty:
            raise ValueError(f"Missing completed {interval} warm-up candles")
        validate(frame, frame.index[0], frame.index[-1] + pd.Timedelta(minutes=INTERVALS[interval]), INTERVALS[interval])
        frame.attrs.update(market="binance_spot", symbol="BTCUSDT")
        completed[interval] = frame
    hourly = completed["1h"]
    regime = classify_regime(hourly.High, hourly.Low, hourly.Close).regime
    return {key: module.build_signal(completed[module.DECISION_TIMEFRAME],
                                    timeframes=completed, regime=regime,
                                    health=True, frequency=True, round_trip_cost=.003)
            for key, module in MODULES.items()}


def _pack(frame):
    return [[stamp.isoformat(), *map(float, row)] for stamp, row in zip(frame.index, frame[COLS].to_numpy())]


def _unpack(rows):
    if not rows:
        return empty_frame()
    frame = pd.DataFrame(rows, columns=["timestamp", *COLS])
    frame.index = pd.to_datetime(frame.pop("timestamp"), utc=True)
    return frame


class PaperRunner:
    """Restartable independent shadow/gated lanes; state is the durable journal.

    Write state atomically BEFORE appending CSV/log projections. Event IDs make
    projection recovery idempotent after an interruption between these writes.
    Do not seed this state or its evidence from historical benchmark ledgers.
    """

    def __init__(self, root=ROOT, *, client=None, runtime_config=None,
                 basis_client=None, basis_shadow_only=True, capability_cards=None,
                 notifier=None, notification_config=None):
        self.root = Path(root)
        self.folder = self.root / "paper"
        self.folder.mkdir(parents=True, exist_ok=True)
        self.path = self.folder / "state.json"
        self.client = client
        self.runtime_config = runtime_config or RuntimeConfig()
        if capability_cards is None:
            card_path = PACKAGE_ROOT / "config" / "capability_cards.yaml"
            self.capability_cards = load_capability_cards(card_path) if card_path.exists() else {}
        elif isinstance(capability_cards, (str, Path)):
            self.capability_cards = load_capability_cards(capability_cards)
        else:
            self.capability_cards = capability_cards
        self.notifier = notifier or load_notifier(self.folder / "signals.jsonl",
                                                  notification_config)
        self.lifecycle = Lifecycle(self.folder, self.runtime_config)
        self.cycle_id = None
        public_basis = basis_client or (BasisPublic(client.http) if hasattr(client, "http") else None)
        self.basis = (BasisRunner(self.folder, client=public_basis, shadow_only=basis_shadow_only,
                                  kill_switch_path=self.root / "kill_switch") if public_basis else None)
        self.state = json.loads(self.path.read_text()) if self.path.exists() else None
        if self.state is not None:
            if self.state.get("version") != 1 or self.state.get("mode") != "PAPER":
                raise ValueError("Unsupported paper state; refusing to reset accounts")
            # Fail closed on incomplete/corrupt state rather than reset capital.
            for field in ("started_at", "last_timestamp", "positions", "cash", "equity",
                          "candles", "trades", "gates", "summaries"):
                if field not in self.state:
                    raise ValueError(f"Incomplete paper state: {field}")
            for lane in LANES:
                for key in MODULES:
                    if not math.isfinite(self.state["cash"][lane][key]):
                        raise ValueError("Nonfinite cash in paper state")
                    self.state["positions"][lane][key]  # require all sleeves
            self._project()

    def _initialize(self, now):
        self.state = {"version": 1, "mode": "PAPER", "started_at": now.isoformat(),
                      "last_timestamp": None, "candles": {}, "trades": [], "gates": [],
                      "summaries": [], "latest_signals": {}, "data_status": "warming-up",
                      "positions": {lane: dict.fromkeys(MODULES) for lane in LANES},
                      "cash": {lane: dict.fromkeys(MODULES, CAPITAL) for lane in LANES},
                      "equity": {lane: dict.fromkeys(MODULES, CAPITAL) for lane in LANES}}

    def _snapshot(self, now):
        if self.client is None:
            raise ValueError("A public market-data client is required")
        frames = {}
        for interval, count in (("1h", 1000), ("15m", 1000), ("4h", 250)):
            duration = pd.Timedelta(minutes=INTERVALS[interval])
            end = now.floor(f"{INTERVALS[interval]}min")
            old = _unpack(self.state["candles"].get(interval, []))
            start = old.index[-1] + duration if not old.empty else end - count * duration
            new = self.client.klines(interval, start, end) if start < end else empty_frame()
            frames[interval] = pd.concat([old, new])
        end = now.floor("min")
        start = utc(self.state["last_timestamp"]) + MINUTE if self.state["last_timestamp"] else end - MINUTE
        minutes = self.client.klines("1m", start, end) if start < end else empty_frame()
        if start < end:
            validate(minutes, start, end)
        return frames, minutes

    def _gates(self, stamp):
        day = stamp.normalize()
        existing = {row["id"]: row for row in self.state["gates"]}
        decisions = {}
        for key, module in MODULES.items():
            identity = f"{day.date()}:{key}"
            if identity not in existing:
                records = [{name: row[name] for name in ("exit", "available_at", "pnl")}
                           for row in self.state["trades"] if row["lane"] == "shadow" and row["Strategy"] == key]
                start = max(utc(self.state["started_at"]).normalize(), day - pd.Timedelta(days=90))
                result = daily_health(records, start, day + pd.Timedelta(days=1),
                                      module.PARAMETERS["min_trades_90d"]).loc[day]
                healthy = bool(result.healthy) and key != "08"
                pf = float(result.profit_factor_90d)
                row = {"id": identity, "evaluation": day.isoformat(), "Strategy": key,
                       "trade_count_90d": int(result.trade_count_90d),
                       "profit_factor_90d": pf if math.isfinite(pf) else ("inf" if pf > 0 else None),
                       "frequency": bool(result.frequency), "healthy": healthy,
                       "status": "ACTIVE" if healthy else "BENCHED",
                       "reason": "missing-perpetual-data-access-accounting" if key == "08" else result.reason}
                self.state["gates"].append(row)
                existing[identity] = row
            decisions[key] = existing[identity]["status"] == "ACTIVE"
        return decisions

    def _close(self, lane, key, price, stamp, reason, *, intrabar=False):
        position = self.state["positions"][lane][key]
        quantity = position["quantity"]
        fill = price * (1 - position["direction"] * SLIP)
        exit_fee = abs(quantity) * fill * FEE
        gross = quantity * (fill - position["entry_price"])
        self.state["cash"][lane][key] += gross - exit_fee
        self.state["trades"].append({
            "id": f"{lane}:{key}:{position['entry']}:{stamp.isoformat()}",
            "Strategy": key, "lane": lane, "entry": position["entry"],
            "exit": stamp.isoformat(), "available_at": (stamp + MINUTE if intrabar else stamp).isoformat(),
            "direction": position["direction"], "quantity": abs(quantity),
            "entry_price": position["entry_price"], "exit_price": fill,
            "pnl": gross - position["entry_fee"] - exit_fee, "reason": reason})
        self.state["positions"][lane][key] = None

    def _step(self, lane, key, bar, stamp, intent, active, fresh):
        positions = self.state["positions"][lane]
        position = positions[key]
        side = "long" if position and position["direction"] > 0 else "short"
        if position:
            direction = position["direction"]
            if key == "06" and intent is not None:
                candidate = float(intent[f"trail_stop_{side}"])
                if math.isfinite(candidate):
                    position["stop"] = (max if direction > 0 else min)(position["stop"], candidate)
            reason, price = None, float(bar.Open)
            if direction * (bar.Open - position["stop"]) <= 0:
                reason = "stop-gap"
            elif direction * (bar.Open - position["target"]) >= 0:
                reason, price = "target-gap", position["target"]
            elif self.kill_switch:
                reason = "kill-switch"
            elif lane == "paper" and not active:
                reason = "health-off"
            elif intent is None or not bool(intent[f"eligible_{side}"]):
                reason = "ineligible"
            elif bool(intent[f"close_{side}"]):
                reason = "rule-exit"
            elif stamp >= utc(position["entry"]) + pd.Timedelta(minutes=position["max_hold_minutes"]):
                reason = "time-exit"
            elif intent.signal == -direction:
                reason = "opposite-signal"
            if reason:
                self._close(lane, key, price, stamp, reason)
                return  # no same-bar re-entry/reversal
        elif intent is not None and int(intent.signal) and key != "08":
            direction = int(intent.signal)
            side = "long" if direction > 0 else "short"
            fill = float(bar.Open) * (1 + direction * SLIP)
            distance, target = float(intent.stop_distance), float(intent.target_distance)
            # Check the persistent latch immediately before EVERY simulated entry.
            if (not self.kill_switch and self.lifecycle.state == State.RUNNING and fresh and (lane == "shadow" or active)
                    and bool(intent[f"eligible_{side}"]) and math.isfinite(distance)
                    and distance > 0 and math.isfinite(target) and target / fill > 4 * (FEE + SLIP)):
                cash = self.state["cash"][lane][key]
                units = max(0., min(cash * .01 / distance, cash / (fill * (1 + FEE))))
                if units:
                    entry_fee = units * fill * FEE
                    self.state["cash"][lane][key] -= entry_fee
                    positions[key] = {"entry": stamp.isoformat(), "direction": direction,
                                      "quantity": direction * units, "entry_price": fill,
                                      "entry_fee": entry_fee, "stop": fill - direction * distance,
                                      "target": fill + direction * target,
                                      "max_hold_minutes": float(intent.max_hold_minutes)}
        position = positions[key]
        if position:
            long = position["direction"] > 0
            stop_hit = bar.Low <= position["stop"] if long else bar.High >= position["stop"]
            target_hit = bar.High >= position["target"] if long else bar.Low <= position["target"]
            if stop_hit:
                self._close(lane, key, position["stop"], stamp, "stop", intrabar=True)
            elif target_hit:
                self._close(lane, key, position["target"], stamp, "target", intrabar=True)

    @property
    def kill_switch(self):
        return (self.root / "kill_switch").exists() or self.lifecycle.state == State.HALTED

    def run_cycle(self, now=None):
        live_clock = now is None
        now = utc(now) if now is not None else pd.Timestamp.now(tz="UTC")
        self.cycle_id = str(uuid.uuid4())
        self.lifecycle.begin(now, kill_switch=self.kill_switch)
        if self.state is None:
            self._initialize(now)
        if self.kill_switch:
            LOG.warning("kill_switch present: new paper/shadow entries halted; latch preserved")
        before = copy.deepcopy(self.state)
        try:
            frames, minutes = self._snapshot(now)
            signals = evaluate_signals(frames, now)
            # Slow REST responses must not make an old execution minute fresh.
            observed_at = pd.Timestamp.now(tz="UTC") if live_clock else now
            newest = minutes.index[-1] if not minutes.empty else (
                utc(self.state["last_timestamp"]) if self.state["last_timestamp"] else None)
            freshness = max(0., (observed_at - newest - MINUTE).total_seconds()) if newest is not None else None
            # Warmup and watchdog are evaluated before any new simulated entry.
            self.lifecycle.healthy(observed_at, freshness)
            if self.lifecycle.state == State.RUNNING:
                decision_prices = {}
                for key, module in MODULES.items():
                    duration = pd.Timedelta(minutes=INTERVALS[module.DECISION_TIMEFRAME])
                    price_frame = frames[module.DECISION_TIMEFRAME]
                    decision_prices[key] = price_frame.loc[
                        price_frame.index + duration <= utc(now)]
                signal_records = evaluate_signal_records(
                    signals, timestamp=observed_at,
                    decision_minutes={key: INTERVALS[module.DECISION_TIMEFRAME]
                                      for key, module in MODULES.items()},
                    balance_usd=self.runtime_config.signal_balance_usd,
                    capability_cards=self.capability_cards, price_frames=decision_prices)
                for record in signal_records:
                    self.notifier.publish(record)
            for interval, frame in frames.items():
                self.state["candles"][interval] = _pack(frame)
            for key, frame in signals.items():
                last = frame.iloc[-1]
                self.state["latest_signals"][key] = {
                    "decision": (frame.index[-1] + pd.Timedelta(minutes=INTERVALS[MODULES[key].DECISION_TIMEFRAME])).isoformat(),
                    "signal": int(last.signal), "regime": None if pd.isna(last.regime) else str(last.regime)}
            if self.state["last_timestamp"] is None:
                # Warm-up observations are never historical paper evidence.
                if minutes.empty:
                    raise ValueError("Missing initial completed execution minute")
                self.state["last_timestamp"] = minutes.index[-1].isoformat()
            else:
                for stamp, bar in minutes.iterrows():
                    active = self._gates(stamp)
                    fresh = stamp + MINUTE >= observed_at - pd.Timedelta(seconds=self.runtime_config.stale_after_seconds)
                    for key, frame in signals.items():
                        duration = pd.Timedelta(minutes=INTERVALS[MODULES[key].DECISION_TIMEFRAME])
                        offset = frame.index.searchsorted(stamp - duration, side="right") - 1
                        intent = frame.iloc[offset].copy() if offset >= 0 else None
                        available = frame.index[offset] + duration if offset >= 0 else None
                        if available is None or stamp - available >= duration:
                            intent = None
                        elif stamp != available:
                            intent["signal"] = 0  # impulses only at the next execution open
                        for lane in LANES:
                            self._step(lane, key, bar, stamp, intent, active[key], fresh)
                            position = self.state["positions"][lane][key]
                            unrealized = position["quantity"] * (bar.Close - position["entry_price"]) if position else 0.
                            self.state["equity"][lane][key] = self.state["cash"][lane][key] + unrealized
                    self.state["last_timestamp"] = stamp.isoformat()
            self.state["data_status"] = "stale-data; entries blocked" if self.lifecycle.reason == "stale-data" else "ok"
        except (requests.RequestException, RuntimeError, ValueError, KeyError, IndexError, TypeError):
            self.state = before  # no cursor/account progress on an incomplete cycle
            self.state["data_status"] = "data-error; entries blocked"
            self.lifecycle.failed(now)
            self._finish(now)
            self._telemetry(now)
            raise
        if self.kill_switch:
            self.lifecycle.transition(State.HALTED, observed_at, "kill-switch")
        if self.basis is not None:
            self.state["basis"] = self.basis.cycle(
                observed_at, running=self.lifecycle.state == State.RUNNING,
                kill_switch=self.kill_switch)
        self._finish(observed_at)
        self._telemetry(observed_at)
        return self.state

    def _telemetry(self, now):
        # Legacy lanes remain explicitly separate accounts, never pooled equity.
        exposure = {lane: sum(abs(p["quantity"]) * p["entry_price"]
                              + p["direction"] * (self.state["equity"][lane][key] - self.state["cash"][lane][key])
                              for key, p in self.state["positions"][lane].items() if p) for lane in LANES}
        latest = self.state["last_timestamp"]
        age = max(0., (now - utc(latest) - MINUTE).total_seconds()) if latest else None
        return write_snapshot(self.folder, now, self.cycle_id or str(uuid.uuid4()),
                              equity=self.state["equity"], exposure=exposure,
                              gate_states={r["Strategy"]: r["status"] for r in self.state["gates"][-len(MODULES):]},
                              data_freshness_seconds=age, state=self.lifecycle.state.value,
                              config=self.runtime_config, kill_switch=self.kill_switch,
                              account_model="independent-research-accounts",
                              data_status=self.state["data_status"],
                              basis=self.state.get("basis", {"status": "no-public-perp-client"}))

    def shutdown(self, now=None):
        now = utc(now) if now is not None else pd.Timestamp.now(tz="UTC")
        self.lifecycle.shutdown(now)
        if self.state is not None:
            self._finish(now)
            self._telemetry(now)

    def _finish(self, now):
        active = self._gates(now)
        day = str(now.date())
        if not any(row["date"] == day for row in self.state["summaries"]):
            equity = ";".join(f"{lane}:" + ",".join(f"{k}={v:.2f}" for k, v in self.state["equity"][lane].items()) for lane in LANES)
            positions = ";".join(f"{lane}:" + ",".join(k for k, v in self.state["positions"][lane].items() if v) for lane in LANES)
            gates = ",".join(f"{k}={'ACTIVE' if v else 'BENCHED'}" for k, v in active.items())
            counts = ",".join(f"{lane}={sum(t['lane'] == lane for t in self.state['trades'])}" for lane in LANES)
            line = (f"{day} asof={now.isoformat()} PAPER independent_accounts equity=[{equity}] "
                    f"open_positions=[{positions}] gates=[{gates}] closed_trades_total=[{counts}] "
                    f"data={self.state['data_status']} kill_switch={self.kill_switch}")
            self.state["summaries"].append({"date": day, "line": line})
        self.state["observed_at"] = now.isoformat()
        self.state["kill_switch"] = self.kill_switch
        temporary = self.path.with_suffix(".tmp")
        with temporary.open("w") as stream:
            json.dump(self.state, stream, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(self.path)
        self._project()

    def _project(self):
        for filename, fields, rows in (
            ("shadow_trades.csv", TRADE_FIELDS, [t for t in self.state["trades"] if t["lane"] == "shadow"]),
            ("paper_trades.csv", TRADE_FIELDS, [t for t in self.state["trades"] if t["lane"] == "paper"]),
            ("health_gates.csv", GATE_FIELDS, self.state["gates"]),
        ):
            path = self.folder / filename
            existing = set()
            damaged = False
            canonical = {row["id"]: {field: "" if row.get(field) is None else str(row.get(field, ""))
                                      for field in fields} for row in rows}
            if path.exists():
                with path.open(newline="") as stream:
                    reader = csv.DictReader(stream)
                    damaged = reader.fieldnames != fields
                    for row in reader:
                        identity = row.get("id")
                        if identity in existing or row != canonical.get(identity):
                            damaged = True
                        existing.add(identity)
            if damaged:
                # A crash can leave half an appended CSV row. Rebuild only that
                # projection from the authoritative, atomically saved journal.
                temporary = path.with_suffix(".tmp")
                with temporary.open("w", newline="") as stream:
                    writer = csv.DictWriter(stream, fieldnames=fields)
                    writer.writeheader()
                    writer.writerows(rows)
                temporary.replace(path)
                continue
            # A fresh or recovered projection contains each journal event once.
            header = not path.exists() or path.stat().st_size == 0
            with path.open("a", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=fields)
                if header:
                    writer.writeheader()
                writer.writerows(row for row in rows if row["id"] not in existing)
        path = self.folder / "summary.log"
        existing = set(path.read_text().splitlines()) if path.exists() else set()
        with path.open("a") as stream:
            for row in self.state["summaries"]:
                if row["line"] not in existing:
                    stream.write(row["line"] + "\n")


@contextmanager
def runner_lock(folder):
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / ".runner.lock").open("a") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise LockUnavailable("Another paper runner holds this state directory") from exc
        try:
            yield
        finally:
            fcntl.flock(stream, fcntl.LOCK_UN)


class LockUnavailable(RuntimeError):
    """The requested paper state directory already has a writer."""


def _load_runtime_config(path):
    """Read JSON, TOML, or YAML and validate every field with the shared schema."""
    path = Path(path).expanduser()
    try:
        raw = path.read_text(encoding="utf-8")
        suffix = path.suffix.lower()
        if suffix == ".json":
            mapping = json.loads(raw)
        elif suffix == ".toml":
            mapping = tomllib.loads(raw)
        elif suffix in (".yaml", ".yml"):
            mapping = yaml.safe_load(raw)
        else:
            raise ValueError("use a .json, .toml, .yaml, or .yml config file")
        return Config.from_mapping(mapping).runtime
    except (OSError, UnicodeError, json.JSONDecodeError, tomllib.TOMLDecodeError,
            yaml.YAMLError, ValueError) as exc:
        raise ValueError(f"{path}: {exc}") from exc


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="quant-paper",
        description="Observe BTCUSDT public market data in a restartable paper account.",
        epilog="No credentials, private endpoints, or exchange orders are used.",
        formatter_class=PaperHelpFormatter)
    parser.add_argument("--version", action="version", version=f"quant-strategy-lab {__version__}")
    parser.add_argument("--config", type=Path, help="Runtime settings (.json, .toml, .yaml, or .yml)")
    parser.add_argument("--root", type=Path, default=default_state_root(),
                        help="Directory for paper state and the kill-switch latch")
    parser.add_argument("--dry-run", action="store_true",
                        help="Validate settings and exit without network access or state changes")
    parser.add_argument("--once", action="store_true", help="One public-data evaluation cycle, then exit")
    parser.add_argument("--poll-seconds", type=float, default=None,
                        help="Override configured polling; defaults to the config value or 30 seconds")
    parser.add_argument("--basis-paper", action="store_true",
                        help="Enable health-gated basis PAPER lane (default shadow only; no real orders)")
    args = parser.parse_args(argv)

    try:
        runtime_config = _load_runtime_config(args.config) if args.config else RuntimeConfig()
        poll_seconds = runtime_config.poll_seconds if args.poll_seconds is None else args.poll_seconds
        # Keep the loop floor explicit for both CLI overrides and config files.
        if not math.isfinite(poll_seconds) or poll_seconds < 1:
            raise ValueError("poll_seconds must be finite and >= 1")
        runtime_config = RuntimeConfig(**{**runtime_config.__dict__, "poll_seconds": poll_seconds})
    except (TypeError, ValueError) as exc:
        parser.error(f"invalid runtime configuration: {exc}")

    if args.dry_run:
        print(f"DRY RUN OK · quant-strategy-lab {__version__} · poll={runtime_config.poll_seconds:g}s · no network or state changes")
        return EXIT_OK

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    LOG.info("quant-strategy-lab paper %s", __version__)
    client = PublicBinance()
    runner = None
    shutdown_requested = False

    def request_shutdown(signum, frame):
        nonlocal shutdown_requested
        shutdown_requested = True

    previous_handlers = {sig: process_signal.signal(sig, request_shutdown)
                         for sig in (process_signal.SIGTERM, process_signal.SIGINT)}
    state_root = args.root.expanduser().resolve()
    try:
        with runner_lock(state_root / "paper"):
            runner = PaperRunner(root=state_root, client=client, runtime_config=runtime_config,
                                 basis_shadow_only=not args.basis_paper)
            try:
                while not shutdown_requested:
                    delay = poll_seconds
                    try:
                        state = runner.run_cycle()
                        LOG.info("PAPER evaluated through %s; signals=%s; summaries=%s",
                                 state["last_timestamp"], state["latest_signals"], runner.folder / "summary.log")
                    except (requests.RequestException, RuntimeError, ValueError, KeyError, IndexError, TypeError) as exc:
                        delay = runner.lifecycle.backoff_seconds
                        LOG.error("PAPER data/evaluation failure; entries blocked: %s", exc)
                        if args.once:
                            return EXIT_DATA
                    if args.once:
                        return EXIT_OK
                    if not shutdown_requested:
                        time.sleep(delay)
            finally:
                runner.shutdown()
    except LockUnavailable as exc:
        LOG.error("PAPER state directory is locked: %s", exc)
        return EXIT_LOCKED
    except (ValueError, OSError) as exc:
        LOG.error("PAPER state/configuration error: %s", exc)
        return EXIT_STATE
    except KeyboardInterrupt:
        LOG.info("Paper runner stopped; last completed cycle is recoverable")
        return EXIT_OK
    finally:
        client.close()
        for sig, handler in previous_handlers.items():
            process_signal.signal(sig, handler)
    return EXIT_OK


if __name__ == "__main__":
    raise SystemExit(main())
