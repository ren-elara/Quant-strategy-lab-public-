"""Additive next-minute portfolio execution; legacy runner.simulate is unchanged.

OHLCV must represent linear-contract/spot prices and base-asset volume. Perps
require genuine funding observations at UTC 00/08/16 boundaries while held.
Stops/liquidations are protective market fills, exempt from participation limits;
voluntary fills share one per-asset volume budget. Funding precedes new entries.
"""
from __future__ import annotations

import copy
import math
import uuid

import pandas as pd

from config.schema import number, text
from portfolio.accounting import Portfolio, liquidation_price, timestamp
from portfolio.io import portfolio_lock

MINUTE = pd.Timedelta(minutes=1)
ACTIVE = {"PENDING", "PARTIAL"}


class MarginEngine:
    def __init__(self, portfolio: Portfolio):
        self.book = portfolio
        self.assets = {a.symbol: a for a in portfolio.config.assets}
        done = [e["timestamp"] for e in portfolio.events if e["kind"] == "decision" and e["payload"].get("phase") == "completed"]
        self.last_timestamp = pd.Timestamp(done[-1]) if done else None

    def submit(self, order_id, symbol, strategy, quantity, at, *, position_id=None,
               reduce_only=False, stop=None, target=None):
        """quantity is signed for entry; positive absolute units for reduce-only.

        Order IDs are caller-stable idempotency keys. An order submitted at t is
        eligible no earlier than t+1m. Cancellation/partial progress survives replay.
        """
        text("order_id", order_id)
        text("strategy", strategy)
        number("quantity", quantity, -float("inf"))
        if not quantity or symbol not in self.assets or type(reduce_only) is not bool:
            raise ValueError("Unknown asset or invalid order")
        at = pd.Timestamp(timestamp(at))
        if at != at.floor("min"):
            raise ValueError("Orders require minute decision boundaries")
        for name, value in (("stop", stop), ("target", target)):
            if value is not None:
                number(name, value, inclusive=False)
        position_id = position_id or order_id
        text("position_id", position_id)
        asset = self.assets[symbol]
        if not reduce_only and asset.instrument == "spot" and quantity < 0:
            raise ValueError("Spot borrowing/short selling is unsupported")
        order = {"id": order_id, "position_id": position_id, "symbol": symbol, "strategy": strategy,
                 "quantity": quantity, "remaining": abs(quantity), "reduce_only": reduce_only,
                 "submitted_at": timestamp(at), "available_at": timestamp(at + MINUTE),
                 "stop": stop, "target": target, "status": "PENDING", "last_fill_at": None}
        if order_id in self.book.orders:
            previous = self.book.orders[order_id]
            for key in ("position_id", "symbol", "strategy", "quantity", "reduce_only", "submitted_at", "stop", "target"):
                if previous[key] != order[key]:
                    raise ValueError("Order ID reused with different intent")
            return copy.deepcopy(previous)
        if self.book.pending_cycle is not None:
            raise ValueError("Recover interrupted execution minute before adding orders")
        if self.last_timestamp is not None and at < self.last_timestamp:
            raise ValueError("New orders cannot be backdated before the execution cursor")
        if reduce_only:
            pos = self.book.positions.get(position_id)
            if quantity < 0 or not pos or not pos["quantity"] or pos["symbol"] != symbol or pos["strategy"] != strategy:
                raise ValueError("Reduce-only order requires a matching open position")
        elif position_id in self.book.positions:
            # Only slices of this same order may add to a position.
            if order_id not in self.book.orders:
                raise ValueError("Position ID already exists")
        if not reduce_only and (self.book.halted or self.book.kill_switch_path.exists()):
            order["status"] = "REJECTED"
            order["reason"] = "kill-switch"
        self.book._event("order", at, order=order)
        return copy.deepcopy(order)

    def cancel(self, order_id, at, reason="cancelled"):
        order = copy.deepcopy(self.book.orders[order_id])
        if order["status"] in ACTIVE:
            order.update(status="CANCELLED", reason=reason)
            self.book._event("cancel", at, order=order)

    @staticmethod
    def _bar(bar):
        values = {key: float(bar[key]) for key in ("Open", "High", "Low", "Close", "Volume")}
        for key, value in values.items():
            number(key, value, inclusive=key == "Volume")
        if values["Low"] > min(values["Open"], values["Close"]) or values["High"] < max(values["Open"], values["Close"]) or values["High"] < values["Low"]:
            raise ValueError("Invalid OHLC range")
        return values

    def _liquidation(self, pos):
        a = self.assets[pos["symbol"]]
        return liquidation_price(pos["entry_price"], pos["quantity"], pos["margin"],
                                 a.maintenance_margin_rate, a.liquidation_fee_bps)

    def _protect(self, at, bars, *, intrabar):
        slip = self.book.config.execution.slippage_bps / 10000
        for identity, pos in list(self.book.positions.items()):
            if not pos["quantity"] or pos["symbol"] not in bars:
                continue
            bar = bars[pos["symbol"]]
            side = 1 if pos["quantity"] > 0 else -1
            stop, target = pos["stop"], pos["target"]
            liq = self._liquidation(pos) if pos["instrument"] == "perpetual" else None
            reason, price = None, None
            if self.book.halted:
                reason, price = "kill-switch", bar["Open"]
            elif not intrabar:
                if liq is not None and side * (bar["Open"] - liq) <= 0:
                    reason, price = "liquidation", bar["Open"]
                elif stop is not None and side * (bar["Open"] - stop) <= 0:
                    reason, price = "stop-gap", bar["Open"]
                elif target is not None and side * (bar["Open"] - target) >= 0:
                    reason, price = "target-gap", target
            else:
                adverse = bar["Low"] if side > 0 else bar["High"]
                favorable = bar["High"] if side > 0 else bar["Low"]
                stop_hit = stop is not None and side * (adverse - stop) <= 0
                liq_hit = liq is not None and side * (adverse - liq) <= 0
                # A protective stop encountered before liquidation closes first.
                if stop_hit and (not liq_hit or side * (stop - liq) > 0):
                    reason, price = "stop", stop
                elif liq_hit:
                    reason, price = "liquidation", liq
                elif target is not None and side * (favorable - target) >= 0:
                    reason, price = "target", target
            if reason:
                self.book.fill_close(identity, abs(pos["quantity"]), price * (1 - side * slip), at,
                                     reason, available_at=at + MINUTE if intrabar else at)
                # Never leave an entry remainder alive after its position exits.
                for oid, order in list(self.book.orders.items()):
                    if order["position_id"] == identity:
                        self.cancel(oid, at, "position-closed")

    def _fill_orders(self, at, bars):
        execution = self.book.config.execution
        # Include already committed slices when recovering a mid-cycle crash.
        used = {s: sum(abs(e["payload"]["quantity"]) for e in self.book.events_at(at)
                       if e["kind"] == "fill" and e["timestamp"] == timestamp(at)
                       and e["payload"].get("order") and e["payload"]["position"]["symbol"] == s) for s in bars}
        attempted = {e["payload"]["order_id"] for e in self.book.events_at(at)
                     if e["kind"] == "decision" and e["timestamp"] == timestamp(at)
                     and "order_id" in e["payload"]}
        for oid in list(self.book.orders):
            order = copy.deepcopy(self.book.orders[oid])
            if oid in attempted or order["status"] not in ACTIVE or pd.Timestamp(order["available_at"]) > at or order["last_fill_at"] == timestamp(at):
                continue
            symbol, asset = order["symbol"], self.assets[order["symbol"]]
            if order["reduce_only"]:
                pos = self.book.positions[order["position_id"]]
                if not pos["quantity"]:
                    self.cancel(oid, at, "already-flat")
                    continue
                side = -1 if pos["quantity"] > 0 else 1
            else:
                side = 1 if order["quantity"] > 0 else -1
                # Persistent latch rechecked immediately before every entry.
                if self.book.halted or self.book.kill_switch_path.exists():
                    self.cancel(oid, at, "kill-switch")
                    continue
            price = bars[symbol]["Open"] * (1 + side * execution.slippage_bps / 10000)
            if not order["reduce_only"]:
                mark = bars[symbol]["Open"]
                stop, target = order["stop"], order["target"]
                if (stop is not None and min(side * (mark - stop), side * (price - stop)) <= 0
                        or target is not None and min(side * (target - mark), side * (target - price)) <= 0):
                    self.cancel(oid, at, "protective-level-crossed")
                    continue
            units = min(order["remaining"], max(0., bars[symbol]["Volume"] * execution.participation_rate - used[symbol]))
            if order["reduce_only"]:
                units = min(units, abs(pos["quantity"]))
            else:
                units = min(units, max(0., self.book.available_margin) / (price * (1 / asset.leverage + execution.fee_bps / 10000)))
            units = math.floor((units + asset.quantity_step * 1e-9) / asset.quantity_step) * asset.quantity_step
            if units < asset.min_quantity:
                self.book._event("decision", at, order_id=oid, reason="liquidity-or-margin", filled=0.)
                continue
            if not order["reduce_only"]:
                mark = self.book.marks[symbol]
                prospective_equity = (self.book.equity - units * price * execution.fee_bps / 10000
                                      + side * units * (mark - price))
                reason = self.book.risk_reason(symbol, order["strategy"], units * mark,
                                               prospective_equity=prospective_equity)
                if reason:
                    self.book._event("decision", at, order_id=oid, reason=reason, filled=0.)
                    continue
            order["remaining"] = max(0., order["remaining"] - units)
            order["status"] = "FILLED" if order["remaining"] < asset.quantity_step * .5 else "PARTIAL"
            order["last_fill_at"] = timestamp(at)
            if order["reduce_only"]:
                self.book.fill_close(order["position_id"], units, price, at, "order", order=order)
            else:
                self.book.fill_open(order, side * units, price, at)
            used[symbol] += units

    def _publish(self, at, gates):
        self.book.export()
        self.book.reconcile(at + MINUTE, record=False)
        from bot.telemetry import write_snapshot
        write_snapshot(self.book.folder, at + MINUTE, self.book.cycle_id,
                       equity=self.book.equity, exposure=self.book.exposure(),
                       gate_states=gates or {}, data_freshness_seconds=0.,
                       state="HALTED" if self.book.halted else "RUNNING")

    def step(self, at, bars, *, funding=None, gates=None, cycle_id=None):
        """Process a completed 1m bar using durable phase checkpoints.

        A replay of an interrupted minute requires identical bars/funding/gates.
        Gate loss cancels entry remainders. Protective exits remain active.
        """
        at = pd.Timestamp(timestamp(at))
        if at != at.floor("min"):
            raise ValueError("Execution requires minute timestamps")
        if self.last_timestamp is not None:
            if at == self.last_timestamp:
                # Repair projections if the previous process died after commit.
                event = next(e for e in reversed(self.book.events) if e["kind"] == "decision"
                             and e["timestamp"] == timestamp(at) and e["payload"].get("phase") == "started")
                self.book.cycle_id = event["cycle_id"]
                self._publish(at, event["payload"]["inputs"]["gates"])
                return self.book
            if at < self.last_timestamp:
                raise ValueError("Execution timestamps must increase")
            if at != self.last_timestamp + MINUTE:
                raise ValueError("Execution minutes must be contiguous")
        bars = {symbol: self._bar(bar) for symbol, bar in bars.items()}
        if not bars or set(bars) - set(self.assets):
            raise ValueError("Missing or unknown bars")
        if gates is not None and (not isinstance(gates, dict) or any(type(v) is not bool for v in gates.values())):
            raise ValueError("Gate states must be boolean")
        funding = dict(funding or {})
        for value in funding.values():
            number("funding rate", value, -1., 1.)
        inputs = {"bars": bars, "funding": funding, "gates": gates}
        started = [e for e in self.book.events_at(at) if e["kind"] == "decision"
                   and e["payload"].get("phase") == "started" and e["timestamp"] == timestamp(at)]
        if self.book.pending_cycle is not None and not started:
            raise ValueError("Recover interrupted execution minute before advancing")
        if started:
            if started[0]["payload"]["inputs"] != inputs:
                raise ValueError("Recovery inputs differ from committed cycle")
            self.book.cycle_id = started[0]["cycle_id"]
        else:
            needed = {p["symbol"] for p in self.book.positions.values() if p["quantity"]}
            needed |= {o["symbol"] for o in self.book.orders.values() if o["status"] in ACTIVE}
            if needed - set(bars):
                raise ValueError("Missing bars for active portfolio assets")
            if at == at.floor("8h"):
                for pos in self.book.positions.values():
                    if pos["quantity"] and pos["instrument"] == "perpetual" and pos["symbol"] not in funding:
                        raise ValueError("Missing observed perpetual funding at settlement")
            self.book.cycle_id = cycle_id or str(uuid.uuid4())
            self.book._event("decision", at, phase="started", inputs=inputs)
        stages = {e["payload"].get("stage") for e in self.book.events_at(at)
                  if e["kind"] == "decision" and e["timestamp"] == timestamp(at)}

        def checkpoint(stage):
            self.book._event("decision", at, phase="checkpoint", stage=stage)

        # A newly raised kill marker is always consumed, including during replay.
        if self.book.kill_switch_path.exists() and not self.book.halted:
            self.book._event("halt", at, reason="kill-switch")
        for oid, order in list(self.book.orders.items()):
            if not order["reduce_only"] and (self.book.halted or gates is not None and not gates.get(order["strategy"], False)):
                self.cancel(oid, at, "kill-switch" if self.book.halted else "gate-off")
        if "quotes" not in stages:
            self.book._event("quotes", at, prices={s: b["Open"] for s, b in bars.items()})
            checkpoint("quotes")
        if "funding" not in stages:
            if at == at.floor("8h"):
                for identity, pos in list(self.book.positions.items()):
                    if pos["quantity"] and pos["instrument"] == "perpetual":
                        self.book.settle_funding(identity, at, funding[pos["symbol"]], bars[pos["symbol"]]["Open"])
            checkpoint("funding")
        if "open-protection" not in stages:
            self._protect(at, bars, intrabar=False)
            checkpoint("open-protection")
        if "orders" not in stages:
            self._fill_orders(at, bars)
            checkpoint("orders")
        if "intrabar-protection" not in stages or self.book.halted:
            self._protect(at, bars, intrabar=True)
            checkpoint("intrabar-protection")
        if not any(e["kind"] == "mark" and e["timestamp"] == timestamp(at + MINUTE) for e in self.book.events_at(at + MINUTE)):
            self.book.mark(at + MINUTE, {s: b["Close"] for s, b in bars.items()})
        self.book._event("decision", at, phase="completed")
        self.last_timestamp = at
        self._publish(at, gates)
        return self.book


def simulate_portfolio(frames, intents, folder, *, config, funding=None, correlations=None, kill_switch_path=None):
    """Replay aligned 1m OHLCV frames and explicit orders on shared capital.

    intents: iterable of submit kwargs including at/order_id/symbol/strategy/
    quantity. Decision timestamps are the completed-bar decision instant; fills
    start one minute later. Open positions remain marked, never silently closed.
    funding: {symbol: aware-indexed Series of actual settlement rates}.
    """
    with portfolio_lock(folder):
        return _simulate_portfolio(frames, intents, folder, config=config, funding=funding,
                                   correlations=correlations, kill_switch_path=kill_switch_path)


def _simulate_portfolio(frames, intents, folder, *, config, funding, correlations, kill_switch_path):
    if not frames:
        raise ValueError("At least one asset frame is required")
    index = next(iter(frames.values())).index
    if not isinstance(index, pd.DatetimeIndex) or index.tz is None or not len(index) or not index.is_unique or not index.is_monotonic_increasing:
        raise ValueError("Unique increasing timezone-aware minute index required")
    if len(index) > 1 and not (index.to_series().diff().dropna() == MINUTE).all():
        raise ValueError("Contiguous 1m bars required")
    if any(not frame.index.equals(index) for frame in frames.values()):
        raise ValueError("Portfolio assets require aligned execution bars")
    book = Portfolio(folder, config, correlations=correlations, kill_switch_path=kill_switch_path)
    engine = MarginEngine(book)
    orders = {}
    for intent in intents:
        intent = dict(intent)
        stamp = pd.Timestamp(timestamp(intent["at"]))
        if stamp not in index:
            raise ValueError("Intent timestamp is outside execution coverage")
        orders.setdefault(stamp, []).append(intent)
    for at in index:
        if engine.last_timestamp is not None and at < engine.last_timestamp:
            continue
        for intent in orders.get(at, []):
            engine.submit(**intent)
        rates = {s: float(series.loc[at]) for s, series in (funding or {}).items() if at in series.index}
        engine.step(at, {s: frame.loc[at] for s, frame in frames.items()}, funding=rates)
    return book
