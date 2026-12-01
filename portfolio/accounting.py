"""One collateral ledger for concurrent spot/perpetual strategy positions.

Linear quote-settled perpetuals use isolated initial margin. Spot reserves its
full acquisition cost. Balance includes realized P&L, fees and funding; equity
adds unrealized P&L. No independent-account curves are summed as a portfolio.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
from pathlib import Path
import uuid

import pandas as pd

from config.schema import Config, number
from .io import atomic_csv, atomic_json

TRADE_FIELDS = ["Symbol", "Interval", "Scenario", "Strategy", "exit", "available_at", "pnl", "reason"]


def timestamp(value):
    stamp = pd.Timestamp(value)
    if pd.isna(stamp) or stamp.tzinfo is None:
        raise ValueError("Timezone-aware timestamp required")
    return stamp.tz_convert("UTC").isoformat()


def liquidation_price(entry, quantity, margin, maintenance_rate=.005, liquidation_fee_bps=50.):
    """Solve margin + q*(mark-entry) = abs(q)*mark*(maintenance+fee).

    No venue tier, inverse contract or cross-margin assumptions are implied.
    Funding changes the isolated margin and therefore this trigger.
    """
    number("entry", entry, inclusive=False)
    number("quantity magnitude", abs(quantity), inclusive=False)
    number("margin", margin, -float("inf"))
    number("maintenance_rate", maintenance_rate, 0., 1.)
    number("liquidation_fee_bps", liquidation_fee_bps, 0., 10000.)
    rate = maintenance_rate + liquidation_fee_bps / 10000
    if rate >= 1:
        raise ValueError("maintenance and liquidation fee must total less than 1")
    side = 1 if quantity > 0 else -1
    return max(0., (entry - side * margin / abs(quantity)) / (1 - side * rate))


class Portfolio:
    """Single-writer event-sourced portfolio. Journal is authoritative.

    Every event is fsynced before applying it. Hash/sequence/schema checks reject
    corruption (including a torn trailing line); never silently reset capital.
    Reopen with the same config to recover fills, orders and projections once.
    """

    def __init__(self, folder, config=None, *, kill_switch_path=None, correlations=None):
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.path = self.folder / "orders.jsonl"
        self.kill_switch_path = Path(kill_switch_path) if kill_switch_path is not None else self.folder / "kill_switch"
        self.config = config or Config()
        self.correlations = self._correlations(correlations or {})
        self.positions, self.orders, self.marks = {}, {}, {}
        self.trades, self.curve, self.position_curve = [], [], []
        self.funding_ids, self.events = set(), []
        self._events_by_time = {}
        self.pending_cycle = None
        self._write_failed = False
        self.halted = False
        self.cash = self.config.risk.initial_equity
        self.cycle_id = str(uuid.uuid4())
        self._digest = ""
        if self.path.exists():
            raw = self.path.read_bytes()
            if not raw or not raw.endswith(b"\n"):
                raise ValueError("Incomplete order journal; manual recovery required")
            for line in raw.splitlines():
                event = json.loads(line)
                digest = event.pop("digest")
                if digest != self._hash(event) or event["previous"] != self._digest or event["seq"] != len(self.events):
                    raise ValueError("Corrupt order journal chain")
                if event["version"] != 1:
                    raise ValueError("Unsupported order journal version")
                self._apply(event)
                event["digest"] = digest
                self._remember(event)
                self._digest = digest
            if config is not None and self.config.to_mapping() != config.to_mapping():
                raise ValueError("Restart config differs from committed config")
            if correlations is not None and self.correlations != self._correlations(correlations):
                raise ValueError("Restart correlations differ from committed correlations")
        else:
            self._event("created", pd.Timestamp.now(tz="UTC"), config=self.config.to_mapping(),
                        correlations=self.correlations)
        if self.curve:
            self.export()
            self.reconcile(self.curve[-1]["timestamp"], record=False)

    @staticmethod
    def _correlations(values):
        result = {}
        for pair, value in values.items():
            parts = pair.split("|") if isinstance(pair, str) else list(pair)
            if len(parts) != 2 or any(not isinstance(p, str) or not p or "|" in p for p in parts):
                raise ValueError("Correlation keys require two asset symbols")
            number("correlation", value, -1., 1.)
            key = "|".join(sorted(parts))
            if key in result and result[key] != value:
                raise ValueError("Conflicting symmetric correlations")
            result[key] = value
        return result

    @staticmethod
    def _hash(event):
        return hashlib.sha256(json.dumps(event, sort_keys=True, allow_nan=False).encode()).hexdigest()

    def events_at(self, at):
        return self._events_by_time.get(timestamp(at), [])

    def _remember(self, event):
        self.events.append(event)
        self._events_by_time.setdefault(event["timestamp"], []).append(event)

    def _event(self, kind, at, **payload):
        if self._write_failed:
            raise RuntimeError("Uncertain journal write; reopen portfolio before continuing")
        event = {"version": 1, "seq": len(self.events), "previous": self._digest,
                 "cycle_id": self.cycle_id, "timestamp": timestamp(at), "kind": kind, "payload": copy.deepcopy(payload)}
        digest = self._hash(event)
        event["digest"] = digest
        try:
            with self.path.open("a") as stream:
                stream.write(json.dumps(event, sort_keys=True, allow_nan=False) + "\n")
                stream.flush()
                os.fsync(stream.fileno())
        except OSError:
            self._write_failed = True
            raise
        self._apply(event)
        self._remember(event)
        self._digest = digest
        return event

    def _apply(self, event):
        kind, p = event["kind"], event["payload"]
        if kind == "created":
            self.config = Config.from_mapping(p["config"])
            self.correlations = p["correlations"]
            self.cash = self.config.risk.initial_equity
        elif kind == "basis-bundle":
            for fill in p["fills"]:
                self._apply({"kind": "fill", "payload": fill})
            if p.get("trade"):
                self.trades.append(copy.deepcopy(p["trade"]))
        elif kind in ("order", "cancel"):
            self.orders[p["order"]["id"]] = copy.deepcopy(p["order"])
        elif kind == "fill":
            self.cash += p["cash_delta"]
            pos = p["position"]
            self.positions[pos["id"]] = copy.deepcopy(pos)
            self.marks.setdefault(pos["symbol"], p["price"])
            if p.get("order"):
                self.orders[p["order"]["id"]] = copy.deepcopy(p["order"])
            if p.get("trade"):
                self.trades.append(copy.deepcopy(p["trade"]))
        elif kind == "funding":
            self.cash += p["payment"]
            pos = self.positions[p["position_id"]]
            pos["margin"] += p["payment"]
            pos["funding_remaining"] += p["payment"]
            pos["funding_total"] += p["payment"]
            self.funding_ids.add(p["id"])
        elif kind == "quotes":
            self.marks.update(p["prices"])
        elif kind == "mark":
            self.marks.update(p["prices"])
            self.curve.append({"timestamp": event["timestamp"], "equity": self.equity})
            for pos in self.positions.values():
                self.position_curve.append({"timestamp": event["timestamp"], "position_id": pos["id"],
                                            "equity": pos["capital_allocated"] + self.position_pnl(pos)})
        elif kind == "halt":
            self.halted = True
        elif kind == "decision":
            if p.get("phase") == "started":
                self.pending_cycle = event["timestamp"]
            elif p.get("phase") == "completed":
                self.pending_cycle = None
        elif kind not in ("rejected", "reconcile"):
            raise ValueError(f"Unknown order journal event: {kind}")

    def position_pnl(self, pos):
        return (pos["realized_net"] + pos["funding_remaining"] - pos["fee_remaining"]
                + pos["quantity"] * (self.marks.get(pos["symbol"], pos["entry_price"]) - pos["entry_price"]))

    @property
    def equity(self):
        return self.cash + sum(p["quantity"] * (self.marks.get(p["symbol"], p["entry_price"]) - p["entry_price"])
                               for p in self.positions.values())

    @property
    def available_margin(self):
        return self.cash - sum(max(0., p["margin"]) for p in self.positions.values() if p["quantity"])

    def exposure(self):
        by_asset, by_strategy = {}, {}
        assets = {a.symbol: a.risk_asset or a.symbol for a in self.config.assets}
        for p in self.positions.values():
            value = abs(p["quantity"]) * self.marks.get(p["symbol"], p["entry_price"])
            asset = assets[p["symbol"]]
            by_asset[asset] = by_asset.get(asset, 0.) + value
            by_strategy[p["strategy"]] = by_strategy.get(p["strategy"], 0.) + value
        return {"gross": sum(by_asset.values()), "by_asset": by_asset, "by_strategy": by_strategy}

    def risk_reason(self, symbol, strategy, notional, *, prospective_equity=None):
        if self.halted or self.kill_switch_path.exists():
            return "kill-switch"
        equity = self.equity if prospective_equity is None else prospective_equity
        if equity <= 0:
            return "insolvent"
        risk, e = self.config.risk, self.exposure()
        asset = next(a for a in self.config.assets if a.symbol == symbol)
        symbol = asset.risk_asset or asset.symbol
        if e["gross"] + notional > risk.max_gross_exposure * equity + 1e-8:
            return "gross-cap"
        if e["by_asset"].get(symbol, 0) + notional > risk.max_asset_exposure * equity + 1e-8:
            return "asset-cap"
        if e["by_strategy"].get(strategy, 0) + notional > risk.max_strategy_exposure * equity + 1e-8:
            return "strategy-cap"
        # Conservative absolute-correlation connected components: negative
        # correlation and offsetting strategy positions do not manufacture room.
        assets = set(e["by_asset"]) | {symbol}
        group = {symbol}
        while True:
            added = {b for b in assets if any(b == a or abs(self.correlations.get("|".join(sorted((a, b))),
                                         risk.unknown_correlation)) >= risk.correlation_threshold for a in group)}
            if added <= group:
                break
            group |= added
        if sum(e["by_asset"].get(a, 0.) for a in group) + notional > risk.max_correlated_exposure * equity + 1e-8:
            return "correlation-cap"
        return None

    def mark(self, at, prices):
        for key, value in prices.items():
            number(f"mark {key}", value, inclusive=False)
        self._event("mark", at, prices=dict(prices))

    def fill_open(self, order, quantity, price, at):
        """Apply one validated execution slice, atomically with order progress."""
        asset = next(a for a in self.config.assets if a.symbol == order["symbol"])
        fee = abs(quantity) * price * self.config.execution.fee_bps / 10000
        margin = abs(quantity) * price / asset.leverage
        old = self.positions.get(order["position_id"])
        pos = copy.deepcopy(old) if old else {
            "id": order["position_id"], "symbol": order["symbol"], "strategy": order["strategy"],
            "instrument": asset.instrument, "entry": timestamp(at), "entry_price": price,
            "quantity": 0., "margin": 0., "fee_remaining": 0., "funding_remaining": 0.,
            "fees_total": 0., "funding_total": 0., "gross_realized": 0., "realized_net": 0.,
            "opened_quantity": 0., "closed_quantity": 0., "capital_allocated": 0., "stop": order.get("stop"), "target": order.get("target")}
        units = abs(pos["quantity"]) + abs(quantity)
        pos["entry_price"] = (abs(pos["quantity"]) * pos["entry_price"] + abs(quantity) * price) / units
        pos["quantity"] += quantity
        pos["opened_quantity"] += abs(quantity)
        pos["margin"] += margin
        pos["capital_allocated"] += margin
        pos["fee_remaining"] += fee
        pos["fees_total"] += fee
        self._event("fill", at, action="open", position=pos, order=order, price=price,
                    quantity=quantity, fee=fee, cash_delta=-fee)

    def fill_close(self, position_id, units, price, at, reason, *, order=None, available_at=None):
        pos = copy.deepcopy(self.positions[position_id])
        if not 0 < units <= abs(pos["quantity"]) + 1e-10:
            raise ValueError("Invalid close quantity")
        units = min(units, abs(pos["quantity"]))
        fraction = units / abs(pos["quantity"])
        side = 1 if pos["quantity"] > 0 else -1
        asset = next(a for a in self.config.assets if a.symbol == pos["symbol"])
        fee = units * price * (self.config.execution.fee_bps + (asset.liquidation_fee_bps if reason == "liquidation" else 0)) / 10000
        gross = side * units * (price - pos["entry_price"])
        pnl = gross - fee - fraction * pos["fee_remaining"] + fraction * pos["funding_remaining"]
        pos["quantity"] *= 1 - fraction
        pos["margin"] *= 1 - fraction
        pos["fee_remaining"] *= 1 - fraction
        pos["funding_remaining"] *= 1 - fraction
        pos["fees_total"] += fee
        pos["gross_realized"] += gross
        pos["realized_net"] += pnl
        pos["closed_quantity"] += units
        trade = {"Symbol": pos["symbol"], "Interval": self.config.execution.interval,
                 "Scenario": self.config.execution.scenario, "Strategy": pos["strategy"],
                 "exit": timestamp(at), "available_at": timestamp(available_at or at), "pnl": pnl, "reason": reason,
                 "position_id": position_id, "quantity": units, "price": price}
        if pd.Timestamp(trade["available_at"]) < pd.Timestamp(trade["exit"]):
            raise ValueError("Exit availability precedes exit")
        self._event("fill", at, action="close", position=pos, order=order, price=price,
                    quantity=-side * units, fee=fee, cash_delta=gross - fee, trade=trade)

    def open_basis(self, at, spot, perp, *, strategy="21", gross_cap=.03,
                   spot_symbol="BTC:spot", perp_symbol="BTC:perpetual",
                   fee_bps=(10., 2.), slippage_bps=1.):
        """Atomic conditional maker bundle; equal units, joint gross/correlation caps."""
        self._basis_prices(spot, perp, fee_bps, slippage_bps)
        number("gross cap", gross_cap, 0., .03, inclusive=False)
        assets = {a.symbol: a for a in self.config.assets}
        if (assets[spot_symbol].instrument != "spot" or assets[perp_symbol].instrument != "perpetual"
                or (assets[spot_symbol].risk_asset or spot_symbol) != (assets[perp_symbol].risk_asset or perp_symbol)):
            raise ValueError("Basis aliases must share risk_asset")
        if any(p["strategy"] == strategy and p["quantity"] for p in self.positions.values()):
            return "already-open"
        prices = (spot * (1 + slippage_bps / 10000), perp * (1 - slippage_bps / 10000))
        unit_fee = sum(price * fee / 10000 for price, fee in zip(prices, fee_bps))
        units = self.equity * gross_cap / (sum(prices) + unit_fee)
        for symbol in (spot_symbol, perp_symbol):
            reason = self.risk_reason(symbol, strategy, units * sum(prices),
                                      prospective_equity=self.equity - units * unit_fee)
            if reason:
                return reason
        margin = units * sum(price / assets[symbol].leverage for symbol, price in
                             zip((spot_symbol, perp_symbol), prices))
        if margin + units * unit_fee > self.available_margin:
            return "margin"
        fills = []
        for symbol, side, price, fee in zip((spot_symbol, perp_symbol), (1, -1), prices, fee_bps):
            charge = units * price * fee / 10000
            allocated = units * price / assets[symbol].leverage
            pos = {"id": f"{strategy}:{timestamp(at)}:{symbol}", "bundle": f"{strategy}:{timestamp(at)}",
                   "symbol": symbol, "strategy": strategy, "instrument": assets[symbol].instrument,
                   "entry": timestamp(at), "entry_price": price, "quantity": side * units,
                   "margin": allocated, "capital_allocated": allocated, "fee_remaining": charge,
                   "funding_remaining": 0., "fees_total": charge, "funding_total": 0.,
                   "gross_realized": 0., "realized_net": 0., "opened_quantity": units,
                   "closed_quantity": 0., "stop": None, "target": None}
            fills.append(dict(position=pos, price=price, cash_delta=-charge))
        self._event("basis-bundle", at, fills=fills)
        return None

    @staticmethod
    def _basis_prices(spot, perp, fees, slip):
        for value in (spot, perp):
            number("basis price", value, inclusive=False)
        number("slippage", slip, 0., 10000.)
        if len(fees) != 2:
            raise ValueError("Two leg fees required")
        for fee in fees:
            number("maker fee", fee, 0., 10000.)

    def close_basis(self, at, spot, perp, reason, *, strategy="21",
                    fee_bps=(10., 2.), slippage_bps=1.):
        """Close both legs in one durable event; health counts one hedge trade."""
        self._basis_prices(spot, perp, fee_bps, slippage_bps)
        legs = [copy.deepcopy(p) for p in self.positions.values()
                if p["strategy"] == strategy and p["quantity"]]
        if (len(legs) != 2 or {p["instrument"] for p in legs} != {"spot", "perpetual"}
                or sum(p["quantity"] for p in legs) != 0
                or any((p["quantity"] > 0) != (p["instrument"] == "spot") for p in legs)):
            raise ValueError("Unhealthy basis legs; cannot invent a hedge")
        fills, net = [], 0.
        for pos in legs:
            is_spot = pos["instrument"] == "spot"
            side = 1 if is_spot else -1
            price = (spot if is_spot else perp) * (1 - side * slippage_bps / 10000)
            fee = abs(pos["quantity"]) * price * fee_bps[0 if is_spot else 1] / 10000
            gross = pos["quantity"] * (price - pos["entry_price"])
            pnl = gross - fee - pos["fee_remaining"] + pos["funding_remaining"]
            net += pnl
            pos["closed_quantity"] += abs(pos["quantity"])
            pos.update(quantity=0., margin=0., fee_remaining=0., funding_remaining=0.)
            pos["fees_total"] += fee
            pos["gross_realized"] += gross
            pos["realized_net"] += pnl
            fills.append(dict(position=pos, price=price, cash_delta=gross - fee))
        trade = {"Symbol": "BTC", "Interval": "1h", "Scenario": self.config.execution.scenario,
                 "Strategy": strategy, "exit": timestamp(at), "available_at": timestamp(at),
                 "pnl": net, "reason": reason}
        self._event("basis-bundle", at, fills=fills, trade=trade)
        return trade

    def settle_funding(self, position_id, at, rate, mark):
        pos = self.positions[position_id]
        stamp = pd.Timestamp(timestamp(at))
        if not pos.get("bundle") and stamp != stamp.floor("8h"):
            raise ValueError("Funding requires a UTC 8h boundary")
        number("funding rate", rate, -1., 1.)
        number("funding mark", mark, inclusive=False)
        if pos["instrument"] != "perpetual" or not pos["quantity"] or stamp <= pd.Timestamp(pos["entry"]):
            return
        identity = f"{position_id}:{timestamp(at)}"
        if identity in self.funding_ids:
            return
        self._event("funding", at, id=identity, position_id=position_id,
                    rate=rate, mark=mark, payment=-pos["quantity"] * mark * rate)

    def reconcile(self, at, *, record=True):
        rows = []
        for p in self.positions.values():
            rows.append({"position_id": p["id"], "quantity": p["quantity"],
                         "quantity_error": p["opened_quantity"] - p["closed_quantity"] - abs(p["quantity"]),
                         "pnl_error": p["gross_realized"] - p["fees_total"] + p["funding_total"]
                                      + p["quantity"] * (self.marks.get(p["symbol"], p["entry_price"]) - p["entry_price"])
                                      - self.position_pnl(p), "net_pnl": self.position_pnl(p)})
        residual = self.equity - self.config.risk.initial_equity - sum(r["net_pnl"] for r in rows)
        result = {"timestamp": timestamp(at), "positions": rows, "portfolio_error": residual,
                  "ok": abs(residual) < 1e-7 and all(abs(r["quantity_error"]) < 1e-7 and abs(r["pnl_error"]) < 1e-7 for r in rows)}
        if record:
            self._event("reconcile", at, report=result)
        atomic_json(self.folder / "reconcile.json", result)
        return result

    def export(self):
        atomic_csv(self.folder / "portfolio_equity.csv", ["timestamp", "equity"], self.curve)
        atomic_csv(self.folder / "executed_trades.csv", TRADE_FIELDS, self.trades)
        atomic_csv(self.folder / "position_equity.csv", ["timestamp", "position_id", "equity"], self.position_curve)
