"""Public REST, completed-candle basis PAPER execution (no live orders).

Degraded mode: fapi DNS/HTTP failure, missing pairs or invalid candles skips
basis evaluation and all fills; retains existing legs and reports health.
Never substitute spot for perp, estimate funding, or pretend a leg was closed.
Maker fills are conditional full-fill paper assumptions, with adverse 1 bp
slippage per leg. Shadow is always observed; routed paper defaults disabled.
"""
from __future__ import annotations
import importlib
import math
import pandas as pd
import requests

from backtest.health import daily_health
from config.schema import AssetConfig, Config
from data.fetch_data import COLS, validate
from portfolio.accounting import Portfolio

PLUGIN = importlib.import_module("strategies.21_spot_perp_basis_harvest")
HOUR = pd.Timedelta(hours=1)


def utc(value):
    stamp = pd.Timestamp(value)
    if stamp.tzinfo is None or pd.isna(stamp):
        raise ValueError("Basis timestamps require timezone")
    return stamp.tz_convert("UTC")


class BasisPublic:
    def __init__(self, http=None):
        self.http = http or requests.Session()

    def close(self):
        self.http.close()

    def get(self, path, params, *, perp):
        host = "https://fapi.binance.com" if perp else "https://data-api.binance.vision"
        response = self.http.get(host + path, params=params, timeout=10)
        response.raise_for_status()
        rows = response.json()
        if not isinstance(rows, list):
            raise ValueError("Invalid public basis response")
        return rows

    def candles(self, interval, now, *, perp):
        duration = HOUR if interval == "1h" else pd.Timedelta(minutes=1)
        end = utc(now).floor("h" if interval == "1h" else "min")
        start = end - 2 * duration
        rows = self.get("/fapi/v1/klines" if perp else "/api/v3/klines",
                        dict(symbol="BTCUSDT", interval=interval, startTime=start.value // 1000000,
                             endTime=end.value // 1000000 - 1, limit=3), perp=perp)
        if any(int(r[6]) != int(r[0]) + duration.value // 1000000 - 1 for r in rows):
            raise ValueError("Unfinished/invalid basis candle")
        frame = pd.DataFrame([r[1:6] for r in rows], columns=COLS,
                             index=pd.to_datetime([r[0] for r in rows], unit="ms", utc=True)).astype(float)
        return validate(frame, start, end, int(duration.total_seconds() / 60))

    def funding(self, start, end):
        cursor, finish = utc(start).value // 1000000, utc(end).value // 1000000
        records = []
        while cursor <= finish:
            page = self.get("/fapi/v1/fundingRate", dict(symbol="BTCUSDT", startTime=int(cursor),
                            endTime=int(finish), limit=1000), perp=True)
            if not page:
                break
            for row in page:
                stamp = int(row["fundingTime"])
                rate, mark = float(row["fundingRate"]), float(row["markPrice"])
                if not cursor <= stamp <= finish or not math.isfinite(rate) or abs(rate) > 1 or not math.isfinite(mark) or mark <= 0:
                    raise ValueError("Invalid basis settlement")
                records.append(dict(time=pd.to_datetime(stamp, unit="ms", utc=True), rate=rate, mark=mark))
            cursor = int(page[-1]["fundingTime"]) + 1
            if len(page) < 1000:
                break
        return records

    def snapshot(self, now, funding_start):
        spot, perp = (self.candles("1h", now, perp=p) for p in (False, True))
        spot_min, perp_min = (self.candles("1m", now, perp=p) for p in (False, True))
        stamp = spot_min.index[-1]
        if not spot.index.equals(perp.index) or not spot_min.index.equals(perp_min.index):
            raise ValueError("Unsynchronized basis legs")
        funding = self.funding(funding_start, stamp)
        return spot, perp, stamp, float(spot_min.Open.iloc[-1]), float(perp_min.Open.iloc[-1]), funding


class BasisRunner:
    """Two separate portfolio journals: prospective shadow and gated paper.

    Portfolio can be injected to share collateral and correlation limits with
    additional execution sleeves. Legacy directional research accounts are
    never counted as this portfolio's collateral or health evidence.
    """
    def __init__(self, folder, *, client=None, shadow_only=True, kill_switch_path=None,
                 portfolio=None, shadow_portfolio=None):
        config = Config(assets=(AssetConfig("BTC:spot", risk_asset="BTC"),
                                AssetConfig("BTC:perpetual", "perpetual", risk_asset="BTC")))
        self.client = client or BasisPublic()
        self.shadow_only = shadow_only
        self.portfolios = {
            "shadow": shadow_portfolio or Portfolio(folder / "basis_shadow", config, kill_switch_path=kill_switch_path),
            "paper": portfolio or Portfolio(folder / "basis_paper", config, kill_switch_path=kill_switch_path)}
        self.telemetry = {"status": "warming-up", "basis_bps": None, "leg_health": "unknown"}

    def gate(self, at):
        shadow = self.portfolios["shadow"]
        day = utc(at).normalize()
        journal = self.portfolios["paper"]
        saved = [e["payload"]["basis_gate"] for e in journal.events_at(day)
                 if e["kind"] == "decision" and "basis_gate" in e["payload"]]
        if saved:
            return saved[-1]
        records = [t for t in shadow.trades if t["Strategy"] == "21"]
        result = daily_health(records, day - pd.Timedelta(days=90), day + pd.Timedelta(days=1),
                              PLUGIN.PARAMETERS["min_trades_90d"]).loc[day]
        pf = float(result.profit_factor_90d)
        gate = {"healthy": bool(result.healthy), "reason": result.reason,
                "trade_count_90d": int(result.trade_count_90d),
                "profit_factor_90d": pf if math.isfinite(pf) else ("inf" if pf > 0 else None)}
        journal._event("decision", day, basis_gate=gate)
        return gate

    def cycle(self, now, *, running, kill_switch=False):
        now = utc(now)
        try:
            opens = [utc(p["entry"]) for book in self.portfolios.values()
                     for p in book.positions.values() if p["strategy"] == "21" and p["quantity"]]
            spot, perp, stamp, spot_open, perp_open, funding = self.client.snapshot(now, min(opens) if opens else now - HOUR * 8)
            stamp = utc(stamp)
            if stamp + pd.Timedelta(minutes=1) > now or now - stamp > pd.Timedelta(minutes=3):
                raise ValueError("Stale/unfinished basis execution candle")
            completed = spot.loc[spot.index + HOUR <= stamp]
            signal = PLUGIN.build_signal(completed, perpetual=perp, health=True, frequency=True)
            if signal.empty or stamp - (signal.index[-1] + HOUR) >= HOUR:
                raise ValueError("Missing fresh synchronized basis decision")
            intent = signal.iloc[-1]
            gate = self.gate(stamp)
            self.telemetry = {"status": "ok", "basis_bps": float(intent.basis_bps),
                              "leg_health": "paired", "gate": gate, "shadow_only": self.shadow_only,
                              "execution_model": "conditional-maker-full-fill"}
            if not math.isfinite(self.telemetry["basis_bps"]):
                raise ValueError("Missing basis pair")
            for lane, book in self.portfolios.items():
                if any(e["kind"] == "decision" and e["payload"].get("basis_processed") for e in book.events_at(stamp)):
                    continue
                # Recover atomic fills after a crash before cursor persistence.
                acted = any(e["kind"] == "basis-bundle" for e in book.events_at(stamp))
                legs = [p for p in book.positions.values() if p["strategy"] == "21" and p["quantity"]]
                if legs and (len(legs) != 2 or sum(p["quantity"] for p in legs) != 0):
                    self.telemetry.update(status="degraded", leg_health="unpaired")
                    return self.telemetry
                for row in funding:
                    for pos in legs:
                        if utc(pos["entry"]) < utc(row["time"]) <= stamp:
                            book.settle_funding(pos["id"], row["time"], row["rate"], row["mark"])
                bootstrapped = any(e["kind"] == "decision" and e["payload"].get("basis_processed") for e in book.events)
                if not acted and legs:
                    reason = ("kill-switch" if kill_switch or book.kill_switch_path.exists() or book.halted else
                              "health-off" if lane == "paper" and (not gate["healthy"] or self.shadow_only) else
                              "time-exit" if stamp >= utc(legs[0]["entry"]) + pd.Timedelta(days=30) else
                              "basis-converged" if bool(intent.close_long) else None)
                    if reason:
                        costs = PLUGIN.COSTS["base"]
                        book.close_basis(stamp, spot_open, perp_open, reason,
                                         fee_bps=(costs.spot_maker_fee_bps, costs.perp_maker_fee_bps))
                elif (not acted and bootstrapped and running and not kill_switch and not legs
                      and (lane == "shadow" or gate["healthy"] and not self.shadow_only)
                      and stamp == signal.index[-1] + HOUR and int(intent.signal)):
                    costs = PLUGIN.COSTS["base"]
                    rejection = book.open_basis(stamp, spot_open, perp_open,
                        gross_cap=PLUGIN.PARAMETERS["gross_cap"],
                        fee_bps=(costs.spot_maker_fee_bps, costs.perp_maker_fee_bps))
                    if rejection:
                        self.telemetry[lane + "_entry_block"] = rejection
                book.mark(stamp, {"BTC:spot": spot_open, "BTC:perpetual": perp_open})
                if not book.reconcile(stamp)["ok"]:
                    book._event("halt", stamp, reason="basis-reconciliation")
                    raise ValueError("Basis reconciliation failure")
                book._event("decision", stamp, basis_processed=True)
                book.export()
            self.telemetry["portfolios"] = {
                lane: {"equity": book.equity, "exposure": book.exposure(),
                       "open_legs": [{"symbol": p["symbol"], "quantity": p["quantity"],
                                      "funding_total": p["funding_total"], "fees_total": p["fees_total"]}
                                     for p in book.positions.values() if p["quantity"]]}
                for lane, book in self.portfolios.items()}
            return self.telemetry
        except (requests.RequestException, RuntimeError, ValueError, KeyError, IndexError, TypeError, OSError) as exc:
            self.telemetry = {"status": "degraded; basis evaluation skipped", "basis_bps": None,
                              "leg_health": "unknown; retained", "reason": str(exc),
                              "shadow_only": self.shadow_only}
            return self.telemetry
