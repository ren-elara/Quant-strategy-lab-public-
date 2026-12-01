"""Task22 isolated linear USDT margin, with SPOT-FIRST routing.

MMR .005 is a conservative UNVERIFIED low-tier assumption as of 2026-11-27.
Official attempts failed DNS; see research/leverage_sources/verification_attempts.json.
https://www.binance.com/en/futures/trading-rules/perpetual/leverage-margin
https://developers.binance.com/docs/derivatives/usds-margined-futures/account/rest-api/Notional-and-Leverage-Brackets
No maintenance deduction, auto top-up, insurance-fund or live fill claims.
Leverage reduces collateral, never price risk, full-notional fees or funding.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import math

import numpy as np
import pandas as pd

from portfolio.small_account import (Feasibility, SmallAccountModel, VenueRules,
    STRATEGY_CAPS, positive, quantize_step, scenario_model, _utc)

TIERS = (3, 5, 10)
MMR = .005
MMR_SOURCE_DATE = "2026-11-27"
MMR_STATUS = "UNVERIFIED conservative 0.5% assumption; official DNS failure"
CONDITIONAL_PERP = VenueRules("perpetual", "BTCUSDT", 5., .00001, .00001, .01)
CONSERVATIVE_PERP = VenueRules("perpetual", "BTCUSDT", 100., .001, .001, .01)


@dataclass
class IsolatedPosition:
    entry: float
    quantity: float  # signed BTC
    leverage: float
    mmr: float = MMR
    funding_net: float = 0.

    def __post_init__(self):
        if (not positive(self.entry) or not math.isfinite(self.quantity) or not self.quantity
                or not positive(self.leverage) or self.leverage < 1
                or not math.isfinite(self.mmr) or not 0 <= self.mmr < 1/self.leverage
                or not math.isfinite(self.funding_net)):
            raise ValueError("Invalid isolated position")

    @property
    def notional(self):
        return abs(self.quantity)*self.entry

    @property
    def margin(self):
        return self.notional/self.leverage

    @property
    def collateral(self):
        return self.margin + self.funding_net

    @property
    def liquidation_price(self):
        # collateral + q*(mark-entry) = abs(q)*mark*MMR
        direction = math.copysign(1, self.quantity)
        return max(0., (self.entry-direction*self.collateral/abs(self.quantity)) /
                   (1-direction*self.mmr))

    @property
    def liquidation_distance(self):
        direction = math.copysign(1, self.quantity)
        return max(0., direction*(self.entry-self.liquidation_price)/self.entry)

    def stop_safe(self, stop_fraction, safety=.5):
        return (math.isfinite(stop_fraction) and 0 < stop_fraction and
                stop_fraction < safety*(1/self.leverage-self.mmr) and
                stop_fraction < safety*self.liquidation_distance)

    def settle(self, mark, rate):
        if not positive(mark) or not math.isfinite(rate):
            raise ValueError("Invalid settled funding")
        amount = -self.quantity*mark*rate
        self.funding_net += amount
        return amount

    def liquidates(self, mark):
        return self.collateral + self.quantity*(mark-self.entry) <= abs(self.quantity)*mark*self.mmr


@dataclass(frozen=True)
class LeverageBridgeModel(SmallAccountModel):
    rules: VenueRules | None = CONDITIONAL_PERP
    leverage: float = 3.
    maintenance_margin_rate: float = MMR
    safety_factor: float = .5
    # Adverse funding allowance for entry safety, not a forecast credit.
    funding_reserve_fraction: float = .001
    isolated_margin: bool = True

    def __post_init__(self):
        super().__post_init__()
        if (self.leverage not in TIERS or self.safety_factor != .5 or
                not math.isfinite(self.maintenance_margin_rate) or
                not 0 <= self.maintenance_margin_rate < 1/self.leverage or
                not math.isfinite(self.funding_reserve_fraction) or self.funding_reserve_fraction < 0 or
                not self.isolated_margin or self.rules is None or self.rules.venue != "perpetual"):
            raise ValueError("Invalid frozen leverage/MMR/safety/venue")

    def size(self, equity, price, stop_distance, *, direction=1, at=None,
             available_cash=None, research=False):
        if not all(positive(v) for v in (equity, price, stop_distance)) or direction not in (-1, 1):
            return Feasibility(False, "invalid-account-or-risk")
        if not research:
            return Feasibility(False, "unverified-perpetual-rules-fees-mmr")
        p = IsolatedPosition(price, direction, self.leverage, self.maintenance_margin_rate,
                             -price*self.funding_reserve_fraction)
        ratio = self.round_trip_fraction*price/stop_distance
        info = dict(cost_position_pct=100*self.round_trip_fraction, cost_stop_risk_pct=100*ratio)
        if not p.stop_safe(stop_distance/price, self.safety_factor):
            return Feasibility(False, "stop-liquidation-safety", **info)
        if ratio > self.max_cost_fraction+1e-12:
            return Feasibility(False, "cost-stop-risk-ceiling", **info)
        cash = equity if available_cash is None else available_cash
        if not math.isfinite(cash) or cash < 0:
            return Feasibility(False, "invalid-cash")
        units = min(equity*self.risk_fraction/stop_distance,
                    equity*self.notional_cap/price,  # sleeve is NOT multiplied by leverage
                    min(cash, equity*(1-self.reserve_fraction)) /
                    (price*(1/self.leverage+self.maker_fee_bps/10000+self.funding_reserve_fraction)),
                    self.rules.max_quantity, self.rules.max_notional/price)
        units = quantize_step(units, self.rules.quantity_step)
        n = units*price
        if units < self.rules.min_quantity or n+1e-10 < self.rules.min_notional:
            return Feasibility(False, "minimum-order-exceeds-risk-or-cap", **info)
        # Reduce-only closes retain lot requirements; opening minimum notional
        # is deliberately enforced conservatively as in frozen Task20 policy.
        stop_fill = (price-direction*stop_distance)*(1-direction*self.exit_slippage_bps/10000)
        if not self.exit_valid(units, stop_fill):
            return Feasibility(False, "minimum-exit-dust-at-stop", **info)
        return Feasibility(True, "conditional-perpetual-research", units, n,
                           n*self.round_trip_fraction, **info)


def bridge_model(strategy, scenario, leverage):
    spot = scenario_model(strategy, scenario)
    return LeverageBridgeModel(leverage=leverage, notional_cap=spot.notional_cap,
        maker_fee_bps=spot.maker_fee_bps, exit_fee_bps=spot.exit_fee_bps,
        exit_slippage_bps=spot.exit_slippage_bps)


def route(strategy, account):
    # Under the frozen illustration $100 spot is feasible for directional
    # children. 21 always retains its cash-funded spot leg and paired rules.
    if strategy == "21":
        return "spot+perpetual"
    if strategy not in ("06", "07", "11", "16"):
        raise ValueError("Unknown bridge strategy")
    return "spot" if account >= 100 else "perpetual"


def feasibility_table(accounts=(10., 100.), price=100000., stop_fraction=.02):
    rows = []
    for strategy in ("06", "07", "11", "16", "21"):
        for account in accounts:
            for leverage in TIERS:
                for scenario in ("base", "stress"):
                    spot = scenario_model(strategy, scenario)
                    perp = bridge_model(strategy, scenario, leverage)
                    venue = route(strategy, account)
                    model = spot if venue == "spot" else perp
                    sized = model.size(account, price, price*stop_fraction, research=True)
                    # Evaluate both directions; short is the smaller exact buffer.
                    distances = [IsolatedPosition(price, d, leverage).liquidation_distance for d in (1, -1)]
                    liq = min(distances) if venue != "spot" else math.nan
                    risk_cost_cap = account*model.risk_fraction*model.max_cost_fraction/model.round_trip_fraction
                    conservative = replace(perp, rules=CONSERVATIVE_PERP).size(
                        account, price, price*stop_fraction, research=True)
                    if strategy == "21":
                        sized = Feasibility(False, "cash-spot-leg-and-3pct-pair-cap; two-leg-accounting-required")
                    rows.append(dict(strategy=strategy, account_usd=account, leverage=leverage,
                        scenario=scenario, route=venue, feasible=sized.feasible, reason=sized.reason,
                        live_feasible=False, price=price, stop_fraction=stop_fraction,
                        hypothetical_margin_capacity=risk_cost_cap*leverage,
                        risk_cost_notional_ceiling=risk_cost_cap,
                        stop_risk_notional_ceiling=account*model.risk_fraction/stop_fraction,
                        notional=sized.notional, margin=(sized.notional/leverage if venue=="perpetual" else sized.notional),
                        effective_rt_friction_share=model.round_trip_fraction/stop_fraction,
                        liquidation_distance=liq, stop_liquidation_share=stop_fraction/liq,
                        liquidation_buffer_share=1-stop_fraction/liq,
                        conservative_perp_feasible=conservative.feasible if venue=="perpetual" else False,
                        mmr=MMR if venue!="spot" else math.nan, mmr_status=MMR_STATUS,
                        funding_in_illustration="no holding interval; excluded, not assumed zero in replay"))
    return rows


@dataclass(frozen=True)
class PerpetualReplayData:
    """Independently sourced marks and final settlements; never spot proxies.

    candles are provided through the normal frame argument. Provenance labels
    are mandatory and must refer to the retained real-source archive.
    """
    marks: pd.DataFrame
    funding: pd.DataFrame  # index=actual settlement time, columns markPrice/fundingRate
    candle_source: str
    mark_source: str
    instrument: str = "BTCUSDT"
    venue: str = "Binance USD-M perpetual"

    def validate(self, candles, start, end):
        from data.fetch_data import validate
        if (not self.candle_source or not self.mark_source or self.instrument != "BTCUSDT"
                or self.venue != "Binance USD-M perpetual"):
            raise ValueError("Require explicit genuine perpetual/mark provenance")
        start, end = _utc(start), _utc(end)
        for frame in (candles, self.marks):
            subset = frame.loc[(frame.index >= start) & (frame.index < end)]
            validate(subset, start, end, 1)
        f = self.funding
        if (not isinstance(f.index, pd.DatetimeIndex) or f.index.tz is None or f.index.hasnans
                or f.index.has_duplicates or not f.index.is_monotonic_increasing or f.empty
                or not np.isfinite(f[["markPrice", "fundingRate"]].to_numpy()).all()
                or (f.markPrice <= 0).any()):
            raise ValueError("Missing/invalid settled funding")
        # Include edge settlements to prove coverage; actual processing remains in-fold.
        window = f.loc[(f.index >= start-pd.Timedelta(hours=8, minutes=1)) &
                       (f.index <= end+pd.Timedelta(hours=8, minutes=1))]
        cadence = window.index.to_series().diff().dropna()
        if (window.empty or window.index[0] > start or window.index[-1] < end-pd.Timedelta(hours=8, minutes=1)
                or (cadence > pd.Timedelta(hours=8, minutes=1)).any()):
            raise ValueError("Incomplete 8h funding coverage")


def simulate_isolated(df, signal, *, start=0, trailing=False, health=None,
                      initial_equity=100000., account_model, perpetual_data):
    """Conservative isolated replay on genuine minute trades AND mark OHLC.

    Wallet includes posted margin; a single position locks margin separately.
    Funding debits wallet and isolated collateral, with no automatic top-up.
    Intrabar liquidation wins ambiguous mark/stop paths. Funding availability
    does not enter signals; realized payments use actual settlement marks.
    """
    if perpetual_data is None:
        raise ValueError("Missing perpetual execution/mark/funding data")
    if not positive(initial_equity):
        raise ValueError("Positive initial equity required")
    duration = pd.Timedelta(minutes=1)
    perpetual_data.validate(df, df.index[start], df.index[-1]+duration)
    m = account_model
    wallet = float(initial_equity)
    position = None
    stop = target = entry_fee = 0.
    entry_time = None
    original_risk = 0.
    max_hold = math.inf
    records, diagnostics, fund_ledger = [], {}, []
    times = [df.index[start]-pd.Timedelta(nanoseconds=1)]
    curve = [wallet]
    healthy = pd.Series(True, index=df.index) if health is None else health.reindex(df.index).fillna(False)
    extended = "eligible_long" in signal
    marks = perpetual_data.marks.reindex(df.index)
    f = perpetual_data.funding
    liquidations = 0

    def reject(reason):
        diagnostics[reason] = diagnostics.get(reason, 0)+1

    def settle_between(left, right, *, include_right=True):
        nonlocal wallet, position
        selected = f.loc[(f.index > left) & ((f.index <= right) if include_right else (f.index < right))]
        for ft, settlement in selected.iterrows():
            if position is None or ft <= entry_time:
                continue
            amount = -position.quantity*settlement.markPrice*settlement.fundingRate
            amount = max(amount, -max(0., position.collateral))
            position.funding_net += amount
            wallet += amount
            fund_ledger.append(dict(time=str(ft), amount=amount, mark=settlement.markPrice,
                                    rate=settlement.fundingRate, entry=str(entry_time)))
            if position.liquidates(settlement.markPrice):
                close(settlement.markPrice, ft, "liquidation-funding", liquidation=True)
                return True
        return False

    def close(price, stamp, reason, at_close=False, liquidation=False):
        nonlocal wallet, position, liquidations
        p = position
        direction = math.copysign(1, p.quantity)
        fill = price*(1-direction*m.exit_slippage_bps/10000)
        if not liquidation and not m.exit_valid(p.quantity, fill):
            reject("exit-minimum-dust")
            return False
        exit_fee = abs(p.quantity)*fill*m.exit_fee_bps/10000
        raw = p.quantity*(fill-p.entry)
        if liquidation:
            # No cross-wallet recourse. Full-notional exit fee is contained
            # within forfeited collateral; no additional liquidation surcharge.
            raw = -max(0., p.collateral)+exit_fee
            liquidations += 1
        wallet += raw-exit_fee
        pnl = raw-entry_fee-exit_fee+p.funding_net
        friction = entry_fee+exit_fee+abs(p.quantity)*abs(fill-price)
        records.append(dict(entry=str(entry_time), exit=str(stamp),
            available_at=str(stamp+duration if at_close else stamp), reason=reason,
            pnl=pnl, quantity=p.quantity, entry_notional=p.notional,
            entry_stop_risk=original_risk, margin=p.margin, leverage=p.leverage,
            funding_net=p.funding_net, entry_fee=entry_fee, exit_fee=exit_fee,
            friction_usd=friction, cost_position_pct=100*friction/p.notional,
            cost_stop_risk_pct=100*friction/original_risk,
            liquidation=liquidation, liquidation_price=p.liquidation_price))
        position = None
        return True

    for i in range(start, len(df)):
        stamp = df.index[i]
        row, mark = df.iloc[i], marks.iloc[i]
        prev = signal.iloc[i-1] if i else None
        exited = False
        if position:
            d = math.copysign(1, position.quantity)
            # Same-open settlement is before exits and before new entries.
            exited = settle_between(stamp-pd.Timedelta(nanoseconds=1), stamp)
            if position:
                if trailing and prev is not None and math.isfinite(prev.stop_distance):
                    candidate = ((prev.trail_stop_long if d > 0 else prev.trail_stop_short)
                                 if extended else df.Close.iloc[i-1]-d*prev.stop_distance)
                    stop = max(stop, candidate) if d > 0 else min(stop, candidate)
                if position.liquidates(mark.Open):
                    close(mark.Open, stamp, "liquidation-gap", liquidation=True); exited = True
                elif d*(row.Open-stop) <= 0:
                    exited = close(row.Open, stamp, "stop-gap")
                elif d*(row.Open-target) >= 0:
                    exited = close(target, stamp, "target-gap")
                elif not position.stop_safe(max(1e-15, d*(position.entry-stop)/position.entry)):
                    exited = close(row.Open, stamp, "funding-safety-exit")
                elif not healthy.iloc[i]:
                    exited = close(row.Open, stamp, "health-off")
                elif extended and not (prev.eligible_long if d > 0 else prev.eligible_short):
                    exited = close(row.Open, stamp, "ineligible")
                elif extended and (prev.close_long if d > 0 else prev.close_short):
                    exited = close(row.Open, stamp, "rule-exit")
                elif stamp >= entry_time+pd.Timedelta(minutes=max_hold):
                    exited = close(row.Open, stamp, "time-exit")
                elif prev is not None and prev.signal == -d:
                    exited = close(row.Open, stamp, "opposite-signal")
        if not position and not exited and healthy.iloc[i] and prev is not None and prev.signal:
            d = prev.signal
            eligible = not extended or (prev.eligible_long if d > 0 else prev.eligible_short)
            quote = m.quote(df.Close.iloc[i-1], d)
            if eligible and math.isfinite(prev.stop_distance) and prev.stop_distance > 0:
                if not math.isfinite(prev.target_distance) or prev.target_distance/quote <= 2*m.round_trip_fraction:
                    reject("insufficient-target-room")
                elif not m.maker_fill(quote, d, row.Open, row.Low, row.High):
                    reject("post-only-unfilled")
                else:
                    sized = m.size(wallet, quote, prev.stop_distance, direction=d, research=True)
                    if not sized.feasible:
                        reject(sized.reason)
                    else:
                        position = IsolatedPosition(quote, d*sized.quantity, m.leverage, m.maintenance_margin_rate)
                        entry_fee = sized.notional*m.maker_fee_bps/10000
                        wallet -= entry_fee
                        entry_time = stamp
                        original_risk = sized.quantity*prev.stop_distance
                        stop, target = quote-d*prev.stop_distance, quote+d*prev.target_distance
                        max_hold = float(prev.max_hold_minutes) if extended else 1e8
        if position and not exited:
            # Preserve actual millisecond settlements, including the final
            # candle. Conservatively charge them before ambiguous intrabar
            # stops; events at the next open belong to that next candle.
            exited = settle_between(stamp, stamp+duration, include_right=False)
        if position and not exited:
            d = math.copysign(1, position.quantity)
            adverse_mark = mark.Low if d > 0 else mark.High
            if position.liquidates(adverse_mark):
                close(position.liquidation_price, stamp, "liquidation-intrabar", True, True)
            elif (row.Low <= stop if d > 0 else row.High >= stop):
                close(stop, stamp, "stop", True)
            elif entry_time != stamp and (row.High >= target if d > 0 else row.Low <= target):
                close(target, stamp, "target", True)
        if position and i == len(df)-1:
            close(row.Close, stamp, "window-end", True)
        curve.append(wallet+(position.quantity*(mark.Close-position.entry) if position else 0.))
        times.append(stamp)
    equity = pd.Series(curve, index=times)
    pnls = np.array([r["pnl"] for r in records])
    gains, losses = pnls[pnls > 0].sum(), -pnls[pnls < 0].sum()
    metrics = {"Win Rate %": float((pnls > 0).mean()*100) if len(pnls) else 0.,
        "Net Return %": (wallet/initial_equity-1)*100,
        "Profit Factor": float(gains/losses) if losses else (math.inf if gains else math.nan),
        "Sharpe Ratio": math.nan, "Max Drawdown %": float((1-equity/equity.cummax()).max()*100),
        "Expectancy per Trade": float(pnls.mean()) if len(pnls) else 0.,
        "Trade Count": len(records), "Gross Profit": gains, "Gross Loss": losses, "Net PnL": pnls.sum(),
        "Liquidation Events": liquidations, "Funding Net": sum(r["amount"] for r in fund_ledger),
        "Funding Ledger": fund_ledger, "Entry Rejections": diagnostics,
        "Unliquidated Notional": position.notional if position else 0.,
        "Friction USD": sum(r["friction_usd"] for r in records),
        "Max Cost Position %": max((r["cost_position_pct"] for r in records), default=math.nan),
        "Max Cost Stop Risk %": max((r["cost_stop_risk_pct"] for r in records), default=math.nan)}
    if position:
        for key in ("Net Return %", "Profit Factor", "Max Drawdown %", "Expectancy per Trade", "Net PnL"):
            metrics[key] = math.nan
    return metrics, records, equity
