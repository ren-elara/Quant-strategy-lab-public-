"""Prospective per-child health, independent of the PLAN 09 portfolio router.

At 00:00 UTC daily, use completed OOS/shadow trades available STRICTLY before
evaluation within the preceding 90 calendar days. Net PF >=1 and the child's
minimum frequency are required. Unknown PF is off. A frozen ungated shadow
lane supplies evidence during benching; IS trades never seed this ledger.
This is TASK 3B's child gate, not 09's matched-stress/hysteresis/drawdown gates.
"""
import numpy as np
import pandas as pd


def daily_health(records, start, end, minimum_trades):
    """Return auditable daily eligibility; future trades cannot alter the past.

    ``records`` must be one independent OOS shadow ledger (never pooled with
    its live copy or a second cost scenario). Exit availability is a minute's
    close for intrabar fills, and the open for next-open discretionary fills.
    """
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    if start.tzinfo is None or end.tzinfo is None:
        raise ValueError("Health evaluation requires timezone-aware boundaries")
    start, end = start.tz_convert("UTC"), end.tz_convert("UTC")
    if end <= start or minimum_trades < 1:
        raise ValueError("Invalid health window or minimum frequency")
    trades = pd.DataFrame(records, columns=["exit", "available_at", "pnl"])
    for column in ["exit", "available_at"]:
        trades[column] = pd.to_datetime(trades[column], utc=True)
    if not trades.empty and (trades.exit.isna().any() or trades.available_at.isna().any() or
                             (trades.available_at < trades.exit).any() or
                             not np.isfinite(trades.pnl.astype(float)).all()):
        raise ValueError("Health evidence requires valid P&L and exit availability")
    rows = []
    for midnight in pd.date_range(start.normalize(), end, inclusive="left", freq="D"):
        evidence = trades.loc[(trades.exit >= max(start, midnight - pd.Timedelta(days=90))) &
                              (trades.available_at < midnight)]
        pnl = evidence.pnl.astype(float)
        gains, losses = pnl[pnl > 0].sum(), -pnl[pnl < 0].sum()
        pf = gains / losses if losses else (np.inf if gains else np.nan)
        frequency = len(evidence) >= minimum_trades
        healthy = bool(frequency and pd.notna(pf) and pf >= 1.)
        reason = "healthy" if healthy else ("insufficient-frequency" if not frequency else
                                           "unknown-pf" if pd.isna(pf) else "pf-below-one")
        rows.append({"evaluation": midnight, "trade_count_90d": len(evidence),
                     "profit_factor_90d": pf, "frequency": frequency,
                     "healthy": healthy, "reason": reason})
    return pd.DataFrame(rows).set_index("evaluation")


def health_at(gates, timestamps):
    """Persist the last daily decision prospectively; no evidence means off."""
    return gates.healthy.reindex(timestamps, method="ffill").fillna(False).astype(bool)


class RouterHealthGate:
    """PLAN09 daily matched-shadow hysteresis, distinct from standalone gates.

    Inputs carry stable trade_id, exit, available_at, pnl, stress_pnl and
    stress_available_at. One row is a matched fill pair, not two independent
    scenario trades. Drawdown latches require external reviewed intervention.
    """

    def __init__(self, minimum_trades=6):
        self.minimum_trades = minimum_trades
        self.healthy = False
        self.last_evaluation = None
        self.benched_at = None
        self.drawdown_latched = False
        self.high_water = None
        self.report = {}

    def evaluate(self, records, at, *, sleeve_equity=None):
        stamp = pd.Timestamp(at)
        if pd.isna(stamp) or stamp.tzinfo is None:
            raise ValueError("Timezone-aware evaluation required")
        stamp = stamp.tz_convert("UTC")
        midnight = stamp.normalize()
        if self.last_evaluation is not None and midnight < self.last_evaluation:
            raise ValueError("Health clock cannot run backward")
        if sleeve_equity is not None:
            if not np.isfinite(sleeve_equity) or sleeve_equity <= 0:
                self.drawdown_latched = True
            else:
                self.high_water = max(self.high_water or sleeve_equity, sleeve_equity)
                if sleeve_equity <= self.high_water * .95 + 1e-12:
                    self.drawdown_latched = True
        if self.drawdown_latched:
            self.healthy = False
            self.report = {"healthy": False, "reason": "sleeve-drawdown-review"}
            return self.report
        if self.last_evaluation == midnight:
            return self.report
        rows, ids = [], set()
        for record in records:
            key = record["trade_id"]
            if key in ids:
                raise ValueError("Duplicate matched trade_id")
            ids.add(key)
            r = dict(record)
            for col in ("exit", "available_at", "stress_available_at"):
                r[col] = pd.Timestamp(r[col])
                if pd.isna(r[col]) or r[col].tzinfo is None:
                    raise ValueError("Matched evidence requires timezone-aware availability")
                r[col] = r[col].tz_convert("UTC")
            if min(r["available_at"], r["stress_available_at"]) < r["exit"]:
                raise ValueError("Availability precedes exit")
            if not all(np.isfinite(r[col]) for col in ("pnl", "stress_pnl")):
                raise ValueError("Finite matched P&L required")
            if (r["available_at"] < midnight and r["stress_available_at"] < midnight and
                    r["exit"] >= midnight - pd.Timedelta(days=365)):
                rows.append(r)
        rows.sort(key=lambda r: (r["exit"], str(r["trade_id"])))
        recent = rows[-30:]
        # Reuse standalone causal ledger/count validation for the 90-day floor.
        base_records = [{k: r[k] for k in ("exit", "available_at", "pnl")} for r in rows]
        count_gate = daily_health(base_records, midnight-pd.Timedelta(days=365),
                                  midnight+pd.Timedelta(nanoseconds=1), self.minimum_trades).iloc[-1]
        def pf(col):
            pnl = np.array([r[col] for r in recent], dtype=float)
            gains, losses = pnl[pnl > 0].sum(), -pnl[pnl < 0].sum()
            return gains/losses if losses else (np.inf if gains else np.nan)
        base, stress = pf("pnl"), pf("stress_pnl")
        valid = (len(recent) >= 20 and sum(r["pnl"] < 0 for r in recent) >= 5 and
                 bool(count_gate.frequency) and pd.notna(base) and pd.notna(stress))
        new = sum(max(r["available_at"], r["stress_available_at"]) >= self.benched_at
                  for r in rows) if self.benched_at is not None else len(rows)
        was_healthy = self.healthy
        if not valid or base < 1 or stress < 1:
            self.healthy = False
        elif base >= 1.2 and stress >= 1.05 and (self.benched_at is None or new >= 20):
            self.healthy = True
        if was_healthy and not self.healthy:
            self.benched_at = midnight
        self.last_evaluation = midnight
        self.report = {"healthy": self.healthy, "base_pf": float(base), "stress_pf": float(stress),
                       "matched_count": len(recent), "trade_count_90d": int(count_gate.trade_count_90d),
                       "new_since_bench": new,
                       "reason": "healthy" if self.healthy else "insufficient-evidence-or-pf"}
        return self.report
