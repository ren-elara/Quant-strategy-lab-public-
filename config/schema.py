"""Strict, dependency-free schemas for the additive execution/runtime path.

Legacy research parameters remain frozen in their original modules. This schema
owns every tunable of the portfolio engine and hardened runtime. Assets may be
supplied by a caller; this module never creates or loads assets.yaml implicitly.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
import math
from typing import Mapping


def number(name, value, low=0., high=None, *, inclusive=True):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    if (value < low if inclusive else value <= low) or (high is not None and value > high):
        raise ValueError(f"{name} out of range")


def text(name, value):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be nonempty text")


@dataclass(frozen=True)
class AssetConfig:
    symbol: str
    instrument: str = "spot"
    leverage: float = 1.
    maintenance_margin_rate: float = .005
    liquidation_fee_bps: float = 50.
    quantity_step: float = .000001
    min_quantity: float = .000001
    risk_asset: str | None = None

    def __post_init__(self):
        text("symbol", self.symbol)
        if self.risk_asset is not None:
            text("risk_asset", self.risk_asset)
        if self.instrument not in ("spot", "perpetual"):
            raise ValueError("instrument must be spot or perpetual")
        number("leverage", self.leverage, 1.)
        number("maintenance_margin_rate", self.maintenance_margin_rate, 0., 1., inclusive=False)
        number("liquidation_fee_bps", self.liquidation_fee_bps, 0., 10000.)
        number("quantity_step", self.quantity_step, inclusive=False)
        number("min_quantity", self.min_quantity, inclusive=False)
        if self.instrument == "spot" and self.leverage != 1:
            raise ValueError("spot leverage must be 1")
        if self.maintenance_margin_rate + self.liquidation_fee_bps / 10000 >= 1 / self.leverage:
            raise ValueError("initial margin must exceed maintenance plus liquidation fees")


@dataclass(frozen=True)
class RiskConfig:
    initial_equity: float = 100000.
    max_gross_exposure: float = 1.
    max_asset_exposure: float = 1.
    max_strategy_exposure: float = 1.
    max_correlated_exposure: float = 1.
    correlation_threshold: float = .8
    unknown_correlation: float = 1.

    def __post_init__(self):
        for name in ("initial_equity", "max_gross_exposure", "max_asset_exposure",
                     "max_strategy_exposure", "max_correlated_exposure"):
            number(name, getattr(self, name), inclusive=False)
        number("correlation_threshold", self.correlation_threshold, 0., 1.)
        number("unknown_correlation", self.unknown_correlation, -1., 1.)


@dataclass(frozen=True)
class ExecutionConfig:
    fee_bps: float = 10.
    slippage_bps: float = 5.
    participation_rate: float = .1
    funding_interval_hours: int = 8
    interval: str = "1m"
    scenario: str = "base"

    def __post_init__(self):
        number("fee_bps", self.fee_bps, 0., 9999.)
        number("slippage_bps", self.slippage_bps, 0., 9999.)
        number("participation_rate", self.participation_rate, 0., 1., inclusive=False)
        # Settlement schedule is deliberately fixed to UTC 00/08/16.
        if type(self.funding_interval_hours) is not int or self.funding_interval_hours != 8:
            raise ValueError("funding_interval_hours must be 8")
        text("interval", self.interval)
        text("scenario", self.scenario)


@dataclass(frozen=True)
class RuntimeConfig:
    poll_seconds: float = 30.
    stale_after_seconds: float = 120.
    reconnect_initial_seconds: float = 1.
    reconnect_max_seconds: float = 60.
    warmup_cycles: int = 1
    signal_balance_usd: float = 100000.
    heartbeat_filename: str = "heartbeat.json"
    metrics_filename: str = "metrics.json"
    log_filename: str = "telemetry.jsonl"

    def __post_init__(self):
        for name in ("poll_seconds", "stale_after_seconds", "reconnect_initial_seconds",
                     "reconnect_max_seconds", "signal_balance_usd"):
            number(name, getattr(self, name), inclusive=False)
        if self.reconnect_max_seconds < self.reconnect_initial_seconds:
            raise ValueError("reconnect maximum must cover initial delay")
        if type(self.warmup_cycles) is not int or self.warmup_cycles < 1:
            raise ValueError("warmup_cycles must be a positive integer")
        for name in ("heartbeat_filename", "metrics_filename", "log_filename"):
            value = getattr(self, name)
            text(name, value)
            if value in (".", "..") or "/" in value or "\\" in value:
                raise ValueError(f"{name} must be a basename")
        names = (self.heartbeat_filename, self.metrics_filename, self.log_filename)
        if len(set(names)) != len(names) or set(names) & {"state.json", "lifecycle.json", "orders.jsonl"}:
            raise ValueError("runtime output filenames collide")


def _build(cls, values):
    if not isinstance(values, Mapping):
        raise ValueError(f"{cls.__name__} requires a mapping")
    unknown = set(values) - {f.name for f in fields(cls)}
    if unknown:
        raise ValueError(f"Unknown {cls.__name__} fields: {sorted(unknown)}")
    return cls(**values)


@dataclass(frozen=True)
class Config:
    risk: RiskConfig = field(default_factory=RiskConfig)
    execution: ExecutionConfig = field(default_factory=ExecutionConfig)
    runtime: RuntimeConfig = field(default_factory=RuntimeConfig)
    assets: tuple[AssetConfig, ...] = ()

    def __post_init__(self):
        for name, cls in (("risk", RiskConfig), ("execution", ExecutionConfig), ("runtime", RuntimeConfig)):
            if not isinstance(getattr(self, name), cls):
                raise ValueError(f"{name} requires {cls.__name__}")
        if not isinstance(self.assets, tuple) or any(not isinstance(a, AssetConfig) for a in self.assets):
            raise ValueError("assets must be a tuple of AssetConfig")
        if len({a.symbol for a in self.assets}) != len(self.assets):
            raise ValueError("Duplicate asset symbol")

    @classmethod
    def from_mapping(cls, values):
        if not isinstance(values, Mapping) or set(values) - {"risk", "execution", "runtime", "assets"}:
            raise ValueError("Unknown config fields or invalid mapping")
        assets = values.get("assets", [])
        if not isinstance(assets, (tuple, list)):
            raise ValueError("assets must be a list of asset mappings")
        return cls(_build(RiskConfig, values.get("risk", {})),
                   _build(ExecutionConfig, values.get("execution", {})),
                   _build(RuntimeConfig, values.get("runtime", {})),
                   tuple(_build(AssetConfig, a) for a in assets))

    @classmethod
    def from_asset_catalog(cls, catalog, *, instruments=None, risk=None, execution=None, runtime=None):
        """Adapt workstream A's version-1 assets.yaml mapping without editing it.

        Registry validation belongs to data.assets.load_assets(); pass its return
        value here. Execution aliases are BASE:spot / BASE:perpetual so both legs
        can coexist. Both aliases share risk_asset=BASE for exposure caps. Only
        explicitly selected perpetuals are enabled; spot is the safe default.
        """
        if not isinstance(catalog, Mapping) or catalog.get("schema_version") != 1:
            raise ValueError("Unsupported asset catalog schema")
        entries = catalog.get("assets")
        if not isinstance(entries, Mapping) or not entries:
            raise ValueError("Asset catalog requires an asset mapping")
        selection = instruments if instruments is not None else {base: ("spot",) for base in entries}
        if not isinstance(selection, Mapping) or set(selection) - set(entries):
            raise ValueError("Unknown catalog asset selection")
        assets = []
        for base, kinds in selection.items():
            text("catalog asset", base)
            if not isinstance(kinds, (list, tuple)) or not kinds or len(set(kinds)) != len(kinds):
                raise ValueError("Select a nonempty sequence of distinct instrument types")
            for kind in kinds:
                if kind not in ("spot", "perpetual") or kind not in entries[base]:
                    raise ValueError("Unconfigured catalog instrument")
                contract = entries[base][kind]
                if not isinstance(contract, Mapping):
                    raise ValueError("Invalid catalog contract")
                text("catalog symbol", contract.get("symbol"))
                assets.append(AssetConfig(f"{base}:{kind}", kind, risk_asset=base))
        return cls(risk or RiskConfig(), execution or ExecutionConfig(), runtime or RuntimeConfig(), tuple(assets))

    def to_mapping(self):
        return asdict(self)
