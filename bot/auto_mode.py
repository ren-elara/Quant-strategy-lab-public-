"""Fail-closed auto-mode authorization stub; it never submits exchange orders."""
from __future__ import annotations

from dataclasses import dataclass
import math
import os
from pathlib import Path
import re

import yaml

from portfolio.capability import (check_capability, load_capability_cards,
                                  normalize_capability_cards)

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_EXCHANGE_CONFIG = PACKAGE_ROOT / "config" / "exchange.yaml"
DEFAULT_RESEARCH_LOG = PACKAGE_ROOT / "research" / "RESEARCH_LOG.md"
DEFAULT_CARDS = PACKAGE_ROOT / "config" / "capability_cards.yaml"
GRADUATION_RE = re.compile(
    r"^\s*AUTO_MODE_GRADUATION:\s*([A-Za-z0-9_.-]+)\s+(GRADUATED|NOT_GRADUATED)\s*$")


def _env_name(value):
    if not isinstance(value, str) or not re.fullmatch(r"[A-Z][A-Z0-9_]*", value):
        raise ValueError("Credential references must be environment-variable names")
    return value


@dataclass(frozen=True)
class CredentialRefs:
    api_key_env: str
    api_secret_env: str

    def __post_init__(self):
        _env_name(self.api_key_env)
        _env_name(self.api_secret_env)
        if self.api_key_env == self.api_secret_env:
            raise ValueError("API key and secret must use separate environment variables")


@dataclass(frozen=True)
class ExchangeSettings:
    auto_trading_enabled: bool = False
    dry_run: bool = True
    daily_loss_limit_usd: float = 500.
    venue: str = "binance"
    read_only: CredentialRefs = CredentialRefs("BINANCE_READ_ONLY_API_KEY", "BINANCE_READ_ONLY_API_SECRET")
    trade: CredentialRefs = CredentialRefs("BINANCE_TRADE_API_KEY", "BINANCE_TRADE_API_SECRET")

    def __post_init__(self):
        if type(self.auto_trading_enabled) is not bool or type(self.dry_run) is not bool:
            raise ValueError("auto_trading_enabled and dry_run must be booleans")
        if (isinstance(self.daily_loss_limit_usd, bool) or
                not isinstance(self.daily_loss_limit_usd, (int, float)) or
                not math.isfinite(self.daily_loss_limit_usd) or self.daily_loss_limit_usd <= 0):
            raise ValueError("daily_loss_limit_usd must be finite and positive")
        if not isinstance(self.venue, str) or not self.venue.strip():
            raise ValueError("venue must be nonempty text")
        if not isinstance(self.read_only, CredentialRefs) or not isinstance(self.trade, CredentialRefs):
            raise ValueError("read_only and trade credential references are required")
        if ({self.read_only.api_key_env, self.read_only.api_secret_env} &
                {self.trade.api_key_env, self.trade.api_secret_env}):
            raise ValueError("read-only and trade credentials must use separate environment variables")

    @classmethod
    def from_mapping(cls, values):
        if not isinstance(values, dict):
            raise ValueError("Exchange configuration must be a mapping")
        allowed = {"schema_version", "venue", "auto_trading_enabled", "dry_run",
                   "daily_loss_limit_usd", "credentials"}
        schema_version = values.get("schema_version", 1)
        if set(values) - allowed or type(schema_version) is not int or schema_version != 1:
            raise ValueError("Unknown exchange configuration field or schema version")
        credentials = values.get("credentials", {})
        if not isinstance(credentials, dict) or set(credentials) - {"read_only", "trade"}:
            raise ValueError("credentials must contain read_only and/or trade environment references")
        defaults = cls()

        def refs(name, default):
            raw = credentials.get(name)
            if raw is None:
                return default
            if not isinstance(raw, dict) or set(raw) != {"api_key_env", "api_secret_env"}:
                raise ValueError(f"credentials.{name} must contain api_key_env and api_secret_env")
            return CredentialRefs(raw["api_key_env"], raw["api_secret_env"])

        return cls(auto_trading_enabled=values.get("auto_trading_enabled", False),
                   dry_run=values.get("dry_run", True),
                   daily_loss_limit_usd=values.get("daily_loss_limit_usd", defaults.daily_loss_limit_usd),
                   venue=values.get("venue", defaults.venue),
                   read_only=refs("read_only", defaults.read_only),
                   trade=refs("trade", defaults.trade))


def load_exchange_config(path=DEFAULT_EXCHANGE_CONFIG):
    try:
        mapping = yaml.safe_load(Path(path).expanduser().read_text(encoding="utf-8"))
    except (OSError, UnicodeError, yaml.YAMLError) as exc:
        raise ValueError(f"Cannot load exchange configuration: {exc}") from exc
    return ExchangeSettings.from_mapping(mapping)


def strategy_graduated(strategy, research_log=DEFAULT_RESEARCH_LOG):
    """Use the latest explicit auto-mode adjudication; prose and missing status fail closed.

    A qualifying line has the form ``AUTO_MODE_GRADUATION: 06 GRADUATED``.
    Only an explicit future research-log entry can enable routing.
    """
    try:
        text = Path(research_log).expanduser().read_text(encoding="utf-8")
    except (OSError, UnicodeError):
        return False
    status = None
    for line in text.splitlines():
        match = GRADUATION_RE.fullmatch(line)
        if match and match.group(1) == str(strategy):
            status = match.group(2)
    return status == "GRADUATED"


class AutoExecutor:
    """Evaluate safety gates and produce a dry-run decision; no order adapter exists."""

    def __init__(self, settings=None, *, capability_cards=None, research_log=DEFAULT_RESEARCH_LOG,
                 kill_switch_path=None, environ=None):
        self.settings = settings or load_exchange_config()
        if not isinstance(self.settings, ExchangeSettings):
            raise ValueError("settings must be ExchangeSettings")
        if capability_cards is None:
            cards_path = DEFAULT_CARDS
            self.capability_cards = load_capability_cards(cards_path) if cards_path.exists() else {}
        else:
            self.capability_cards = normalize_capability_cards(capability_cards)
        self.research_log = Path(research_log)
        self.kill_switch_path = Path(kill_switch_path) if kill_switch_path is not None else PACKAGE_ROOT / "kill_switch"
        self.environ = os.environ if environ is None else environ

    def _trade_credentials_available(self):
        # Read only to check presence. Secret values are never retained or logged.
        return bool(self.environ.get(self.settings.trade.api_key_env) and
                    self.environ.get(self.settings.trade.api_secret_env))

    def execute(self, signal, *, balance_usd, daily_pnl_usd, timestamp=None):
        """Return an authorization result. Successful results remain non-executing previews."""
        reasons = []
        if not isinstance(signal, dict):
            return {"status": "BLOCKED", "approved": False, "executed": False,
                    "reasons": ["invalid-signal-record"]}
        strategy = signal.get("strategy")
        regime = signal.get("regime")
        size = signal.get("suggested_size_usd")
        if not isinstance(strategy, str) or not strategy:
            reasons.append("invalid-strategy")
        if signal.get("direction") not in ("long", "short"):
            reasons.append("invalid-direction")
        if not self.settings.auto_trading_enabled:
            reasons.append("auto-trading-disabled")
        if self.kill_switch_path.exists() or self.kill_switch_path.is_symlink():
            reasons.append("kill-switch-active")
        if not isinstance(strategy, str) or not strategy_graduated(strategy, self.research_log):
            reasons.append("strategy-not-graduated")
        capability = (check_capability(strategy, self.capability_cards,
                                        balance=balance_usd, regime=regime, size_usd=size)
                      if isinstance(strategy, str) else
                      {"passed": False, "status": "FAIL", "reasons": ["invalid-strategy"]})
        if not capability["passed"]:
            reasons.extend(f"capability:{reason}" for reason in capability["reasons"])
        if (isinstance(size, bool) or not isinstance(size, (int, float)) or
                not math.isfinite(size) or size <= 0):
            reasons.append("invalid-order-size")
        elif size > 100_000.:
            reasons.append("absolute-capacity-ceiling-exceeded")
        if (isinstance(balance_usd, bool) or not isinstance(balance_usd, (int, float))
                or not math.isfinite(balance_usd) or balance_usd <= 0):
            reasons.append("invalid-balance")
        elif isinstance(size, (int, float)) and not isinstance(size, bool) and size > balance_usd:
            reasons.append("order-size-exceeds-balance")
        if (isinstance(daily_pnl_usd, bool) or not isinstance(daily_pnl_usd, (int, float))
                or not math.isfinite(daily_pnl_usd)):
            reasons.append("missing-or-invalid-daily-pnl")
        elif daily_pnl_usd <= -self.settings.daily_loss_limit_usd:
            reasons.append("daily-loss-limit-reached")
        if not self.settings.dry_run:
            if not self._trade_credentials_available():
                reasons.append("trade-credentials-missing")
            reasons.append("execution-adapter-not-implemented")
        if reasons:
            return {"status": "BLOCKED", "approved": False, "executed": False,
                    "strategy": strategy, "reasons": reasons,
                    "capability_card_check": capability}
        return {"status": "DRY_RUN_APPROVED", "approved": True, "executed": False,
                "strategy": strategy, "size_usd": float(size), "timestamp": timestamp,
                "reasons": [], "capability_card_check": capability}

    route = execute
