import json

import pandas as pd
import pytest

from bot.auto_mode import AutoExecutor, ExchangeSettings, load_exchange_config, strategy_graduated
from bot.ping import Notifier, WebhookTransport, load_notifier
from bot.signals import evaluate_signals
from config.schema import RuntimeConfig
from portfolio.capability import CapabilityCard, check_capability, load_capability_cards


def card_payload(**overrides):
    card = {
        "min_balance": 100.,
        "regime": ["trend_up"],
        "expected_trades_per_month": 4,
        "capacity_ceiling": 1_000.,
        "cost_sensitivity": "moderate",
    }
    card.update(overrides)
    return {"schema_version": 1, "strategies": {"06": card}}


def sample_signal():
    at = pd.Timestamp("2026-11-28T11:00:00Z")
    frame = pd.DataFrame({
        "signal": [1],
        "stop_distance": [20.],
        "regime": ["trend_up"],
        "eligible_long": [True],
        "eligible_short": [False],
    }, index=pd.DatetimeIndex([at]))
    return {"06": frame}, at


def test_capability_loader_validates_required_fields_regime_and_hard_capacity():
    cards = load_capability_cards(card_payload())
    assert isinstance(cards["06"], CapabilityCard)
    assert check_capability("06", cards, balance=100., regime="trend_up",
                            size_usd=1_000.)["passed"]
    assert "below-minimum-balance" in check_capability(
        "06", cards, balance=99., regime="trend_up", size_usd=1.)["reasons"]
    assert "unsupported-regime" in check_capability(
        "06", cards, balance=100., regime="chop_lowvol", size_usd=1.)["reasons"]
    with pytest.raises(ValueError, match="capacity_ceiling"):
        load_capability_cards(card_payload(capacity_ceiling=100_001.))
    with pytest.raises(ValueError, match="exactly"):
        load_capability_cards({"schema_version": 1, "strategies": {
            "06": {"min_balance": 100.}}})


def test_signals_emit_sized_entry_with_invalidation_and_capability_result():
    frames, decision_at = sample_signal()
    prices = {"06": pd.DataFrame({"Close": [500.]},
                                  index=pd.DatetimeIndex([decision_at]))}
    cards = load_capability_cards(card_payload())
    records = evaluate_signals(
        frames, timestamp=decision_at + pd.Timedelta(hours=1),
        decision_minutes={"06": 60}, balance_usd=1_000.,
        capability_cards=cards, price_frames=prices)
    assert len(records) == 1
    record = records[0]
    assert record["strategy"] == "06"
    assert record["direction"] == "long" and record["regime"] == "trend_up"
    assert record["configured_balance_usd"] == 1_000.
    assert record["suggested_size_usd"] == pytest.approx(250.)
    assert record["suggested_quantity"] == pytest.approx(.5)
    assert record["invalidation_level"] == pytest.approx(480.)
    assert record["capability_card_check"]["status"] == "PASS"
    assert record["timestamp"] == "2026-11-28T12:00:00+00:00"


@pytest.mark.parametrize("column,value", [
    ("eligible_long", False), ("regime", "chop_highvol"), ("signal", 0),
])
def test_signals_require_plugin_entry_and_regime_gates(column, value):
    frames, decision_at = sample_signal()
    frames["06"].loc[decision_at, column] = value
    prices = {"06": pd.DataFrame({"Close": [500.]},
                                  index=pd.DatetimeIndex([decision_at]))}
    assert evaluate_signals(frames, timestamp=decision_at + pd.Timedelta(hours=1),
                            decision_minutes={"06": 60}, price_frames=prices) == []


def test_signal_expiry_and_missing_card_fail_closed():
    frames, decision_at = sample_signal()
    prices = {"06": pd.DataFrame({"Close": [500.]},
                                  index=pd.DatetimeIndex([decision_at]))}
    rows = evaluate_signals(frames, timestamp=decision_at + pd.Timedelta(hours=2),
                            decision_minutes={"06": 60}, price_frames=prices)
    assert rows == []
    rows = evaluate_signals(frames, timestamp=decision_at + pd.Timedelta(hours=1),
                            decision_minutes={"06": 60}, price_frames=prices)
    assert rows[0]["capability_card_check"]["status"] == "FAIL"
    assert rows[0]["capability_card_check"]["reasons"] == ["missing-capability-card"]


def test_notifier_writes_jsonl_and_emits_one_console_line_once(tmp_path, capsys):
    path = tmp_path / "paper" / "signals.jsonl"
    frames, decision_at = sample_signal()
    prices = {"06": pd.DataFrame({"Close": [500.]},
                                  index=pd.DatetimeIndex([decision_at]))}
    record = evaluate_signals(frames, timestamp=decision_at + pd.Timedelta(hours=1),
                              decision_minutes={"06": 60}, price_frames=prices)[0]
    notifier = Notifier(path)
    assert notifier.publish(record)
    assert not notifier.publish(record)
    assert len(capsys.readouterr().out.splitlines()) == 1
    resumed = Notifier(path)
    assert not resumed.publish(record)
    stored = json.loads(path.read_text().splitlines()[0])
    assert stored == record
    with pytest.raises(NotImplementedError, match="placeholder"):
        WebhookTransport().send(record)


def test_notification_example_loads_console_and_leaves_network_stubs_disabled(tmp_path, capsys):
    notifier = load_notifier(tmp_path / "signals.jsonl", "config/notifications.example.yaml")
    assert len(notifier.transports) == 1
    assert notifier.transports[0].__class__.__name__ == "ConsoleTransport"
    notifier.publish({"signal_id": "example", "strategy": "06", "direction": "long",
                      "regime": "trend_up", "suggested_size_usd": 1.,
                      "invalidation_level": 99., "timestamp": "2026-11-28T00:00:00Z",
                      "capability_card_check": {"status": "FAIL"}})
    assert len(capsys.readouterr().out.splitlines()) == 1


def test_exchange_config_uses_reference_names_and_safe_defaults(tmp_path):
    settings = load_exchange_config()
    assert settings.auto_trading_enabled is False
    assert settings.dry_run is True
    assert settings.read_only.api_key_env == "BINANCE_READ_ONLY_API_KEY"
    assert settings.trade.api_secret_env == "BINANCE_TRADE_API_SECRET"
    research_log = tmp_path / "RESEARCH_LOG.md"
    research_log.write_text("AUTO_MODE_GRADUATION: 06 GRADUATED\n")
    executor = AutoExecutor(settings, capability_cards=load_capability_cards(card_payload()),
                            research_log=research_log, kill_switch_path=tmp_path / "kill_switch")
    result = executor.execute(
        {"strategy": "06", "direction": "long", "regime": "trend_up",
         "suggested_size_usd": 100.},
        balance_usd=1_000., daily_pnl_usd=0.)
    assert "auto-trading-disabled" in result["reasons"]
    assert result["executed"] is False
    with pytest.raises(ValueError, match="environment-variable"):
        ExchangeSettings.from_mapping({
            "schema_version": 1,
            "credentials": {"trade": {"api_key_env": "plaintext-secret",
                                      "api_secret_env": "BINANCE_SECRET"}},
        })
    with pytest.raises(ValueError, match="out of range"):
        RuntimeConfig(signal_balance_usd=0.)


def test_auto_executor_requires_graduation_card_and_daily_loss_clearance(tmp_path):
    log = tmp_path / "RESEARCH_LOG.md"
    log.write_text("AUTO_MODE_GRADUATION: 06 GRADUATED\n")
    settings = ExchangeSettings(auto_trading_enabled=True, dry_run=True,
                                daily_loss_limit_usd=100.)
    cards = load_capability_cards(card_payload())
    executor = AutoExecutor(settings, capability_cards=cards, research_log=log,
                            kill_switch_path=tmp_path / "kill_switch")
    signal = {"strategy": "06", "direction": "long", "regime": "trend_up",
              "suggested_size_usd": 500.}
    result = executor.execute(signal, balance_usd=1_000., daily_pnl_usd=-99.,
                              timestamp="2026-11-28T12:00:00Z")
    assert result["status"] == "DRY_RUN_APPROVED"
    assert result["approved"] and not result["executed"]
    assert "strategy-not-graduated" not in result["reasons"]
    blocked = executor.execute(signal, balance_usd=1_000., daily_pnl_usd=-100.)
    assert "daily-loss-limit-reached" in blocked["reasons"]
    assert blocked["executed"] is False


def test_auto_executor_fails_closed_for_missing_evidence_switch_or_capacity(tmp_path):
    log = tmp_path / "RESEARCH_LOG.md"
    log.write_text("ordinary prose says strategy 06 passed\n")
    settings = ExchangeSettings(auto_trading_enabled=True, dry_run=True,
                                daily_loss_limit_usd=100.)
    cards = load_capability_cards(card_payload())
    kill = tmp_path / "kill_switch"
    executor = AutoExecutor(settings, capability_cards=cards, research_log=log,
                            kill_switch_path=kill)
    signal = {"strategy": "06", "direction": "long", "regime": "trend_up",
              "suggested_size_usd": 500.}
    result = executor.execute(signal, balance_usd=1_000., daily_pnl_usd=0.)
    assert "strategy-not-graduated" in result["reasons"]
    log.write_text("AUTO_MODE_GRADUATION: 06 GRADUATED\n")
    kill.touch()
    result = executor.execute(signal, balance_usd=1_000., daily_pnl_usd=0.)
    assert "kill-switch-active" in result["reasons"]
    kill.unlink()
    result = executor.execute(signal, balance_usd=1_000., daily_pnl_usd=None)
    assert "missing-or-invalid-daily-pnl" in result["reasons"]
    oversized = {**signal, "suggested_size_usd": 1_001.}
    result = executor.execute(oversized, balance_usd=1_000., daily_pnl_usd=0.)
    assert "capability:capacity-ceiling-exceeded" in result["reasons"]
    assert strategy_graduated("06", log)


def test_non_dry_run_still_cannot_submit_orders(tmp_path):
    log = tmp_path / "RESEARCH_LOG.md"
    log.write_text("AUTO_MODE_GRADUATION: 06 GRADUATED\n")
    env = {"BINANCE_TRADE_API_KEY": "not-logged", "BINANCE_TRADE_API_SECRET": "not-logged"}
    settings = ExchangeSettings(auto_trading_enabled=True, dry_run=False)
    executor = AutoExecutor(settings, capability_cards=load_capability_cards(card_payload()),
                            research_log=log, kill_switch_path=tmp_path / "kill_switch",
                            environ=env)
    result = executor.execute(
        {"strategy": "06", "direction": "long", "regime": "trend_up",
         "suggested_size_usd": 500.},
        balance_usd=1_000., daily_pnl_usd=0.)
    assert result["status"] == "BLOCKED"
    assert "execution-adapter-not-implemented" in result["reasons"]
    assert result["executed"] is False
    assert "not-logged" not in json.dumps(result)
