"""Strict configuration validation, defaults, and rejection of unknown knobs."""
from dataclasses import asdict

import pytest

from config.schema import AssetConfig, Config, ExecutionConfig, RiskConfig, RuntimeConfig


def test_complete_config_round_trip_defaults_and_assets_schema():
    cfg = Config.from_mapping({"assets": [{"symbol": "BTCUSDT"}, {"symbol": "ETHUSDT-PERP", "instrument": "perpetual", "leverage": 3.}]})
    assert cfg.risk.initial_equity == 100000.
    assert cfg.execution.fee_bps == 10.
    assert cfg.runtime.stale_after_seconds == 120.
    assert Config.from_mapping(cfg.to_mapping()) == cfg


@pytest.mark.parametrize("cls,kwargs", [
    (RiskConfig, {"initial_equity": 0.}), (RiskConfig, {"max_gross_exposure": -1.}),
    (RiskConfig, {"max_asset_exposure": float("nan")}), (RiskConfig, {"correlation_threshold": 1.1}),
    (ExecutionConfig, {"participation_rate": 0.}), (ExecutionConfig, {"fee_bps": True}),
    (ExecutionConfig, {"slippage_bps": 10000.}), (ExecutionConfig, {"funding_interval_hours": 4}),
    (RuntimeConfig, {"warmup_cycles": 1.5}), (RuntimeConfig, {"poll_seconds": float("inf")}),
    (RuntimeConfig, {"reconnect_max_seconds": .1}), (RuntimeConfig, {"metrics_filename": "../state.json"}),
    (RuntimeConfig, {"metrics_filename": "heartbeat.json"}), (RuntimeConfig, {"log_filename": "state.json"}),
    (AssetConfig, {"symbol": "BTC", "leverage": 2.}), (AssetConfig, {"symbol": "BTC", "instrument": "future"}),
    (AssetConfig, {"symbol": "BTC", "instrument": "perpetual", "leverage": 1000.}),
    (AssetConfig, {"symbol": "BTC", "quantity_step": 0.}), (AssetConfig, {"symbol": ""}),
])
def test_invalid_tunables_fail_at_construction(cls, kwargs):
    with pytest.raises(ValueError):
        cls(**kwargs)


@pytest.mark.parametrize("mapping", [{"typo": 1}, {"risk": {"max_gros_exposure": 1.}},
                                      {"assets": [{"symbol": "BTC", "typo": 2}]},
                                      {"assets": [{"symbol": "BTC"}, {"symbol": "BTC"}]},
                                      {"assets": {"BTC": {}}}, {"runtime": []}])
def test_unknown_or_ambiguous_schema_is_rejected(mapping):
    with pytest.raises(ValueError):
        Config.from_mapping(mapping)


def test_catalog_adapter_matches_workstream_a_version_one_mapping():
    # No dependency on a concurrently written assets.yaml or data downloads.
    catalog = {"schema_version": 1, "assets": {
        "BTC": {"spot": {"symbol": "BTCUSDT"}, "perpetual": {"symbol": "BTCUSDT"}},
        "PAXG": {"spot": {"symbol": "PAXGUSDT"}}}}
    default = Config.from_asset_catalog(catalog)
    assert [a.symbol for a in default.assets] == ["BTC:spot", "PAXG:spot"]
    cfg = Config.from_asset_catalog(catalog, instruments={"BTC": ("spot", "perpetual")})
    assert len(cfg.assets) == 2
    assert {a.risk_asset for a in cfg.assets} == {"BTC"}
    with pytest.raises(ValueError, match="Unconfigured"):
        Config.from_asset_catalog(catalog, instruments={"PAXG": ("perpetual",)})
    with pytest.raises(ValueError):
        Config.from_asset_catalog(catalog, instruments={"BTC": "spot"})
