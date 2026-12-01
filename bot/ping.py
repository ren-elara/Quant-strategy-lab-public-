"""Append-only signal notifications with console, webhook, and Telegram transports."""
from __future__ import annotations

import json
import os
from pathlib import Path
import re

import yaml


class ConsoleTransport:
    def send(self, record):
        capability = record.get("capability_card_check", {})
        state = capability.get("status", "FAIL") if isinstance(capability, dict) else "FAIL"
        print("SIGNAL "
              f"strategy={record['strategy']} direction={record['direction']} "
              f"regime={record['regime']} size_usd={record['suggested_size_usd']:.2f} "
              f"invalidation={record['invalidation_level']:.8g} "
              f"capability={state} timestamp={record['timestamp']}")


class WebhookTransport:
    """Transport placeholder. No network request is made by this implementation."""

    def __init__(self, url_env="SIGNAL_WEBHOOK_URL"):
        self.url_env = _env_name(url_env)

    def send(self, record):
        raise NotImplementedError("Webhook transport is configured as a placeholder")


class TelegramTransport:
    """Transport placeholder. No network request is made by this implementation."""

    def __init__(self, token_env="TELEGRAM_BOT_TOKEN", chat_id_env="TELEGRAM_CHAT_ID"):
        self.token_env, self.chat_id_env = _env_name(token_env), _env_name(chat_id_env)

    def send(self, record):
        raise NotImplementedError("Telegram transport is configured as a placeholder")


def _env_name(value):
    if not isinstance(value, str) or not re.fullmatch(r"[A-Z][A-Z0-9_]*", value):
        raise ValueError("Transport credentials must be environment-variable names")
    return value


class Notifier:
    """Persist each stable signal id once, then dispatch configured transports."""

    def __init__(self, path, transports=None):
        self.path = Path(path)
        self.transports = list(transports if transports is not None else [ConsoleTransport()])
        self._seen = self._read_seen()

    def _read_seen(self):
        seen = set()
        if not self.path.exists():
            return seen
        with self.path.open(encoding="utf-8") as stream:
            for line in stream:
                try:
                    value = json.loads(line)
                except (json.JSONDecodeError, TypeError):
                    continue
                signal_id = value.get("signal_id") if isinstance(value, dict) else None
                if isinstance(signal_id, str):
                    seen.add(signal_id)
        return seen

    def publish(self, record):
        signal_id = record.get("signal_id")
        if not isinstance(signal_id, str) or not signal_id:
            raise ValueError("Signal record requires a stable signal_id")
        if signal_id in self._seen:
            return False
        encoded = json.dumps(record, sort_keys=True, separators=(",", ":"), allow_nan=False)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as stream:
            stream.write(encoded + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        self._seen.add(signal_id)
        for transport in self.transports:
            transport.send(record)
        return True


def load_notifier(path, config_path=None):
    """Load optional transport flags; console is the only built-in transport."""
    if config_path is None:
        return Notifier(path)
    try:
        config = yaml.safe_load(Path(config_path).expanduser().read_text(encoding="utf-8"))
    except (OSError, UnicodeError, yaml.YAMLError) as exc:
        raise ValueError(f"Cannot load notification config: {exc}") from exc
    if not isinstance(config, dict) or set(config) != {"transports"}:
        raise ValueError("Notification config requires only a transports mapping")
    entries = config["transports"]
    if not isinstance(entries, dict) or set(entries) - {"console", "webhook", "telegram"}:
        raise ValueError("Unknown notification transport")
    transports = []
    console = entries.get("console", {"enabled": True})
    if not isinstance(console, dict) or set(console) != {"enabled"} or type(console["enabled"]) is not bool:
        raise ValueError("console transport requires a boolean enabled field")
    if console["enabled"]:
        transports.append(ConsoleTransport())
    webhook = entries.get("webhook", {"enabled": False, "url_env": "SIGNAL_WEBHOOK_URL"})
    if not isinstance(webhook, dict) or set(webhook) != {"enabled", "url_env"} or type(webhook["enabled"]) is not bool:
        raise ValueError("webhook transport requires enabled and url_env fields")
    if webhook["enabled"]:
        transports.append(WebhookTransport(webhook["url_env"]))
    telegram = entries.get("telegram", {"enabled": False, "token_env": "TELEGRAM_BOT_TOKEN",
                                          "chat_id_env": "TELEGRAM_CHAT_ID"})
    if (not isinstance(telegram, dict) or set(telegram) != {"enabled", "token_env", "chat_id_env"}
            or type(telegram["enabled"]) is not bool):
        raise ValueError("telegram transport requires enabled, token_env, and chat_id_env fields")
    if telegram["enabled"]:
        transports.append(TelegramTransport(telegram["token_env"], telegram["chat_id_env"]))
    return Notifier(path, transports)
