"""Persistent fail-closed lifecycle for the public-data PAPER runner."""
from enum import Enum
import json
from pathlib import Path

from config.schema import RuntimeConfig
from portfolio.accounting import timestamp
from portfolio.io import atomic_json


class State(str, Enum):
    INIT = "INIT"
    WARMUP = "WARMUP"
    RUNNING = "RUNNING"
    PAUSED = "PAUSED"
    HALTED = "HALTED"


TRANSITIONS = {
    State.INIT: {State.WARMUP, State.PAUSED, State.HALTED},
    State.WARMUP: {State.RUNNING, State.PAUSED, State.HALTED},
    State.RUNNING: {State.PAUSED, State.HALTED},
    State.PAUSED: {State.WARMUP, State.HALTED},
    State.HALTED: set(),
}


class Lifecycle:
    def __init__(self, folder, config=None):
        self.path = Path(folder) / "lifecycle.json"
        self.config = config or RuntimeConfig()
        self.state, self.reason = State.INIT, "startup"
        self.failures, self.healthy_cycles = 0, 0
        self.transitions = []
        if self.path.exists():
            saved = json.loads(self.path.read_text())
            if saved.get("version") != 1:
                raise ValueError("Unsupported lifecycle state")
            self.state, self.reason = State(saved["state"]), saved["reason"]
            self.failures, self.healthy_cycles = saved["failures"], saved["healthy_cycles"]
            self.transitions = saved["transitions"]
            if type(self.failures) is not int or self.failures < 0 or type(self.healthy_cycles) is not int or self.healthy_cycles < 0:
                raise ValueError("Invalid lifecycle counters")

    def save(self):
        atomic_json(self.path, {"version": 1, "state": self.state.value, "reason": self.reason,
                              "failures": self.failures, "healthy_cycles": self.healthy_cycles,
                              "transitions": self.transitions})

    def transition(self, target, at, reason):
        target = State(target)
        if target == self.state:
            return
        if target not in TRANSITIONS[self.state]:
            raise ValueError(f"Invalid lifecycle transition {self.state.value} -> {target.value}")
        self.transitions.append({"timestamp": timestamp(at), "from": self.state.value,
                                 "to": target.value, "reason": reason})
        self.state, self.reason = target, reason
        if target in (State.WARMUP, State.PAUSED):
            self.healthy_cycles = 0
        self.save()

    def begin(self, at, *, kill_switch=False):
        if kill_switch:
            self.transition(State.HALTED, at, "kill-switch")
        elif self.state == State.INIT or self.state == State.PAUSED and self.reason in ("data-error", "stale-data", "shutdown"):
            self.transition(State.WARMUP, at, "startup-or-reconnect")

    def healthy(self, at, freshness_seconds):
        if freshness_seconds is None or freshness_seconds > self.config.stale_after_seconds or freshness_seconds < 0:
            if self.state != State.HALTED:
                self.transition(State.PAUSED, at, "stale-data")
            return
        self.failures = 0
        if self.state == State.WARMUP:
            self.healthy_cycles += 1
            if self.healthy_cycles >= self.config.warmup_cycles:
                self.transition(State.RUNNING, at, "warmup-complete")
        self.save()

    def failed(self, at):
        self.failures += 1
        if self.state != State.HALTED:
            self.transition(State.PAUSED, at, "data-error")
        self.save()

    @property
    def backoff_seconds(self):
        # Saturating exponent avoids overflow after a prolonged outage.
        return min(self.config.reconnect_max_seconds,
                   self.config.reconnect_initial_seconds * 2 ** min(max(self.failures - 1, 0), 60))

    def resume(self, at):
        self.transition(State.WARMUP, at, "operator-resume")

    def shutdown(self, at):
        if self.state != State.HALTED:
            self.transition(State.PAUSED, at, "shutdown")
        self.save()
