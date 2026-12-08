"""Configuration loading and validation.

A stack is one TOML document. Everything the gate needs to know lives in it:
CPU tiers, per-service policies and how to probe busy-ness. stdlib only
(``tomllib``), so a checkout is the whole installation.
"""

from __future__ import annotations

import re
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

POLICIES = ("always", "shared", "idle", "nightly", "on-demand")
CPU_TIERS = ("latency", "batch")
PROBE_KINDS = ("command", "http", "port")

_WINDOW_RE = re.compile(r"^([01]\d|2[0-3]):[0-5]\d-([01]\d|2[0-3]):[0-5]\d$")


class ConfigError(ValueError):
    """Raised for any invalid or inconsistent stack configuration."""


@dataclass
class Probe:
    """How to decide, on one poll, whether a service is busy."""

    kind: str
    cmd: str | None = None          # command: shell command to run
    url: str | None = None          # http: URL to GET
    host: str | None = None         # port: TCP host to connect
    port: int | None = None         # port: TCP port to connect
    match: str | None = None        # regex against stdout / response body
    busy_when: str = "exit0"        # see _BUSY_WHEN docs below
    timeout_seconds: float = 5.0

    # busy_when vocabulary
    #   command:  exit0 (default) | exit-nonzero | match | stdout-gt:<N>
    #   http:     status (default: 2xx/3xx means busy) | match
    #   port:     (not used; an open port means busy)

    def validate(self, where: str) -> None:
        if self.kind not in PROBE_KINDS:
            raise ConfigError(f"{where}: probe kind {self.kind!r}, expected one of {PROBE_KINDS}")
        if self.timeout_seconds <= 0:
            raise ConfigError(f"{where}: probe timeout must be > 0")
        if self.kind == "command":
            if not self.cmd:
                raise ConfigError(f"{where}: command probe needs 'cmd'")
            when = self.busy_when
            if when == "match" and not self.match:
                raise ConfigError(f"{where}: busy_when 'match' needs 'match'")
            if when.startswith("stdout-gt:"):
                rest = when[len("stdout-gt:"):]
                if not rest.isdigit():
                    raise ConfigError(f"{where}: busy_when 'stdout-gt:' needs a number, got {when!r}")
        elif self.kind == "http":
            if not self.url:
                raise ConfigError(f"{where}: http probe needs 'url'")
            if self.busy_when == "match" and not self.match:
                raise ConfigError(f"{where}: busy_when 'match' needs 'match'")
        elif self.kind == "port":
            if not self.host or not self.port:
                raise ConfigError(f"{where}: port probe needs 'host' and 'port'")


@dataclass
class Service:
    """One model service the stack schedules. Never more than a declaration."""

    name: str
    policy: str
    cpu: str | None = None              # latency | batch | None (unpinned)
    start_cmd: str | None = None        # how to launch it (installer makes a unit from it)
    stop_cmd: str | None = None         # how to stop it (default: stop the unit)
    unit: str | None = None             # pre-existing systemd unit to manage instead
    busy_probe: Probe | None = None     # while busy, gate blocks idle/nightly services
    on_busy: str | None = None          # hook run when the gate turns busy (shared services)
    on_idle: str | None = None          # hook run when the gate turns idle
    windows: list[str] = field(default_factory=list)  # nightly: "HH:MM-HH:MM" ranges

    @property
    def managed_by_gate(self) -> bool:
        """True for policies the gate starts/stops or hooks on transitions."""
        return self.policy in ("shared", "idle", "nightly")

    def validate(self, where: str) -> None:
        if self.policy not in POLICIES:
            raise ConfigError(f"{where}: policy {self.policy!r}, expected one of {POLICIES}")
        if self.cpu is not None and self.cpu not in CPU_TIERS:
            raise ConfigError(f"{where}: cpu {self.cpu!r}, expected one of {CPU_TIERS} or omit it")
        if self.busy_probe is not None:
            self.busy_probe.validate(where)
        has_launcher = bool(self.start_cmd or self.unit)
        if self.policy == "always" and not has_launcher:
            raise ConfigError(f"{where}: 'always' service needs 'start_cmd' or 'unit'")
        if self.policy == "idle":
            if not has_launcher and not self.on_idle:
                raise ConfigError(f"{where}: 'idle' service needs 'start_cmd'/'unit' or 'on_idle'")
            if self.on_idle and self.start_cmd:
                raise ConfigError(
                    f"{where}: 'idle' service takes either 'start_cmd'/'unit' (gate starts/stops it) "
                    f"or 'on_idle'/'on_busy' hooks, not both"
                )
        if self.policy == "nightly":
            if not self.windows:
                raise ConfigError(f"{where}: 'nightly' service needs 'windows'")
            for w in self.windows:
                if not _WINDOW_RE.match(w):
                    raise ConfigError(f"{where}: bad window {w!r}, expected \"HH:MM-HH:MM\"")
            if not has_launcher:
                raise ConfigError(f"{where}: 'nightly' service needs 'start_cmd' or 'unit'")
        if self.policy == "shared" and not (self.on_busy or self.on_idle):
            raise ConfigError(
                f"{where}: 'shared' service needs 'on_busy' and/or 'on_idle' "
                f"(it keeps running; hooks free or reclaim its resources)"
            )


@dataclass
class CpuLayout:
    latency_cpus: str | None = None
    batch_cpus: str | None = None

    def validate(self) -> None:
        for label, value in (("latency_cpus", self.latency_cpus), ("batch_cpus", self.batch_cpus)):
            if value is None:
                continue
            if not re.match(r"^[\d,\- ]+$", value):
                raise ConfigError(f"[cpu]: {label} {value!r} is not a CPU list like \"0-15\" or \"0,2,4\"")
        if self.latency_cpus and self.batch_cpus and self.latency_cpus == self.batch_cpus:
            raise ConfigError("[cpu]: latency_cpus and batch_cpus should differ")

    def tier_cpus(self, tier: str) -> str | None:
        return {"latency": self.latency_cpus, "batch": self.batch_cpus}.get(tier)


@dataclass
class GateConfig:
    poll_seconds: float = 10.0
    idle_after_minutes: float = 10.0
    state_file: str = "/tmp/stackctl-state.json"

    def validate(self) -> None:
        if self.poll_seconds <= 0:
            raise ConfigError("[gate]: poll_seconds must be > 0")
        if self.idle_after_minutes < 0:
            raise ConfigError("[gate]: idle_after_minutes must be >= 0")


@dataclass
class TuneConfig:
    swappiness: int | None = None

    def validate(self) -> None:
        if self.swappiness is not None and not 0 <= self.swappiness <= 200:
            raise ConfigError("[tune]: swappiness must be 0-200")


@dataclass
class MonitorConfig:
    """The dashboard (stackctl monitor): gate banner, service cards, meters."""

    enabled: bool = False
    host: str = "127.0.0.1"
    port: int = 8080
    poll_seconds: float = 5.0

    def validate(self) -> None:
        if not 0 <= self.port <= 65535:
            raise ConfigError("[monitor]: port must be 0-65535")
        if self.poll_seconds <= 0:
            raise ConfigError("[monitor]: poll_seconds must be > 0")


@dataclass
class StackConfig:
    name: str = "stack"
    cpu: CpuLayout = field(default_factory=CpuLayout)
    gate: GateConfig = field(default_factory=GateConfig)
    tune: TuneConfig = field(default_factory=TuneConfig)
    monitor: MonitorConfig = field(default_factory=MonitorConfig)
    services: list[Service] = field(default_factory=list)

    # -- derived views ----------------------------------------------------

    def services_named(self, *policies: str) -> list[Service]:
        return [s for s in self.services if s.policy in policies]

    @property
    def gate_inputs(self) -> list[Service]:
        """Services whose busy probe feeds the gate."""
        return [s for s in self.services if s.busy_probe is not None and s.policy in ("always", "shared")]

    def unit_name(self, service: Service) -> str:
        return service.unit or f"stack-{service.name}"

    # -- loading -----------------------------------------------------------

    @classmethod
    def load(cls, path: str | Path) -> "StackConfig":
        path = Path(path)
        try:
            raw = tomllib.loads(path.read_text(encoding="utf-8"))
        except tomllib.TOMLDecodeError as exc:
            raise ConfigError(f"{path}: {exc}") from exc

        cfg = cls()
        stack = raw.get("stack", {})
        cfg.name = str(stack.get("name", path.stem))

        cpu = raw.get("cpu", {})
        cfg.cpu = CpuLayout(
            latency_cpus=cpu.get("latency_cpus"),
            batch_cpus=cpu.get("batch_cpus"),
        )
        cfg.cpu.validate()

        gate = raw.get("gate", {})
        cfg.gate = GateConfig(
            poll_seconds=float(gate.get("poll_seconds", 10.0)),
            idle_after_minutes=float(gate.get("idle_after_minutes", 10.0)),
            state_file=str(gate.get("state_file", "/tmp/stackctl-state.json")),
        )
        cfg.gate.validate()

        tune = raw.get("tune", {})
        cfg.tune = TuneConfig(swappiness=tune.get("swappiness"))
        cfg.tune.validate()

        monitor = raw.get("monitor", {})
        cfg.monitor = MonitorConfig(
            enabled=bool(monitor.get("enabled", False)),
            host=str(monitor.get("host", "127.0.0.1")),
            port=int(monitor.get("port", 8080)),
            poll_seconds=float(monitor.get("poll_seconds", 5.0)),
        )
        cfg.monitor.validate()

        seen: set[str] = set()
        for i, raw_service in enumerate(raw.get("service", raw.get("services", []))):
            where = f"service[{i}] ({raw_service.get('name', '?')})"
            probe_raw = raw_service.get("busy_probe")
            probe = None
            if probe_raw is not None:
                probe = Probe(
                    kind=str(probe_raw.get("kind", "command")),
                    cmd=probe_raw.get("cmd"),
                    url=probe_raw.get("url"),
                    host=probe_raw.get("host"),
                    port=probe_raw.get("port"),
                    match=probe_raw.get("match"),
                    busy_when=str(probe_raw.get("busy_when", "exit0")),
                    timeout_seconds=float(probe_raw.get("timeout_seconds", 5.0)),
                )
            service = Service(
                name=str(raw_service["name"]),
                policy=str(raw_service.get("policy", "on-demand")),
                cpu=raw_service.get("cpu"),
                start_cmd=raw_service.get("start_cmd"),
                stop_cmd=raw_service.get("stop_cmd"),
                unit=raw_service.get("unit"),
                busy_probe=probe,
                on_busy=raw_service.get("on_busy"),
                on_idle=raw_service.get("on_idle"),
                windows=[str(w) for w in raw_service.get("windows", [])],
            )
            if service.name in seen:
                raise ConfigError(f"{where}: duplicate service name {service.name!r}")
            seen.add(service.name)
            service.validate(where)
            cfg.services.append(service)

        if not cfg.services:
            raise ConfigError(f"{path}: no services declared")
        if not any(s.policy == "always" for s in cfg.services):
            raise ConfigError(f"{path}: no 'always' service declared — the gate needs at least one primary")
        return cfg