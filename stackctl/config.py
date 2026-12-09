"""Configuration loading and validation.

A stack is one TOML document. Everything the gate needs to know lives in it:
CPU tiers, per-service policies and how to probe busy-ness. stdlib only
(``tomllib``), so a checkout is the whole installation.
"""

from __future__ import annotations

import datetime
import re
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

POLICIES = ("always", "shared", "idle", "nightly", "on-demand")
CPU_TIERS = ("latency", "batch")


def _parse_gpus(raw, where: str) -> list[int] | None:
    """gpus = \"0,1\" or gpus = [0, 1] -> [0, 1]; None when undeclared."""
    if raw is None:
        return None
    if isinstance(raw, str):
        parts = [p for p in raw.replace(" ", "").split(",") if p]
    elif isinstance(raw, list):
        parts = [str(x) for x in raw]
    else:
        raise ConfigError(f"{where}: gpus must be a string like \"0,1\" or a list")
    out = []
    for p in parts:
        try:
            out.append(int(p))
        except ValueError:
            raise ConfigError(f"{where}: gpu id {p!r} is not a number") from None
    return out or None
PROBE_KINDS = ("command", "http", "port")

# fields a multi-instance declaration may template with {instance} / {port}
_TEMPLATE_FIELDS = ("start_cmd", "stop_cmd", "on_busy", "on_idle")
_DISPATCH_TEMPLATE_FIELDS = ("url", "done_url", "start_cmd", "ready_url", "cmd")


def _substitute(text: str | None, service: "Service", instance: int) -> str | None:
    """{instance} → the clone's index; {port} → port_base + index. A {port}
    without port_base was rejected at validation, so this never guesses."""
    if not text or ("{instance}" not in text and "{port}" not in text):
        return text
    out = text.replace("{instance}", str(instance))
    if "{port}" in text:
        out = out.replace("{port}", str(service.port_base + instance))
    return out


def expand_service(service: "Service") -> list:
    """The service as it runs: identity when instances = 1 (same object —
    no behavioral drift for the common case), else one clone per instance.
    Clones template their commands and unit names and share the rest; the
    gateway balances across them because they keep one service name."""
    if service.instances <= 1:
        return [service]
    import copy as _copy
    out = []
    for i in range(service.instances):
        clone = _copy.copy(service)
        clone.instance = i
        clone.clone = True
        for attr in _TEMPLATE_FIELDS:
            setattr(clone, attr, _substitute(getattr(clone, attr), service, i))
        clone.unit = (_substitute(service.unit, service, i) if service.unit
                      else f"stack-{service.name}-{i}")
        if service.dispatch is not None:
            d = _copy.copy(service.dispatch)
            for attr in _DISPATCH_TEMPLATE_FIELDS:
                setattr(d, attr, _substitute(getattr(d, attr), service, i))
            clone.dispatch = d
        out.append(clone)
    return out

_WINDOW_RE = re.compile(r"^(?:(\d{4}-\d{2}-\d{2}) )?([01]\d|2[0-3]):([0-5]\d)-([01]\d|2[0-3]):([0-5]\d)$")


class ConfigError(ValueError):
    """Raised for any invalid or inconsistent stack configuration."""


def _parse_window(window: str, where: str) -> tuple[str | None, int, int]:
    """Validate a window and return (date | None, start_minutes, end_minutes).

    The bare "HH:MM-HH:MM" form recurs daily. A date-prefixed
    "YYYY-MM-DD HH:MM-HH:MM" reserves exactly ONE night: it opens at that
    calendar date's start time and closes at the end time — the following
    day when the range crosses midnight. The endpoint is exclusive.
    """
    m = _WINDOW_RE.fullmatch(window or "")
    if not m:
        raise ConfigError(f"{where}: {window!r}, expected 'HH:MM-HH:MM' or 'YYYY-MM-DD HH:MM-HH:MM'")
    date_s = m.group(1)
    if date_s is not None:
        try:
            datetime.date.fromisoformat(date_s)
        except ValueError:
            raise ConfigError(f"{where}: {window!r} — no such date") from None
    h1, m1, h2, m2 = (int(g) for g in m.groups()[1:])
    if h1 > 23 or h2 > 23 or m1 > 59 or m2 > 59:
        raise ConfigError(f"{where}: {window!r} out of clock range")
    return date_s, h1 * 60 + m1, h2 * 60 + m2


def window_holds(window: str, now) -> bool:
    """True while wall-clock `now` (a datetime) falls inside a reservation
    window. The bare form recurs daily; a date-prefixed form holds exactly
    that one night — midnight-crossing ends on the following calendar day."""
    date_s, start, end = _parse_window(window, "window")
    if date_s is None:
        t = now.hour * 60 + now.minute
        if start <= end:
            return start <= t < end
        return t >= start or t < end
    d = datetime.date.fromisoformat(date_s)
    opens = datetime.datetime.combine(d, datetime.time(start // 60, start % 60))
    closes_day = d if end > start else d + datetime.timedelta(days=1)
    closes = datetime.datetime.combine(closes_day, datetime.time(end // 60, end % 60))
    return opens <= now < closes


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
class MetricsSpec:
    """Read-only live number for the monitor card (e.g. a service's own queue)."""

    url: str
    queue_path: str = ""            # dotted JSON path; a list yields its length, an int its value
    label: str = "queued"

    def validate(self, where: str) -> None:
        if not self.url.startswith(("http://", "https://")):
            raise ConfigError(f"{where}: metrics url must be http(s)")
        if not self.queue_path:
            raise ConfigError(f"{where}: metrics needs 'queue_path'")


@dataclass
class RelationsSpec:
    """Static, human-written facts shown on the card: who this can coexist with."""

    coexists_with: str | None = None
    note: str | None = None
    blocks: list[str] | None = None    # services that must be stopped before this one runs


@dataclass
class ServeSpec:
    """Expose this service through the /v1/jobs gateway."""

    when: str = "any"               # any | idle (dispatch only while the gate is idle)
    avg_job_seconds: float = 60.0   # default ETA guess, refined by measurement
    max_parallel: int = 1
    min_free_gib: float | None = None  # admission: free VRAM needed on ONE card before a job may dispatch
    min_free_gib_total: float | None = None  # admission: free VRAM summed across its cards (splittable models)
    idle_unload_seconds: float | None = None  # backup duty: self-stop once this quiet after drain
    window: str | None = None          # reservation window "HH:MM-HH:MM": while this queue is
                                       # non-empty, other served services wait their turn
    description: str | None = None  # one-liner shown by /api/docs and /docs

    def validate(self, where: str) -> None:
        if self.when not in ("any", "idle"):
            raise ConfigError(f"{where}: serve.when {self.when!r}, expected 'any' or 'idle'")
        if self.avg_job_seconds <= 0:
            raise ConfigError(f"{where}: serve.avg_job_seconds must be > 0")
        if self.max_parallel < 1:
            raise ConfigError(f"{where}: serve.max_parallel must be >= 1")
        if self.min_free_gib is not None and self.min_free_gib <= 0:
            raise ConfigError(f"{where}: serve.min_free_gib must be > 0")
        if self.min_free_gib_total is not None and self.min_free_gib_total <= 0:
            raise ConfigError(f"{where}: serve.min_free_gib_total must be > 0")
        if self.idle_unload_seconds is not None and self.idle_unload_seconds <= 0:
            raise ConfigError(f"{where}: serve.idle_unload_seconds must be > 0")
        if self.window is not None:
            _parse_window(self.window, f"{where}: serve.window")


@dataclass
class DispatchSpec:
    """How the gateway hands one job to the service and detects completion."""

    kind: str = "http"              # http | command
    url: str | None = None          # http: POST target; payload becomes the request body
    wrap: str | None = None         # http: wrap the payload body in this field (ComfyUI needs {"prompt": ...})
    id_field: str | None = None     # http: response field identifying the job
    done_url: str | None = None     # http: polled with {id} substituted
    done_match: str | None = None   # substring meaning "done" in the done_url body
    fail_match: str | None = None   # substring meaning "failed"
    cmd: str | None = None          # command: run with the payload JSON on stdin; done = exit 0
    start_cmd: str | None = None    # run before dispatch when the unit is not active
    ready_url: str | None = None    # http: polled until it answers, proving the service is up
    ready_match: str | None = None  # substring the ready_url body must contain (e.g. '"loaded": true')
    ready_timeout: float = 600.0    # seconds to wait for ready_url before failing the job
    example: str | None = None      # example payload JSON, shown verbatim by /docs

    def validate(self, where: str) -> None:
        if self.kind == "http":
            if not self.url or not self.id_field or not self.done_url:
                raise ConfigError(
                    f"{where}: http dispatch needs 'url', 'id_field' and 'done_url'"
                )
            if self.start_cmd and not self.ready_url:
                raise ConfigError(f"{where}: start_cmd needs 'ready_url' to know when boot finished")
            if self.ready_match and not self.ready_url:
                raise ConfigError(f"{where}: ready_match needs 'ready_url' to match against")
        elif self.kind == "command":
            if not self.cmd:
                raise ConfigError(f"{where}: command dispatch needs 'cmd'")
        else:
            raise ConfigError(f"{where}: dispatch kind {self.kind!r}, expected http or command")


@dataclass
class Service:
    """One model service the stack schedules. Never more than a declaration."""

    name: str
    policy: str
    cpu: str | None = None              # latency | batch | None (unpinned)
    gpus: list[int] | None = None       # which GPUs this service runs on, e.g. [0, 1]
    gpus_auto: bool = False              # gpus = "auto": the roomiest card per job picks itself
    vram_gib: float | None = None       # declared working VRAM footprint (sum over its gpus), GiB
    start_cmd: str | None = None        # how to launch it (installer makes a unit from it)
    stop_cmd: str | None = None         # how to stop it (default: stop the unit)
    unit: str | None = None             # pre-existing systemd unit to manage instead
    busy_probe: Probe | None = None     # while busy, gate blocks idle/nightly services
    on_busy: str | None = None          # hook run when the gate turns busy (shared services)
    on_idle: str | None = None          # hook run when the gate turns idle
    windows: list[str] = field(default_factory=list)  # nightly: "HH:MM-HH:MM" ranges
    instances: int = 1               # > 1: N templated clones, units stack-<name>-<i>
    port_base: int | None = None     # base port; {port} in any command renders port_base + instance
    instance: int | None = None      # set on expanded clones only — never in config
    clone: bool = False               # True on expanded clones (stackctl renders their units)
    metrics: MetricsSpec | None = None
    relations: RelationsSpec | None = None
    serve: ServeSpec | None = None
    dispatch: DispatchSpec | None = None

    @property
    def managed_by_gate(self) -> bool:
        """True for policies the gate starts/stops or hooks on transitions."""
        return self.policy in ("shared", "idle", "nightly")

    def validate(self, where: str) -> None:
        if self.instances < 1:
            raise ConfigError(f"{where}: {self.name!r}: instances must be >= 1")
        if self.port_base is not None and self.port_base + self.instances - 1 > 65535:
            raise ConfigError(f"{where}: {self.name!r}: port_base {self.port_base} runs off the port space")
        texts = [self.start_cmd, self.stop_cmd, self.unit, self.on_busy, self.on_idle]
        if self.dispatch is not None:
            texts += [self.dispatch.url, self.dispatch.done_url, self.dispatch.start_cmd,
                      self.dispatch.ready_url, self.dispatch.cmd]
        if self.port_base is None and any("{port}" in t for t in texts if t):
            raise ConfigError(f"{where}: {self.name!r} uses {{port}} without declaring 'port_base'")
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
            if not has_launcher and not (self.vram_gib and self.gpus):
                # a pure reservation holds its room on paper: windows +
                # vram_gib + gpus is a declaration enough — it never runs,
                # it only keeps placement honest during the window
                raise ConfigError(f"{where}: 'nightly' service needs 'start_cmd' or 'unit'")
        if self.policy == "shared" and not (self.on_busy or self.on_idle):
            raise ConfigError(
                f"{where}: 'shared' service needs 'on_busy' and/or 'on_idle' "
                f"(it keeps running; hooks free or reclaim its resources)"
            )
        if self.metrics is not None:
            self.metrics.validate(where)
        if self.serve is not None:
            self.serve.validate(where)
            if self.dispatch is None:
                raise ConfigError(f"{where}: 'serve' needs a 'dispatch' section")
        if self.dispatch is not None and self.serve is None:
            raise ConfigError(f"{where}: 'dispatch' without 'serve' does nothing — add [service.serve]")
        if self.dispatch is not None:
            self.dispatch.validate(where)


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
class ServeDaemonConfig:
    """The unified endpoint: gateway (/v1/jobs) + monitor page on one port."""

    enabled: bool = False
    host: str = "127.0.0.1"
    port: int = 8080
    tick_seconds: float = 2.0

    def validate(self) -> None:
        if not 0 <= self.port <= 65535:
            raise ConfigError("[serve]: port must be 0-65535")
        if self.tick_seconds <= 0:
            raise ConfigError("[serve]: tick_seconds must be > 0")


@dataclass
class StackConfig:
    name: str = "stack"
    cpu: CpuLayout = field(default_factory=CpuLayout)
    gate: GateConfig = field(default_factory=GateConfig)
    tune: TuneConfig = field(default_factory=TuneConfig)
    monitor: MonitorConfig = field(default_factory=MonitorConfig)
    serve: ServeDaemonConfig = field(default_factory=ServeDaemonConfig)
    services: list[Service] = field(default_factory=list)

    # -- derived views ----------------------------------------------------

    def services_named(self, *policies: str) -> list[Service]:
        return [s for s in self.services if s.policy in policies]

    @property
    def gate_inputs(self) -> list[Service]:
        """Services whose busy probe feeds the gate."""
        return [s for s in self.services if s.busy_probe is not None and s.policy in ("always", "shared")]

    @property
    def served(self) -> list[Service]:
        """Services exposed through the /v1/jobs gateway."""
        return [s for s in self.services if s.serve is not None]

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

        serve = raw.get("serve", {})
        cfg.serve = ServeDaemonConfig(
            enabled=bool(serve.get("enabled", False)),
            host=str(serve.get("host", "127.0.0.1")),
            port=int(serve.get("port", 8080)),
            tick_seconds=float(serve.get("tick_seconds", 2.0)),
        )
        cfg.serve.validate()

        seen: set[str] = set()
        services_raw = list(raw.get("service", raw.get("services", [])))
        sources = [(rs, f"{path.name}: ") for rs in services_raw]
        include_dir = (raw.get("include") or {}).get("dir")
        if include_dir:
            # service fragments: adding a service is dropping a TOML in a
            # directory, not editing the monolith. Fragments carry only
            # [[service]] blocks; gate/serve/monitor stay in the main file.
            directory = (path.parent / str(include_dir)).resolve()
            if not directory.is_dir():
                raise ConfigError(f"{path}: [include] dir {include_dir!r} does not exist")
            for frag in sorted(directory.glob("*.toml")):
                try:
                    frag_raw = tomllib.loads(frag.read_text(encoding="utf-8"))
                except tomllib.TOMLDecodeError as exc:
                    raise ConfigError(f"{frag}: {exc}") from exc
                for rs in frag_raw.get("service", frag_raw.get("services", [])):
                    sources.append((dict(rs), f"{frag.name}: "))

        for i, (raw_service, origin) in enumerate(sources):
            where = f"{origin}service[{i}] ({raw_service.get('name', '?')})"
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
            metrics_raw = raw_service.get("metrics")
            metrics = MetricsSpec(
                url=str(metrics_raw.get("url", "")),
                queue_path=str(metrics_raw.get("queue_path", "")),
                label=str(metrics_raw.get("label", "queued")),
            ) if metrics_raw is not None else None
            relations_raw = raw_service.get("relations")
            blocks_raw = relations_raw.get("blocks") if relations_raw else None
            blocks = None
            if blocks_raw is not None:
                blocks = [blocks_raw] if isinstance(blocks_raw, str) else [str(b) for b in blocks_raw]
            relations = RelationsSpec(
                coexists_with=relations_raw.get("coexists_with"),
                note=relations_raw.get("note"),
                blocks=blocks,
            ) if relations_raw is not None else None
            serve_raw = raw_service.get("serve")
            serve_spec = ServeSpec(
                when=str(serve_raw.get("when", "any")),
                avg_job_seconds=float(serve_raw.get("avg_job_seconds", 60.0)),
                max_parallel=int(serve_raw.get("max_parallel", 1)),
                min_free_gib=float(serve_raw["min_free_gib"]) if serve_raw.get("min_free_gib") is not None else None,
                min_free_gib_total=float(serve_raw["min_free_gib_total"]) if serve_raw.get("min_free_gib_total") is not None else None,
                idle_unload_seconds=float(serve_raw["idle_unload_seconds"]) if serve_raw.get("idle_unload_seconds") is not None else None,
                window=serve_raw.get("window"),
                description=serve_raw.get("description"),
            ) if serve_raw is not None else None
            dispatch_raw = raw_service.get("dispatch")
            dispatch = DispatchSpec(
                kind=str(dispatch_raw.get("kind", "http")),
                url=dispatch_raw.get("url"),
                wrap=dispatch_raw.get("wrap"),
                id_field=dispatch_raw.get("id_field"),
                done_url=dispatch_raw.get("done_url"),
                done_match=dispatch_raw.get("done_match"),
                fail_match=dispatch_raw.get("fail_match"),
                cmd=dispatch_raw.get("cmd"),
                start_cmd=dispatch_raw.get("start_cmd"),
                ready_url=dispatch_raw.get("ready_url"),
                ready_match=dispatch_raw.get("ready_match"),
                ready_timeout=float(dispatch_raw.get("ready_timeout", 600.0)),
                example=dispatch_raw.get("example"),
            ) if dispatch_raw is not None else None
            gpus_raw = raw_service.get("gpus")
            gpus_auto = isinstance(gpus_raw, str) and gpus_raw.strip() == "auto"
            service = Service(
                name=str(raw_service["name"]),
                policy=str(raw_service.get("policy", "on-demand")),
                cpu=raw_service.get("cpu"),
                gpus=None if gpus_auto else _parse_gpus(gpus_raw, where),
                gpus_auto=gpus_auto,
                instances=int(raw_service.get("instances", 1)),
                port_base=int(raw_service["port_base"]) if raw_service.get("port_base") is not None else None,
                vram_gib=float(raw_service["vram_gib"]) if raw_service.get("vram_gib") is not None else None,
                start_cmd=raw_service.get("start_cmd"),
                stop_cmd=raw_service.get("stop_cmd"),
                unit=raw_service.get("unit"),
                busy_probe=probe,
                on_busy=raw_service.get("on_busy"),
                on_idle=raw_service.get("on_idle"),
                windows=[str(w) for w in raw_service.get("windows", [])],
                metrics=metrics,
                relations=relations,
                serve=serve_spec,
                dispatch=dispatch,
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
        names = {s.name for s in cfg.services}
        seen_names: set[str] = set()
        for s in cfg.services:
            if s.name in seen_names:
                raise ConfigError(f"{path}: duplicate service name {s.name!r} — include fragment collision?")
            seen_names.add(s.name)
        for s in cfg.services:
            if s.relations is not None and s.relations.blocks:
                for b in s.relations.blocks:
                    if b not in names:
                        raise ConfigError(f"{where}: {s.name!r} blocks unknown service {b!r}")
            if s.gpus is not None and any(g < 0 for g in s.gpus):
                raise ConfigError(f"{where}: {s.name!r} declares a negative gpu id")
            if s.vram_gib is not None and s.vram_gib <= 0:
                raise ConfigError(f"{where}: {s.name!r} declares a non-positive vram_gib")
        if cfg.serve.enabled and not cfg.served:
            raise ConfigError("[serve]: enabled but no service declares [service.serve]")
        return cfg