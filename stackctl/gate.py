"""The gate daemon: decides who runs when, and nothing else.

Model:

* every ``always``/``shared`` service may carry a busy probe;
* the gate is **busy** the instant any probe says busy, and turns **idle** only
  after every probe has been quiet for ``idle_after_minutes`` straight;
* ``idle`` services are started when the gate goes idle, stopped when it goes busy;
* ``nightly`` services ignore the gate and follow their own time windows — they
  are for work whose schedule you already know (trainings, big batch parses);
* ``shared`` services keep running; on transitions the gate fires their
  ``on_busy`` / ``on_idle`` hooks (think: ComfyUI ``/free``).

Probes that fail count as busy: when in doubt, protect the primary.
"""

from __future__ import annotations

import json
import logging
import subprocess
import time
from datetime import datetime
from pathlib import Path

from .config import Service, StackConfig
from .probe import run_probe

log = logging.getLogger(__name__)

GATE_IDLE = "idle"
GATE_BUSY = "busy"
GATE_UNKNOWN = "unknown"


def in_window(now: datetime, window: str) -> bool:
    """\"HH:MM-HH:MM\" membership; ranges that cross midnight work ("22:00-06:00")."""
    start_s, end_s = window.split("-")
    sh, sm = map(int, start_s.split(":"))
    eh, em = map(int, end_s.split(":"))
    minutes = now.hour * 60 + now.minute
    start, end = sh * 60 + sm, eh * 60 + em
    if start <= end:
        return start <= minutes < end
    return minutes >= start or minutes < end


def in_any_window(now: datetime, windows: list[str]) -> bool:
    return any(in_window(now, w) for w in windows)


class GateDaemon:
    def __init__(
        self,
        cfg: StackConfig,
        *,
        probe=run_probe,
        run_action=None,
        wallclock: callable = datetime.now,
        sleep: callable = time.sleep,
    ) -> None:
        self.cfg = cfg
        self._probe = probe
        self._run_action = run_action or self._shell_action
        self._wallclock = wallclock
        self._sleep = sleep
        self.gate_state = GATE_UNKNOWN
        self._quiet_since: float | None = None
        self._started: set[str] = set()          # units this gate started itself
        self._night_started: set[str] = set()    # units this gate started for a window
        self._window_was_open: dict[str, bool] = {}
        self.last_busy: list[str] = []
        self._previous_state = GATE_UNKNOWN

    # -- actions -----------------------------------------------------------

    def _shell_action(self, cmd: str) -> None:
        log.info("action: %s", cmd)
        result = subprocess.run(["/bin/sh", "-c", cmd], capture_output=True, text=True, check=False)  # noqa: S602
        if result.returncode != 0:
            log.warning("action failed (%s): %s", result.returncode, result.stderr.strip())

    def _systemctl(self, verb: str, unit: str) -> str:
        return f"systemctl --no-block {verb} {unit}"

    def _has_launcher(self, service: Service) -> bool:
        return bool(service.start_cmd or service.unit)

    def _start(self, service: Service, tracking: set[str]) -> None:
        unit = self.cfg.unit_name(service)
        self._run_action(self._systemctl("start", unit))
        tracking.add(unit)
        log.info("gate: started %s (%s)", unit, service.name)

    def _stop(self, service: Service, tracking: set[str]) -> None:
        unit = self.cfg.unit_name(service)
        self._run_action(service.stop_cmd or self._systemctl("stop", unit))
        tracking.discard(unit)
        log.info("gate: stopped %s (%s)", unit, service.name)

    # -- one iteration -----------------------------------------------------

    def tick(self) -> None:
        now = self._wallclock()

        # 1. probes
        self.last_busy = [s.name for s in self.cfg.gate_inputs if self._probe(s.busy_probe)]
        any_busy = bool(self.last_busy)

        # 2. gate state with hysteresis
        if any_busy:
            if self.gate_state != GATE_BUSY:
                log.info("gate: BUSY (%s)", ", ".join(self.last_busy))
            self.gate_state = GATE_BUSY
            self._quiet_since = None
        else:
            if self._quiet_since is None:
                self._quiet_since = time.monotonic()
            elif time.monotonic() - self._quiet_since >= self.cfg.gate.idle_after_minutes * 60:
                if self.gate_state != GATE_IDLE:
                    log.info("gate: IDLE after %s min quiet", self.cfg.gate.idle_after_minutes)
                self.gate_state = GATE_IDLE
        was = self._previous_state
        self._previous_state = self.gate_state

        # 3. transitions -> shared service hooks
        if was in (GATE_IDLE, GATE_BUSY) and was != self.gate_state:
            for service in self.cfg.services_named("shared"):
                hook = service.on_busy if self.gate_state == GATE_BUSY else service.on_idle
                if hook:
                    self._run_action(hook)

        # 4. idle services: either a unit the gate starts/stops, or hook-based
        #    (an idle service with only on_idle/on_busy hooks, e.g. a job runner)
        for service in self.cfg.services_named("idle"):
            unit = self.cfg.unit_name(service)
            if not self._has_launcher(service):
                if self.gate_state == GATE_IDLE and unit not in self._started:
                    if service.on_idle:
                        self._run_action(service.on_idle)
                    self._started.add(unit)
                elif self.gate_state != GATE_IDLE and unit in self._started:
                    if service.on_busy:
                        self._run_action(service.on_busy)
                    self._started.discard(unit)
                continue
            if self.gate_state == GATE_IDLE and unit not in self._started:
                self._start(service, self._started)
            elif self.gate_state != GATE_IDLE and unit in self._started:
                self._stop(service, self._started)

        # 5. nightly services (independent of gate state)
        for service in self.cfg.services_named("nightly"):
            unit = self.cfg.unit_name(service)
            open_now = in_any_window(now, service.windows)
            if open_now and not self._window_was_open.get(service.name):
                if unit not in self._night_started:
                    self._start(service, self._night_started)
            elif not open_now and self._window_was_open.get(service.name):
                if unit in self._night_started:
                    self._stop(service, self._night_started)
            self._window_was_open[service.name] = open_now

        self._write_state(now)

    def _write_state(self, now: datetime) -> None:
        state = {
            "stack": self.cfg.name,
            "ts": now.isoformat(timespec="seconds"),
            "gate": self.gate_state,
            "busy": self.last_busy,
            "started_by_gate": sorted(self._started | self._night_started),
        }
        try:
            path = Path(self.cfg.gate.state_file)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
        except OSError as exc:
            log.warning("could not write state file: %s", exc)

    # -- loop ---------------------------------------------------------------

    def run(self) -> None:
        log.info(
            "gate up: %d service(s), poll %ss, idle after %s min",
            len(self.cfg.services), self.cfg.gate.poll_seconds, self.cfg.gate.idle_after_minutes,
        )
        while True:
            try:
                self.tick()
            except Exception:  # noqa: BLE001 — the gate must survive anything
                log.exception("tick failed")
            self._sleep(self.cfg.gate.poll_seconds)