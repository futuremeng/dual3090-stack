"""The dashboard: one page with the gate banner, per-policy service cards and meters.

``stackctl monitor`` serves it; ``[monitor] enabled = true`` installs it as a
unit. Everything the page shows comes from a JSON snapshot the collector
refreshes in a background thread — the page itself is one static HTML file
with no dependencies, polling ``/api/status``.

The collector is read-only: it never starts, stops or hooks anything. That is
the gate's job.
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

from .config import StackConfig
from .probe import run_probe

log = logging.getLogger(__name__)

HTML_PATH = Path(__file__).with_name("monitor.html")


class Collector:
    def __init__(self, cfg: StackConfig, *, user: bool = True, probe=run_probe, run=None, meminfo_path: str = "/proc/meminfo") -> None:
        self.cfg = cfg
        self.user = user
        self._probe = probe
        self._run = run
        self.meminfo_path = meminfo_path

    # -- sources -----------------------------------------------------------

    def _systemctl(self, *args: str) -> str:
        argv = ["systemctl", *(["--user"] if self.user else []), *args]
        if self._run:
            return self._run(argv)
        result = subprocess.run(argv, capture_output=True, text=True, check=False)  # noqa: S603
        if result.returncode != 0:
            raise RuntimeError(result.stderr.strip() or " ".join(argv))
        return result.stdout

    def unit_state(self, unit: str) -> dict:
        try:
            out = self._systemctl("show", unit, "-p", "LoadState", "-p", "ActiveState", "--value")
        except Exception:  # noqa: BLE001 — a dead systemctl must not kill the page
            return {"installed": False, "active": False}
        lines = out.strip().splitlines()
        load = lines[0] if lines else "not-found"
        active = lines[1] if len(lines) > 1 else "inactive"
        return {"installed": load == "loaded", "active": active == "active"}

    def gpu(self) -> list[dict]:
        argv = [
            "nvidia-smi",
            "--query-gpu=index,name,memory.used,memory.total,utilization.gpu",
            "--format=csv,noheader,nounits",
        ]
        try:
            out = self._run(argv) if self._run else subprocess.run(argv, capture_output=True, text=True, check=False).stdout  # noqa: S603
        except Exception:  # noqa: BLE001
            return []
        rows = []
        for line in out.strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 5:
                try:
                    rows.append({"index": int(parts[0]), "name": parts[1], "used_mib": int(parts[2]), "total_mib": int(parts[3]), "util_pct": int(parts[4])})
                except ValueError:
                    continue
        return rows

    def memory(self) -> dict:
        try:
            text = Path(self.meminfo_path).read_text(encoding="utf-8")
        except OSError:
            return {}
        wanted = {"MemTotal": "mem_total_bytes", "MemAvailable": "mem_available_bytes", "SwapTotal": "swap_total_bytes", "SwapFree": "swap_free_bytes"}
        out = {}
        for line in text.splitlines():
            key, _, rest = line.partition(":")
            key = key.strip()
            if key in wanted and rest.strip():
                out[wanted[key]] = int(rest.strip().split()[0]) * 1024
        return out

    # -- snapshot ------------------------------------------------------------

    def collect(self) -> dict:
        snapshot: dict = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
        try:
            snapshot["gate"] = json.loads(Path(self.cfg.gate.state_file).read_text(encoding="utf-8"))
        except OSError:
            snapshot["gate"] = None
        services = []
        for s in self.cfg.services:
            entry = {
                "name": s.name,
                "policy": s.policy,
                "unit": self.cfg.unit_name(s),
                "cpu_tier": s.cpu,
                "pinned": self.cfg.cpu.tier_cpus(s.cpu) if s.cpu else None,
                "hooks": bool(s.on_busy or s.on_idle),
                "windows": s.windows,
                "probe": bool(s.busy_probe),
            }
            entry.update(self.unit_state(self.cfg.unit_name(s)))
            if s.busy_probe and any(s is g for g in self.cfg.gate_inputs):
                entry["busy"] = self._probe(s.busy_probe)
            services.append(entry)
        snapshot["services"] = services
        snapshot["gpu"] = self.gpu()
        snapshot["memory"] = self.memory()
        try:
            snapshot["loadavg"] = list(os.getloadavg())
        except OSError:
            snapshot["loadavg"] = []
        return snapshot


class Dashboard:
    def __init__(self, cfg: StackConfig, *, host: str | None = None, port: int | None = None, user: bool | None = None, poll_seconds: float | None = None) -> None:
        self.cfg = cfg
        self.host = host or cfg.monitor.host
        self.port = port if port is not None else cfg.monitor.port
        if user is None:
            # match how the stack was installed: user units exist under ~
            user = (Path.home() / ".config" / "systemd" / "user" / "stack-gate.service").exists()
        self.collector = Collector(cfg, user=user)
        self.poll_seconds = poll_seconds or max(2.0, cfg.monitor.poll_seconds)
        self._lock = threading.Lock()
        self._snapshot: dict = {"loading": True}
        self._stop = threading.Event()
        self._server: ThreadingHTTPServer | None = None

    # -- serving -----------------------------------------------------------

    def _handler(self):
        dashboard = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):  # noqa: ANN002 — quiet by default
                pass

            def _send(self, status: int, body: bytes, content_type: str) -> None:
                self.send_response(status)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):  # noqa: N802
                path = urlparse(self.path).path
                if path == "/api/status":
                    with dashboard._lock:
                        body = json.dumps(dashboard._snapshot).encode()
                    self._send(200, body, "application/json")
                elif path in ("/", "/index.html"):
                    self._send(200, HTML_PATH.read_bytes(), "text/html; charset=utf-8")
                else:
                    self._send(404, b"not found", "text/plain")

        return Handler

    def refresh(self) -> None:
        try:
            snap = self.collector.collect()
            snap["loading"] = False
        except Exception:  # noqa: BLE001 — keep the last good snapshot on screen
            log.exception("collect failed; keeping last snapshot")
            return
        with self._lock:
            self._snapshot = snap

    def start(self) -> None:
        def loop() -> None:
            self.refresh()
            while not self._stop.wait(self.poll_seconds):
                self.refresh()

        threading.Thread(target=loop, daemon=True).start()
        self._server = ThreadingHTTPServer((self.host, self.port), self._handler())
        # serve in the background so stop() -> shutdown() never waits forever
        threading.Thread(target=self._server.serve_forever, daemon=True).start()

    def serve_forever(self) -> None:
        self.start()
        log.info("dashboard on http://%s:%d", self.host, self._bound_port)
        try:
            while not self._stop.wait(0.5):
                pass
        except KeyboardInterrupt:
            pass
        finally:
            self.stop()

    def stop(self) -> None:
        self._stop.set()
        if self._server:
            self._server.shutdown()
            self._server.server_close()
            self._server = None

    @property
    def _bound_port(self) -> int:
        return self._server.server_address[1] if self._server else self.port