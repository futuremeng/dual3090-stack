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


class UptimeLedger:
    """Accumulated active seconds per service, persisted so restarts don't lose history.

    A service counts while its unit is active; the ledger ticks every collect
    and saves after each change. Both the serve daemon and a standalone
    monitor can own one — run only one of them at a time to avoid double
    counting.
    """

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._data: dict = {"first": None, "services": {}}
        try:
            self._data = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError, ValueError):
            pass

    def tick(self, states: dict[str, bool], now: float) -> None:
        services = self._data.setdefault("services", {})
        if self._data.get("first") is None:
            self._data["first"] = now
        changed = False
        for name, active in states.items():
            rec = services.setdefault(name, {"seconds": 0.0, "since": None})
            if active and rec["since"] is None:
                rec["since"] = now
                changed = True
            elif not active and rec["since"] is not None:
                rec["seconds"] += max(0.0, now - rec["since"])
                rec["since"] = None
                changed = True
        if changed:
            self.save()

    def total(self, name: str, now: float) -> float:
        rec = self._data.get("services", {}).get(name)
        if not rec:
            return 0.0
        return rec.get("seconds", 0.0) + (now - rec["since"] if rec.get("since") else 0.0)

    @property
    def first(self) -> float | None:
        return self._data.get("first")

    def save(self) -> None:
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps(self._data), encoding="utf-8")
            tmp.replace(self.path)
        except OSError:
            log.debug("uptime ledger not writable at %s", self.path)


class Collector:
    def __init__(self, cfg: StackConfig, *, user: bool = True, probe=run_probe, run=None, fetch=None, meminfo_path: str = "/proc/meminfo", ledger_path=None, clock=time.time) -> None:
        self.cfg = cfg
        self.user = user
        self._probe = probe
        self._run = run
        self._fetch = fetch or self._http_get_text
        self.meminfo_path = meminfo_path
        self._clock = clock
        self._ledger = UptimeLedger(ledger_path if ledger_path is not None else self._default_ledger_path())

    @staticmethod
    def _http_get_text(url: str, timeout: float = 5.0) -> str:
        from urllib.request import Request, urlopen

        with urlopen(Request(url, method="GET"), timeout=timeout) as response:  # noqa: S310
            return response.read(1 << 16).decode("utf-8", "replace")

    def _default_ledger_path(self) -> Path:
        state = str(self.cfg.gate.state_file)
        stem = state.rsplit(".", 1)[0] if state else "/tmp/stackctl-state"
        return Path(stem + "-uptime.json")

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
            out = self._systemctl("show", unit, "-p", "LoadState", "-p", "ActiveState", "-p", "MainPID")
        except Exception:  # noqa: BLE001 — a dead systemctl must not kill the page
            return {"installed": False, "active": False, "main_pid": 0}
        # Key=Value form: systemctl show orders --value output internally, not by flag order
        kv: dict[str, str] = {}
        for line in out.splitlines():
            key, _, val = line.partition("=")
            kv[key.strip()] = val.strip()
        pid = 0
        try:
            pid = int(kv.get("MainPID") or 0)
        except ValueError:
            pass
        return {"installed": kv.get("LoadState") == "loaded", "active": kv.get("ActiveState") == "active", "main_pid": pid}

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

    # -- metrics -------------------------------------------------------------

    def queue_depth(self, spec) -> int | None:
        """Read a live number (queue depth) from a service's metrics URL."""
        try:
            data = json.loads(self._fetch(spec.url))
        except Exception:  # noqa: BLE001 — a dead metrics endpoint is just a missing chip
            return None
        for part in spec.queue_path.split("."):
            if isinstance(data, list):
                if part.isdigit():
                    idx = int(part)
                    data = data[idx] if idx < len(data) else None
                else:
                    return None
            elif isinstance(data, dict):
                data = data.get(part)
            else:
                return None
        if isinstance(data, bool):
            return None
        if isinstance(data, int):
            return data
        if isinstance(data, list):
            return len(data)
        return None

    # -- vram attribution ---------------------------------------------------

    def vram_map(self, main_pids: dict[str, int]) -> dict[str, int]:
        """Live MiB per service: nvidia-smi compute apps attributed through the process tree."""
        main_pids = {n: p for n, p in main_pids.items() if p > 0}
        if not main_pids:
            return {}
        try:
            if self._run:
                smi = self._run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"])
                ps = self._run(["ps", "-eo", "pid,ppid"])
            else:
                smi = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"], capture_output=True, text=True, check=False).stdout  # noqa: S603
                ps = subprocess.run(["ps", "-eo", "pid,ppid"], capture_output=True, text=True, check=False).stdout  # noqa: S603
        except Exception:  # noqa: BLE001 — no attribution beats a broken page
            return {}
        apps: dict[int, int] = {}
        for line in smi.strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 2:
                try:
                    apps[int(parts[0])] = apps.get(int(parts[0]), 0) + int(parts[1])
                except ValueError:
                    continue
        children: dict[int, list[int]] = {}
        for line in ps.strip().splitlines()[1:]:
            parts = line.split()
            if len(parts) >= 2:
                try:
                    children.setdefault(int(parts[1]), []).append(int(parts[0]))
                except ValueError:
                    continue
        out: dict[str, int] = {}
        for name, root in main_pids.items():
            stack, seen, total = [root], {root}, 0
            while stack:
                cur = stack.pop()
                total += apps.get(cur, 0)
                stack.extend(c for c in children.get(cur, []) if c not in seen)
                seen.update(children.get(cur, []))
            if total > 0:
                out[name] = total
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
            if s.metrics is not None:
                entry["metrics"] = {"label": s.metrics.label, "queue": self.queue_depth(s.metrics)}
            if s.relations is not None:
                entry["relations"] = {"coexists_with": s.relations.coexists_with, "note": s.relations.note, "blocks": s.relations.blocks}
            if s.gpus is not None:
                entry["gpus"] = s.gpus
            if s.serve is not None:
                entry["served"] = {"when": s.serve.when, "max_parallel": s.serve.max_parallel}
            services.append(entry)
        main_pids = {}
        for entry in services:
            pid = entry.pop("main_pid", 0)
            if pid:
                main_pids[entry["name"]] = pid
        vram = self.vram_map(main_pids)
        now = self._clock()
        states = {entry["name"]: bool(entry.get("active")) for entry in services}
        self._ledger.tick(states, now)
        snapshot["uptime_since"] = self._ledger.first
        for s, entry in zip(self.cfg.services, services):
            if s.vram_gib is not None:
                entry["vram_gib"] = s.vram_gib
            if entry["name"] in vram:
                entry["vram_mib"] = vram[entry["name"]]
            entry["uptime_seconds"] = int(self._ledger.total(entry["name"], now))
        snapshot["services"] = services
        snapshot["gpu"] = self.gpu()
        snapshot["memory"] = self.memory()
        try:
            snapshot["loadavg"] = list(os.getloadavg())
        except OSError:
            snapshot["loadavg"] = []
        return snapshot


class Dashboard:
    def __init__(self, cfg: StackConfig, *, host: str | None = None, port: int | None = None, user: bool | None = None, poll_seconds: float | None = None, collector=None) -> None:
        self.cfg = cfg
        self.host = host or cfg.monitor.host
        self.port = port if port is not None else cfg.monitor.port
        if user is None:
            # match how the stack was installed: user units exist under ~
            user = (Path.home() / ".config" / "systemd" / "user" / "stack-gate.service").exists()
        self.collector = collector if collector is not None else Collector(cfg, user=user)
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