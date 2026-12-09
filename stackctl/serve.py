"""The unified endpoint: one daemon, one port.

* ``POST /v1/jobs``          — submit ``{"service": ..., "payload": {...}}``,
  get ``202 {"job_id", "position", "eta_seconds"}`` back immediately
* ``GET  /v1/jobs``          — per-service queue depths and recent jobs
* ``GET  /v1/jobs/<id>``     — state, position, ETA, result or error
* ``DELETE /v1/jobs/<id>``   — cancel a queued job
* ``/`` and ``/api/status``  — the monitor page and snapshot (same as
  ``stackctl monitor``, plus live gateway numbers)

A background thread runs ``Gateway.tick`` every ``[serve] tick_seconds``; for
services declared ``when = "idle"`` it reads the gate's state file and holds
dispatch until the gate is idle.
"""

from __future__ import annotations

import datetime
import json
import logging
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from .config import StackConfig, window_holds
from .docs import docs_payload, render_docs_html
from .gateway import Gateway, NotServed, UnknownService
from .monitor import Collector, HTML_PATH

log = logging.getLogger(__name__)


def _base(handler) -> str:
    """The address a client would use — Host header when present, else config."""
    host = handler.headers.get("Host")
    if host:
        return f"http://{host}"
    return f"http://127.0.0.1:{handler.server.server_address[1]}"


class ServeServer:
    def __init__(
        self,
        cfg: StackConfig,
        *,
        host: str | None = None,
        port: int | None = None,
        user: bool | None = None,
        gateway: Gateway | None = None,
        collector: Collector | None = None,
        tick_seconds: float | None = None,
        run=None,
        wall=None,
    ) -> None:
        self.cfg = cfg
        self.host = host or cfg.serve.host
        self.port = port if port is not None else cfg.serve.port
        self.tick_seconds = tick_seconds or cfg.serve.tick_seconds
        if user is None:
            user = (Path.home() / ".config" / "systemd" / "user" / "stack-gate.service").exists()
        self.gateway = gateway or Gateway(cfg, admit=self._admit)
        self.collector = collector or Collector(cfg, user=user)
        self._run = run or self._shell
        self._evicted: set[str] = set()
        self._evict_last: dict[str, float] = {}
        self._evict_tries: dict[str, int] = {}
        self._heal_last: dict[str, float] = {}
        self._waking: dict[str, float] = {}    # service → when we asked it back; a service
                                                # mid-return is never evicted again (90 s)
        self._unloaded: dict[str, float] = {}   # service → last job stamp we self-unloaded for
        self._monotonic = time.monotonic
        self._wall = wall or (lambda: datetime.datetime.now())
        self._restore_after = 0.0
        self._lock = threading.Lock()
        self._snapshot: dict = {"loading": True}
        self._stop = threading.Event()
        self._server: ThreadingHTTPServer | None = None

    # -- VRAM admission -------------------------------------------------------

    @staticmethod
    def _shell(cmd: str) -> None:
        subprocess.run(["/bin/sh", "-c", cmd], capture_output=True, timeout=120, check=False)  # noqa: S602 — config is trusted

    @staticmethod
    def _unit_of(s) -> str | None:
        """The unit name install.py would have rendered — same convention."""
        if s is None:
            return None
        return s.unit or f"stack-{s.name}.service"

    def _service(self, name: str):
        for s in self.cfg.services:
            if s.name == name:
                return s
        return None

    def _free_mib_per_gpu(self, gpus):
        """Free VRAM per gpu index; None when unmeasurable."""
        try:
            rows = {g["index"]: g for g in self.collector.gpu()}
        except Exception:  # noqa: BLE001 — no measurements, no admission
            return None
        if not rows:
            return None
        out = {}
        for i in gpus:
            if i in rows:
                out[i] = max(0, rows[i]["total_mib"] - rows[i]["used_mib"])
        return out or None

    def _free_mib(self, gpus) -> int | None:
        """Free VRAM across the given gpu indices; None when unmeasurable."""
        per = self._free_mib_per_gpu(gpus)
        return None if per is None else sum(per.values())

    # -- negotiation: windows, outlook, plan ------------------------------

    def _gateway_services(self) -> dict:
        try:
            return self.gateway.summary()["services"]
        except Exception:  # noqa: BLE001 — no gateway view: negotiate blind
            return {}

    def _window_holder(self, service, gw, now) -> str | None:
        """Name a served service whose reservation window is open AND has
        work in flight — the one moment a window defers anyone."""
        for other in self.cfg.services:
            o = other.serve
            if other is service or o is None or not o.window:
                continue
            if not window_holds(o.window, now):
                continue
            g = gw.get(other.name) or {}
            if g.get("queued") or g.get("running"):
                return other.name
        return None

    def _outlook(self, service, gw, now) -> dict:
        """What would happen if a job for this service arrived right now.
        Pure report: no eviction is issued here."""
        holder = self._window_holder(service, gw, now)
        if holder:
            return {"admit": f"deferred:{holder}", "evicts": [], "waits": None}
        need = getattr(service.serve, "min_free_gib", None)
        if not need or not service.gpus:
            return {"admit": "now", "evicts": [], "waits": None}
        free = self._free_mib(service.gpus)
        if free is None or free >= need * 1024:
            return {"admit": "now", "evicts": [], "waits": None}
        evicts: list[str] = []
        waits: str | None = None
        with self._lock:
            others = [dict(e) for e in self._snapshot.get("services", [])]
        for other in others:
            name = other.get("name")
            if name == service.name or not (set(other.get("gpus") or []) & set(service.gpus)):
                continue
            g = gw.get(name) or {}
            if g.get("queued") or g.get("running") or other.get("busy"):
                waits = waits or name
            elif other.get("active"):
                evicts.append(name)
        if waits:
            return {"admit": f"waits:{waits}", "evicts": evicts, "waits": waits}
        return {"admit": "evicts:" + ",".join(evicts), "evicts": evicts, "waits": None}

    def plan(self, name: str) -> dict | None:
        """The negotiation report for a service: may a job of yours start?
        If not — who is ahead, how many requests are queued, when next?"""
        s = self._service(name)
        if s is None or s.serve is None:
            return None
        gw = self._gateway_services()
        g = gw.get(name) or {}
        queued, running = g.get("queued", 0), g.get("running", 0)
        avg = g.get("avg_job_seconds") or s.serve.avg_job_seconds
        outlook = self._outlook(s, gw, self._wall())
        behind = queued + running
        admit = outlook["admit"]
        return {
            "service": name,
            "admit": admit,
            "evicts": outlook["evicts"],
            "waits": outlook["waits"],
            "queued": queued,
            "running": running,
            "behind": behind,                       # requests still owed, yours included
            "eta_seconds": round(behind * avg, 1),
            # "send the next one": nothing owed and the box takes it now —
            # a short eviction is still a yes, a busy tenant or an open
            # reservation window is not
            "next": behind == 0 and (admit == "now" or admit.startswith("evicts")),
            "window": s.serve.window,
        }

    def _admit(self, service) -> bool:
        """Enough VRAM for this job? If not, evict whatever idles on its GPUs."""
        gw = self._gateway_services()
        holder = self._window_holder(service, gw, self._wall())
        if holder:
            return False  # a reservation window holds the box: wait the turn
        need = getattr(service.serve, "min_free_gib", None)
        if need is None or not service.gpus:
            return True
        free = self._free_mib(service.gpus)
        if free is None:
            return True
        need_mib = int(need * 1024)
        if free >= need_mib:
            self._evict_tries.clear()  # admission succeeded: forget the tries
            return True
        self._make_room(service.gpus, exclude=service.name, why=service.name)
        return False  # eviction is asynchronous; re-check next tick

    def _make_room(self, gpus, exclude=None, why="") -> bool:
        """Evict idle co-tenants on the given GPUs, soft hook first.

        Returns False when a co-tenant is genuinely working — a live job in
        the gateway counts as working even while it waits for a model to
        load — and the caller should queue and wait it out instead.
        """
        with self._lock:
            others = [dict(e) for e in self._snapshot.get("services", [])]
        try:
            gw = self.gateway.summary()["services"]
        except Exception:  # noqa: BLE001 — no gateway view: fall back to busy flag
            gw = {}
        for other in others:
            name = other.get("name")
            if name == exclude:
                continue
            ogpus = other.get("gpus") or []
            if not set(ogpus) & set(gpus):
                continue
            # A service we just asked back is not a co-tenant to evict: heal
            # and restore bring it up, and eviction mid-load loses 40 s.
            if self._monotonic() - self._waking.get(name, 0.0) < 90:
                continue
            g = gw.get(name)
            if g and (g.get("queued") or g.get("running")):
                return False  # tenant is mid-job: wait it out, cold start included
            s = self._service(name)
            evicted = name in self._evicted
            if not evicted:
                if other.get("busy"):
                    return False  # genuinely working: queue and wait it out
                if not other.get("active"):
                    continue
            now = self._monotonic()
            if now - self._evict_last.get(name, 0.0) < 10:
                continue  # evicted seconds ago; VRAM frees asynchronously
            tries = self._evict_tries.get(name, 0) + 1
            self._evict_last[name] = now
            self._evict_tries[name] = tries
            self._evicted.add(name)
            evicted = tries > 1
            # A soft hook is a request; a hard stop is a fact. ComfyUI's
            # /free moved 19 GB once and 3.5 GB another time — after three
            # requests that moved nothing, stop the unit instead.
            unit = self._unit_of(s)
            if tries >= 4 and s is not None:
                cmd = s.stop_cmd or (f"systemctl --user stop {unit}" if unit else None)
            else:
                cmd = (s.on_busy or s.stop_cmd) if s else None
                if cmd is None and unit:
                    cmd = f"systemctl --user stop {unit}"
            if not cmd:
                continue
            log.info("vram admission: %s %s for %s", "hard-stopping" if cmd and "stop" in cmd and tries >= 4 else ("retry-evicting" if evicted else "evicting"), name, why)
            try:
                self._run(cmd)
            except Exception:  # noqa: BLE001
                log.exception("evict %s failed", name)
        return False  # eviction is asynchronous; re-check next tick

    def _restore_evictions(self) -> None:
        """Bring the evicted services back once every queue is drained.

        A grace period follows the drain: an unload is asynchronous (ComfyUI
        takes seconds to drop 19 GB), and a 60 GB reload racing it fails.
        """
        if not self._evicted:
            return
        try:
            summary = self.gateway.summary()
        except Exception:  # noqa: BLE001
            return
        if any(s["queued"] or s["running"] for s in summary["services"].values()):
            self._restore_after = 0.0  # work flowing again: re-arm when it drains
            return
        now = self._monotonic()
        if self._restore_after == 0.0:
            # first drain: re-issue every evicted tenant's free hook (idempotent)
            # and give VRAM a real chance to free before the big service returns
            for name in sorted(self._evicted):
                s = self._service(name)
                if s and s.on_busy:
                    try:
                        self._run(s.on_busy)
                    except Exception:  # noqa: BLE001
                        log.exception("pre-restore free %s failed", name)
            self._restore_after = now + 20
            return
        if now < self._restore_after:
            return
        self._restore_after = 0.0
        deferred = False
        for name in sorted(self._evicted):
            s = self._service(name)
            # A restart is admission for the way back: a 43 GB model must not
            # reload onto a card a running job still occupies. Measured with
            # the same ruler as eviction — not guessed with a fixed grace.
            if s is not None and getattr(s, "vram_gib", None) and s.gpus:
                per = self._free_mib_per_gpu(s.gpus)
                if per is not None:
                    need = s.vram_gib * 1024 / max(1, len(s.gpus))
                    if any(free < need for free in per.values()):
                        deferred = True
                        continue
            unit = self._unit_of(s)
            cmd = f"systemctl --user start {unit}" if unit else (s.start_cmd if s else None)
            if cmd:
                log.info("vram admission: restoring %s", name)
                self._waking[name] = self._monotonic()
                try:
                    self._run(cmd)
                except Exception:  # noqa: BLE001
                    log.exception("restore %s failed", name)
            self._evicted.discard(name)
            self._evict_tries.pop(name, None)   # a fresh eviction starts soft
            self._evict_last.pop(name, None)
        if deferred:
            # A deferred restart keeps making room: a tenant whose cached
            # 19 GB blocks a 43 GB reload gets its free hook again — and,
            # like admission, escalates to a hard stop after four requests
            # that moved nothing. Silence here used to mean a stalled box.
            gpus = set()
            for name in self._evicted:
                s = self._service(name)
                if s and s.gpus:
                    gpus.update(s.gpus)
            if gpus:
                self._make_room(sorted(gpus), why="restore")
            self._restore_after = self._monotonic() + 10

    def _self_heal(self) -> None:
        """A resident tenant that is down gets back up.

        Eviction bookkeeping lives in memory: a Haru evicted by a job minutes
        before a deploy restart would otherwise lie down forever. Policy
        'always'/'shared' means resident, so an inactive unit between drains
        is a wound to close, not a state to keep.
        """
        try:
            summary = self.gateway.summary()
        except Exception:  # noqa: BLE001
            return
        if any(s["queued"] or s["running"] for s in summary["services"].values()):
            return  # work in flight: the residents have reasons to stay put
        with self._lock:
            entries = {e.get("name"): e for e in self._snapshot.get("services", [])}
        for s in self.cfg.services:
            if s.policy not in ("always", "shared"):
                continue
            if s.name in self._evicted:
                continue            # the restore path owns it
            entry = entries.get(s.name)
            if entry is None or entry.get("active"):
                continue
            unit = self._unit_of(s)
            if not unit and not s.start_cmd:
                continue
            # room for the way back — the same ruler as eviction: if a
            # co-tenant still holds the card, make room first, heal next tick
            if s.vram_gib and s.gpus:
                per = self._free_mib_per_gpu(s.gpus)
                if per is not None:
                    need = s.vram_gib * 1024 / max(1, len(s.gpus))
                    if any(free < need for free in per.values()):
                        self._make_room(s.gpus, exclude=s.name, why=f"{s.name} (self-heal)")
                        continue
            now = self._monotonic()
            if now - self._heal_last.get(s.name, 0.0) < 30:
                continue
            self._heal_last[s.name] = now
            cmd = f"systemctl --user start {unit}" if unit else s.start_cmd
            log.info("self-heal: restarting down resident %s", s.name)
            self._waking[s.name] = self._monotonic()
            try:
                self._run(cmd)
            except Exception:  # noqa: BLE001
                log.exception("self-heal %s failed", s.name)

    def _self_unload(self) -> None:
        """Backup duty: a served service that declares idle_unload_seconds
        takes itself down once its queues have been quiet for that long —
        handing the cards (and host RAM) back to the resident primary.

        Only services the gateway actually saw work through are touched:
        a never-served backup is left exactly where its owner put it.
        """
        for s in self.cfg.services:
            spec = s.serve
            if spec is None or spec.idle_unload_seconds is None:
                continue
            try:
                summary = self.gateway.summary()
            except Exception:  # noqa: BLE001
                continue
            g = summary["services"].get(s.name)
            if g and (g["queued"] or g["running"]):
                continue
            last = max((j["finished"] for j in summary["jobs"]
                        if j["service"] == s.name and j.get("finished")), default=None)
            if last is None or self._monotonic() - last < spec.idle_unload_seconds:
                continue
            if self._unloaded.get(s.name, 0.0) >= last:
                continue  # already self-unloaded for this last job
            unit = self._unit_of(s)
            cmd = f"systemctl --user stop {unit}" if unit else s.stop_cmd
            if not cmd:
                continue
            log.info("idle unload: %s quiet %ds — stopping it back into the wings",
                     s.name, int(self._monotonic() - last))
            self._unloaded[s.name] = last
            try:
                self._run(cmd)
            except Exception:  # noqa: BLE001
                log.exception("self-unload %s failed", s.name)

    # -- gate ---------------------------------------------------------------

    def _gate_state(self) -> str:
        try:
            return json.loads(Path(self.cfg.gate.state_file).read_text(encoding="utf-8")).get("gate", "unknown")
        except (OSError, json.JSONDecodeError):
            return "unknown"

    def _tick(self) -> None:
        while not self._stop.wait(self.tick_seconds):
            try:
                self.gateway.tick(self._gate_state())
                self._restore_evictions()
                self._self_unload()
                self._self_heal()
            except Exception:  # noqa: BLE001 — the loop must survive anything
                log.exception("tick failed")

    # -- serving -----------------------------------------------------------

    def _handler(self):
        server = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):  # noqa: ANN002
                pass

            def _send(self, status: int, body: bytes, content_type: str = "application/json") -> None:
                self.send_response(status)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)

            def _json(self, status: int, obj) -> None:
                self._send(status, json.dumps(obj).encode())

            def _read_body(self) -> dict:
                length = int(self.headers.get("Content-Length") or 0)
                if not length:
                    return {}
                return json.loads(self.rfile.read(length).decode("utf-8"))

            def do_GET(self):  # noqa: N802
                path = urlparse(self.path).path
                try:
                    if path in ("/", "/index.html"):
                        self._send(200, HTML_PATH.read_bytes(), "text/html; charset=utf-8")
                    elif path == "/api/ready":
                        self._json(200, {"ok": True})
                    elif path == "/api/docs":
                        self._json(200, docs_payload(server.cfg, _base(self)))
                    elif path == "/docs":
                        self._send(200, render_docs_html(server.cfg, _base(self)).encode(), "text/html; charset=utf-8")
                    elif path == "/api/status":
                        with server._lock:
                            snapshot = dict(server._snapshot)
                        snapshot["gateway"] = server.gateway.summary()
                        snapshot["negotiation"] = server.negotiation_all()
                        snapshot["scheduler"] = server.scheduler_state()
                        snapshot["reservations"] = server.reservations()
                        self._json(200, snapshot)
                    elif path == "/v1/jobs":
                        self._json(200, server.gateway.summary())
                    elif path == "/v1/plan":
                        qs = parse_qs(urlparse(self.path).query)
                        want = (qs.get("service") or [None])[0]
                        if not want:
                            self._json(400, {"error": "need ?service=NAME"})
                            return
                        p = server.plan(want)
                        if p is None:
                            self._json(404, {"error": f"no served service {want!r}",
                                              "served": [s.name for s in server.cfg.served]})
                            return
                        self._json(200, p)
                    elif path.startswith("/v1/jobs/"):
                        job = server.gateway.job(path.rsplit("/", 1)[1])
                        if job is None:
                            self._json(404, {"error": "no such job"})
                            return
                        self._json(200, server.job_view(job))
                    else:
                        self._send(404, b"not found", "text/plain")
                except Exception as exc:  # noqa: BLE001
                    self._json(500, {"error": str(exc)})

            def do_POST(self):  # noqa: N802
                path = urlparse(self.path).path
                if path != "/v1/jobs":
                    self._send(404, b"not found", "text/plain")
                    return
                try:
                    body = self._read_body()
                    name = body.get("service")
                    if not name:
                        self._json(400, {"error": "need 'service'"})
                        return
                    payload = body.get("payload", {})
                    job = server.gateway.submit(name, payload)
                except UnknownService:
                    self._json(404, {"error": f"unknown service {name!r}", "served": [s.name for s in server.cfg.served]})
                    return
                except NotServed:
                    self._json(400, {"error": f"{name!r} is not served (no [service.serve])"})
                    return
                except json.JSONDecodeError:
                    self._json(400, {"error": "body must be JSON"})
                    return
                self._json(202, {**server.job_view(job, brief=True),
                                 **server.negotiation(name)})

            def do_DELETE(self):  # noqa: N802
                path = urlparse(self.path).path
                if not path.startswith("/v1/jobs/"):
                    self._send(404, b"not found", "text/plain")
                    return
                job_id = path.rsplit("/", 1)[1]
                if server.gateway.cancel(job_id):
                    self._json(200, {"cancelled": job_id})
                else:
                    self._json(404, {"error": "no such queued job"})

        return Handler

    # -- lifecycle ----------------------------------------------------------

    def negotiation_all(self) -> dict:
        """The verdict for every served service, in one shape — the page
        shows what each job would face if sent right now."""
        out = {}
        for s in self.cfg.served:
            p = self.plan(s.name)
            if p:
                out[s.name] = {"admit": p["admit"], "behind": p["behind"],
                               "eta_seconds": p["eta_seconds"], "next": p["next"],
                               "window": p["window"]}
        return out

    def scheduler_state(self) -> dict:
        """The negotiation ledger, live: who is out, who is being asked
        back, who self-unloaded, and whether a restore is waiting on VRAM."""
        now = self._monotonic()
        return {
            "evicted": sorted(self._evicted),
            "waking": {n: max(0, int(t + 90 - now)) for n, t in self._waking.items()},
            "self_unloaded": sorted(self._unloaded),
            "restore_in": max(0, int(self._restore_after - now)) if self._restore_after else None,
        }

    def reservations(self) -> list:
        """Every declared time window, config as truth: reservation windows
        from served services, nightly windows from the gate's own schedules."""
        out = []
        for s in self.cfg.services:
            if s.serve is not None and s.serve.window:
                out.append({"service": s.name, "window": s.serve.window, "kind": "reservation"})
            for w in s.windows or []:
                out.append({"service": s.name, "window": w, "kind": "nightly"})
        return out

    def negotiation(self, name: str) -> dict:
        """Fields folded into a 202: what is owed after this submit, and
        whether the caller should send the next request or hold."""
        p = self.plan(name)
        if p is None:
            return {}
        return {"admit": p["admit"], "behind": p["behind"], "next": p["next"]}

    def job_view(self, job, brief: bool = False) -> dict:
        view = {
            "job_id": job.id,
            "service": job.service,
            "state": job.state,
            "position": self.gateway.position(job),
            "eta_seconds": round(self.gateway.eta_seconds(job), 1),
            "created": job.created,
            "started": job.started,
            "finished": job.finished,
        }
        if job.state in ("done", "failed") or not brief:
            view["result"] = job.result
            view["error"] = job.error
        return view

    def refresh(self) -> None:
        try:
            snap = self.collector.collect()
            snap["loading"] = False
        except Exception:  # noqa: BLE001
            log.exception("collect failed; keeping last snapshot")
            return
        with self._lock:
            self._snapshot = snap

    def start(self) -> None:
        def loops() -> None:
            self.refresh()
            while not self._stop.wait(5):
                self.refresh()

        threading.Thread(target=loops, daemon=True).start()
        threading.Thread(target=self._tick, daemon=True).start()
        self._server = ThreadingHTTPServer((self.host, self.port), self._handler())
        threading.Thread(target=self._server.serve_forever, daemon=True).start()

    def serve_forever(self) -> None:
        self.start()
        log.info("serve on http://%s:%d — page + /v1/jobs", self.host, self._bound_port)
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