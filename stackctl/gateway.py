"""The job gateway: one queue in front of all served services.

External callers POST a job to ``/v1/jobs`` and get back a position and an ETA
instead of a blocked connection. The dispatcher hands jobs to services in
FIFO order, one service at a time per ``max_parallel``, respecting the gate for
services declared ``when = "idle"``. ETA comes from a configured
``avg_job_seconds`` that an exponential moving average of measured durations
refines as jobs complete.

Jobs live in memory: a restart empties the queue (documented, and fine for
work whose result you fetch promptly).
"""

from __future__ import annotations

import json
import logging
import os
import queue
import subprocess
import threading
import time
import urllib.error
import urllib.request
import uuid
from dataclasses import dataclass, field

from .config import StackConfig, expand_service

log = logging.getLogger(__name__)

STATE_QUEUED = "queued"
STATE_RUNNING = "running"
STATE_DONE = "done"
STATE_FAILED = "failed"

EWMA_ALPHA = 0.3


@dataclass
class Job:
    id: str
    service: str
    payload: dict
    state: str = STATE_QUEUED
    created: float = 0.0
    started: float | None = None
    finished: float | None = None
    remote_id: str | None = None    # e.g. ComfyUI prompt_id
    placement: list[int] | None = None  # cards an auto placement chose for this job
    instance: int | None = None     # which clone of a multi-instance service runs it
    result: dict | None = None
    error: str | None = None


class UnknownService(KeyError):
    pass


class NotServed(ValueError):
    pass


class Gateway:
    """Queue + dispatcher. Injectable transport/clock for tests."""

    def __init__(
        self,
        cfg: StackConfig,
        *,
        post=None,
        get=None,
        clock=time.monotonic,
        spawn=None,
        active_check=None,
        sleep=None,
        admit=None,
    ) -> None:
        self.cfg = cfg
        self._post = post or self._http_post
        self._get = get or self._http_get
        self._clock = clock
        self._spawn = spawn or self._thread_spawn
        self._active_check = active_check
        self._sleep = sleep or time.sleep
        self._admit_cb = admit
        self._jobs: dict[str, Job] = {}
        self._queues: dict[str, list[str]] = {s.name: [] for s in cfg.served}
        self._running: dict[str, list[Job]] = {s.name: [] for s in cfg.served}
        self._avg: dict[str, float] = {s.name: s.serve.avg_job_seconds for s in cfg.served}
        self._tallies: dict[str, dict[str, int]] = {s.name: {"done": 0, "failed": 0} for s in cfg.served}
        self._lock = threading.RLock()

    # -- transport ----------------------------------------------------------

    @staticmethod
    def _http_post(url: str, body: dict, timeout: float = 15.0):
        request = urllib.request.Request(  # noqa: S310 — config is trusted
            url,
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.status, response.read().decode("utf-8", "replace")

    @staticmethod
    def _http_get(url: str, timeout: float = 10.0):
        request = urllib.request.Request(url, method="GET")  # noqa: S310
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.status, response.read().decode("utf-8", "replace")

    @staticmethod
    def _thread_spawn(target) -> None:
        threading.Thread(target=target, daemon=True).start()

    # -- public API ---------------------------------------------------------

    def service(self, name: str):
        for s in self.cfg.served:
            if s.name == name:
                return s
        raise UnknownService(name)

    def submit(self, service_name: str, payload: dict) -> Job:
        with self._lock:
            service = self.service(service_name)  # raises UnknownService
            if service.serve is None:
                raise NotServed(service_name)
            job = Job(id=uuid.uuid4().hex[:12], service=service_name, payload=payload, created=self._clock())
            self._jobs[job.id] = job
            self._queues[service_name].append(job.id)
            log.info("job %s queued for %s (position %d)", job.id, service_name, len(self._queues[service_name]))
            return job

    def cancel(self, job_id: str) -> bool:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None or job.state != STATE_QUEUED:
                return False
            self._queues[job.service].remove(job_id)
            del self._jobs[job_id]
            return True

    def job(self, job_id: str) -> Job | None:
        return self._jobs.get(job_id)

    def position(self, job: Job) -> int:
        with self._lock:
            q = self._queues.get(job.service, [])
            return q.index(job.id) if job.id in q else 0

    def eta_seconds(self, job: Job) -> float:
        """Rough wait: positions ahead times average job duration."""
        if job.state == STATE_DONE or job.state == STATE_FAILED:
            return 0.0
        if job.state == STATE_RUNNING:
            service = self.service(job.service)
            avg = self._avg.get(job.service, service.serve.avg_job_seconds)
            elapsed = self._clock() - (job.started or self._clock())
            return max(0.0, avg - elapsed)
        ahead = self.position(job)
        service = self.service(job.service)
        avg = self._avg.get(job.service, service.serve.avg_job_seconds)
        # jobs already running on this service finish first
        running = len(self._running.get(job.service, []))
        return (ahead + running) * avg

    def summary(self) -> dict:
        with self._lock:
            services = {}
            for name, queue_ids in self._queues.items():
                services[name] = {
                    "queued": len(queue_ids),
                    "running": len(self._running.get(name, [])),
                    "avg_job_seconds": round(self._avg.get(name, 60.0), 1),
                    "done_total": self._tallies.get(name, {}).get("done", 0),
                    "failed_total": self._tallies.get(name, {}).get("failed", 0),
                }
            recent = [
                {
                    "id": j.id, "service": j.service, "state": j.state,
                    "created": j.created, "finished": j.finished,
                    "placement": j.placement, "instance": j.instance,
                }
                for j in sorted(self._jobs.values(), key=lambda j: j.created, reverse=True)[:20]
            ]
            return {"services": services, "jobs": recent}

    # -- dispatcher ---------------------------------------------------------

    def tick(self, gate_state: str = "unknown") -> None:
        """One pass: finish detection, then dispatch. Called by ServeServer."""
        self._check_running()
        self._dispatch(gate_state)

    def _gate_allows(self, service, gate_state: str) -> bool:
        if service.serve is None or service.serve.when != "idle":
            return True
        return gate_state == "idle"

    def _targets(self):
        """Every runnable face of every served service: identity when
        instances = 1, one clone per instance otherwise. Clones keep the
        service NAME, so one queue feeds them all and the per-clone cap
        below is what balances across them."""
        for s in self.cfg.served:
            yield from expand_service(s)

    def _dispatch(self, gate_state: str) -> None:
        for target in self._targets():
            name = target.name
            with self._lock:
                while (self._queues[name] and
                       sum(1 for j in self._running[name] if j.instance == target.instance)
                       < target.serve.max_parallel):
                    if not self._gate_allows(target, gate_state):
                        break
                    verdict = self._admit_cb(target) if self._admit_cb is not None else True
                    if not verdict:
                        break  # not enough VRAM; the job stays queued with its position
                    job = self._jobs[self._queues[name].pop(0)]
                    if isinstance(verdict, list):
                        job.placement = list(verdict)  # auto placement, audited on the job
                    job.instance = target.instance
                    self._running[name].append(job)
                    job.state = STATE_RUNNING
                    job.started = self._clock()
                pending = list(self._running[name])
            for job in pending:
                if job.remote_id is not None or job.state == STATE_DONE:
                    continue
                target = next(t for t in self._targets()
                              if t.name == name and t.instance == job.instance)
                spec = target.dispatch
                if spec.start_cmd or spec.ready_url:
                    # cold start happens in its own thread: waiting here would
                    # stall completion detection for every other job. Mark the
                    # job so the next tick does not spawn a second cold start.
                    job.remote_id = "booting"
                    self._spawn(lambda s=target, j=job: self._cold_start_dispatch(s, j))
                else:
                    self._dispatch_one(target, job)

    def _unit_active(self, service) -> bool:
        if self._active_check is not None:
            return bool(self._active_check(service))
        # install renders a unit named stack-<name> from start_cmd; a rendered
        # but stopped unit must read as inactive or cold start never fires.
        # Only a service with neither unit nor start_cmd is "assume it runs".
        unit = service.unit or (f"stack-{service.name}.service" if service.start_cmd else None)
        if not unit:
            return True  # nothing declared: assume it runs, dispatch anyway
        try:
            out = subprocess.run(  # noqa: S602 — unit name is trusted config
                ["systemctl", "--user", "is-active", unit],
                capture_output=True, text=True, check=False,
            ).stdout.strip()
            return out == "active"
        except Exception:  # noqa: BLE001
            return True

    def _cold_start_dispatch(self, service, job: Job) -> None:
        """llama-swap's on-demand idea: bring the service up, wait until it answers, then dispatch."""
        spec = service.dispatch
        try:
            env = None
            if job.placement:
                env = {**os.environ, "CUDA_VISIBLE_DEVICES": ",".join(str(g) for g in job.placement)}
            if not self._unit_active(service):
                subprocess.run(  # noqa: S602 — command is trusted config
                    ["/bin/sh", "-c", spec.start_cmd],
                    capture_output=True, timeout=300, check=False, env=env,
                )
            deadline = self._clock() + spec.ready_timeout
            ready = False
            while self._clock() < deadline:
                try:
                    status, body = self._get(spec.ready_url)
                    if status < 400 and (spec.ready_match is None or spec.ready_match in body):
                        ready = True
                        break
                except Exception:  # noqa: BLE001 — still booting; keep polling
                    pass
                self._sleep(2)
            if not ready:
                self._fail(job, f"service not ready within {spec.ready_timeout:.0f}s")
                return
            self._dispatch_one(service, job)
        except Exception as exc:  # noqa: BLE001
            self._fail(job, f"cold start failed: {exc}")

    def _dispatch_one(self, service, job: Job) -> None:
        spec = service.dispatch
        if spec.kind == "http":
            try:
                payload = job.payload
                if spec.wrap and isinstance(payload, dict):
                    payload = {spec.wrap: payload}
                status, body = self._post(spec.url, payload)
                data = json.loads(body) if body else {}
                remote = str(data.get(spec.id_field, "")) if isinstance(data, dict) else ""
                if status < 400 and remote:
                    job.remote_id = remote
                else:
                    self._fail(job, f"dispatch rejected ({status}): {body[:200]}")
            except Exception as exc:  # noqa: BLE001
                self._fail(job, f"dispatch failed: {exc}")
        elif spec.kind == "command":
            def run() -> None:
                try:
                    result = subprocess.run(  # noqa: S602 — config is trusted
                        ["/bin/sh", "-c", spec.cmd],
                        input=json.dumps(job.payload),
                        capture_output=True, text=True, timeout=6 * 3600, check=False,
                    )
                    if result.returncode == 0:
                        self._succeed(job, result.stdout[:1 << 16])
                    else:
                        self._fail(job, f"exit {result.returncode}: {result.stderr[:400]}")
                except Exception as exc:  # noqa: BLE001
                    self._fail(job, f"command failed: {exc}")

            self._spawn(run)
            job.remote_id = "spawned"  # marks: nothing to poll

    def _check_running(self) -> None:
        for target in self._targets():
            spec = target.dispatch
            if spec.kind != "http" or spec.done_url is None:
                continue
            with self._lock:
                running = [j for j in self._running[target.name]
                           if j.instance == target.instance and j.remote_id and j.state == STATE_RUNNING]
            for job in running:
                url = spec.done_url.replace("{id}", job.remote_id)
                try:
                    status, body = self._get(url)
                    if status >= 400:
                        continue
                except Exception:  # noqa: BLE001 — transient; try next tick
                    continue
                if spec.done_match and spec.done_match in body:
                    # unwrap single-entry envelopes, e.g. ComfyUI's /history/{id}
                    try:
                        data = json.loads(body)
                        if isinstance(data, dict) and job.remote_id in data:
                            body = json.dumps(data[job.remote_id])
                    except json.JSONDecodeError:
                        pass
                    self._succeed(job, body)
                elif spec.fail_match and spec.fail_match in body:
                    self._fail(job, self._extract_error(body, job.remote_id))

    @staticmethod
    def _extract_error(body: str, remote_id: str | None) -> str:
        """ComfyUI failures carry the real cause deep in status.messages;
        dumping body[:500] hands the caller back the prompt graph instead."""
        try:
            data = json.loads(body)
            if isinstance(data, dict) and remote_id in data:
                data = data[remote_id]
            if isinstance(data, dict):
                msgs = (data.get("status") or {}).get("messages") or []
                parts = []
                for m in msgs:
                    if isinstance(m, list) and len(m) > 1 and m[0] == "execution_error":
                        payload = m[1] if isinstance(m[1], dict) else {}
                        parts.append(
                            "{}: {}".format(
                                payload.get("exception_type", "error"),
                                str(payload.get("exception_message", ""))[:200],
                            )
                        )
                if parts:
                    return "; ".join(parts)
        except (json.JSONDecodeError, AttributeError, TypeError):
            pass
        return body[:500]

    def _succeed(self, job: Job, body: str) -> None:
        with self._lock:
            job.state = STATE_DONE
            job.finished = self._clock()
            try:
                job.result = json.loads(body)
            except json.JSONDecodeError:
                job.result = {"raw": body}
            duration = job.finished - (job.started or job.finished)
            self._running[job.service].remove(job)
            self._tallies.setdefault(job.service, {"done": 0, "failed": 0})
            self._tallies[job.service]["done"] += 1
            # refine the ETA estimate from reality
            measured = max(1.0, duration)
            self._avg[job.service] = EWMA_ALPHA * measured + (1 - EWMA_ALPHA) * self._avg.get(job.service, measured)
            log.info("job %s done for %s in %.1fs (avg now %.1fs)", job.id, job.service, duration, self._avg[job.service])

    def _fail(self, job: Job, error: str) -> None:
        with self._lock:
            job.state = STATE_FAILED
            job.finished = self._clock()
            job.error = error
            if job in self._running.get(job.service, []):
                self._running[job.service].remove(job)
            self._tallies.setdefault(job.service, {"done": 0, "failed": 0})
            self._tallies[job.service]["failed"] += 1
            log.warning("job %s failed for %s: %s", job.id, job.service, error)