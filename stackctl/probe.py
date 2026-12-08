"""Busy probes: turn "is this service working right now?" into a bool.

Probes are cheap and stateless — one poll, one answer, no caching. Stdlib only:
``subprocess`` for command probes, ``urllib`` for HTTP, a bare socket for ports.
"""

from __future__ import annotations

import logging
import re
import socket
import subprocess
import urllib.request

from .config import Probe

log = logging.getLogger(__name__)


class ProbeError(Exception):
    """A probe could not produce an answer."""


def _command_busy(probe: Probe) -> bool:
    try:
        result = subprocess.run(
            ["/bin/sh", "-c", probe.cmd],  # noqa: S602 — config is trusted, commands are shell by design
            capture_output=True, text=True, timeout=probe.timeout_seconds, check=False,
        )
    except subprocess.TimeoutExpired:
        raise ProbeError(f"command probe timed out: {probe.cmd}")
    if probe.busy_when == "exit0":
        return result.returncode == 0
    if probe.busy_when == "exit-nonzero":
        return result.returncode != 0
    if probe.busy_when == "match":
        return re.search(probe.match, result.stdout) is not None
    if probe.busy_when.startswith("stdout-gt:"):
        threshold = int(probe.busy_when.split(":", 1)[1])
        text = result.stdout.strip()
        try:
            return int(text.splitlines()[-1]) > threshold if text else False
        except ValueError:
            raise ProbeError(f"stdout is not a number: {text!r}")
    raise ProbeError(f"unknown busy_when {probe.busy_when!r}")


def _http_busy(probe: Probe) -> bool:
    request = urllib.request.Request(probe.url, method="GET")  # noqa: S310 — config is trusted
    try:
        with urllib.request.urlopen(request, timeout=probe.timeout_seconds) as response:
            status = response.status
            body = response.read(1 << 16).decode("utf-8", "replace")
    except urllib.error.HTTPError as exc:  # a 4xx/5xx answer is an answer
        status, body = exc.code, ""
    except OSError as exc:
        raise ProbeError(f"{probe.url}: {exc}")
    if probe.busy_when == "match":
        return re.search(probe.match, body) is not None
    return 200 <= status < 400


def _port_busy(probe: Probe) -> bool:
    try:
        with socket.create_connection((probe.host, probe.port), timeout=probe.timeout_seconds):
            return True
    except OSError:
        return False


def run_probe(probe: Probe) -> bool:
    """Return True (busy). Any probe failure counts as busy: when in doubt, protect the primary."""
    try:
        if probe.kind == "command":
            return _command_busy(probe)
        if probe.kind == "http":
            return _http_busy(probe)
        return _port_busy(probe)
    except ProbeError as exc:
        log.warning("probe failed, assuming busy: %s", exc)
        return True
    except Exception:  # noqa: BLE001 — a probe must never crash the gate
        log.exception("probe crashed, assuming busy")
        return True