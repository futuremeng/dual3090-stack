"""Install and uninstall: copy rendered units into place, reload systemd.

Everything lands in predictable places so a human can always audit it:

* ``/etc/systemd/system/stack-*.service|slice`` — one unit per service with a
  ``start_cmd``, plus the gate itself;
* ``/etc/systemd/system/<existing-unit>.d/50-stackctl.conf`` — CPU drop-ins for
  services you already run as units;
* ``/etc/sysctl.d/99-stackctl.conf`` — optional machine tuning.

``--prefix`` relocates all of it (tests, containers, dry runs).
"""

from __future__ import annotations

import logging
import shutil
import subprocess
from pathlib import Path

from .config import StackConfig
from . import units as U

log = logging.getLogger(__name__)


class Installer:
    def __init__(self, cfg: StackConfig, config_path: str | Path, *, prefix: Path = Path("/"), user: bool = False, python: str | None = None) -> None:
        self.cfg = cfg
        self.config_path = Path(config_path).resolve()  # the gate unit runs with no cwd
        self.user = user
        self.prefix = Path(prefix)
        # relative interpreter paths (like .venv/bin/python3) must become absolute:
        # systemd ExecStart refuses them
        if python:
            # which() returns a relative path verbatim when given one with a
            # slash; ExecStart demands absolute — but do NOT resolve symlinks:
            # .venv/bin/python3 is a symlink, and resolving it escapes the venv.
            found = shutil.which(python)
            path = Path(found or python)
            self.python = str(path if path.is_absolute() else Path.cwd() / path)
        else:
            self.python = shutil.which("python3") or "/usr/bin/python3"
        if user:
            # no root needed: units live in ~/.config/systemd/user (autologin or linger)
            self.unit_dir = Path.home() / ".config" / "systemd" / "user"
            self.sysctl_dir: Path | None = None
        else:
            self.unit_dir = self.prefix / U.UNIT_DIR.lstrip("/")
            self.sysctl_dir = self.prefix / U.SYSCTL_DIR.lstrip("/")

    # -- install -----------------------------------------------------------

    def files(self) -> dict[Path, str]:
        rendered = U.rendered_files(self.cfg, str(self.config_path), self.python)
        return {self.unit_dir / name: text for name, text in rendered.items()}

    def install(self, *, dry_run: bool = False, start: bool = True) -> list[Path]:
        written: list[Path] = []
        planned = self.files()
        sysctl = U.render_sysctl(self.cfg) if self.sysctl_dir else None
        if sysctl:
            planned[self.sysctl_dir / U.SYSCTL_FILE] = sysctl
        elif self.user and U.render_sysctl(self.cfg):
            log.info("note: [tune] swappiness needs root; add %s manually", U.USER_SYSCTL_FILE)

        for path, text in sorted(planned.items()):
            log.info("%s %s", "would write" if dry_run else "writing", path)
            written.append(path)
            if dry_run:
                continue
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")

        if not dry_run and self._can_use_systemctl():
            self._systemctl("daemon-reload")
            if start:
                self._start_everything()
        return written

    def _can_use_systemctl(self) -> bool:
        return self.user or self.prefix == Path("/")

    def _start_everything(self) -> None:
        for name in ("stack-latency.slice", "stack-batch.slice", U.GATE_SLICE):
            if (self.unit_dir / name).exists():
                self._systemctl("enable", "--now", name, check=False)
        for service in self.cfg.services_named("always", "shared"):
            self._systemctl("enable", "--now", self.cfg.unit_name(service), check=False)
        self._systemctl("enable", "--now", U.GATE_UNIT)
        for name in (U.MONITOR_UNIT, U.SERVE_UNIT):
            if (self.unit_dir / name).exists():
                self._systemctl("enable", "--now", name, check=False)

    def uninstall(self, *, dry_run: bool = False) -> None:
        targets = list(self.unit_dir.glob("stack-*"))
        targets += list(self.unit_dir.glob("*.d/50-stackctl.conf"))
        sysctl = self.sysctl_dir / U.SYSCTL_FILE if self.sysctl_dir else None
        if sysctl and sysctl.exists():
            targets.append(sysctl)
        for path in targets:
            log.info("%s %s", "would remove" if dry_run else "removing", path)
            if not dry_run:
                path.unlink(missing_ok=True)
                parent = path.parent
                if parent.name.endswith(".d") and not any(parent.iterdir()):
                    parent.rmdir()
        if not dry_run and (self.prefix == Path("/") or self.user):
            self._systemctl("daemon-reload")

    # -- helpers -----------------------------------------------------------

    def _systemctl(self, *args: str, check: bool = True) -> None:
        cmd = ["systemctl", *(["--user"] if self.user else []), *args]
        log.info("$ %s", " ".join(cmd))
        result = subprocess.run(cmd, capture_output=True, text=True, check=False)  # noqa: S603
        if result.returncode != 0 and check:
            log.warning("systemctl %s failed: %s", " ".join(args), result.stderr.strip())


def install(cfg: StackConfig, config_path: str | Path, **kwargs) -> list[Path]:
    return Installer(cfg, config_path, **kwargs).install(**kwargs)


def uninstall(cfg: StackConfig, config_path: str | Path, **kwargs) -> None:
    Installer(cfg, config_path, **kwargs).uninstall(**kwargs)