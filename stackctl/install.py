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
    def __init__(self, cfg: StackConfig, config_path: str | Path, *, prefix: Path = Path("/"), python: str | None = None) -> None:
        self.cfg = cfg
        self.config_path = Path(config_path)
        self.prefix = Path(prefix)
        self.python = python or shutil.which("python3") or "/usr/bin/python3"
        self.unit_dir = self.prefix / U.UNIT_DIR.lstrip("/")
        self.sysctl_dir = self.prefix / U.SYSCTL_DIR.lstrip("/")

    # -- install -----------------------------------------------------------

    def files(self) -> dict[Path, str]:
        rendered = U.rendered_files(self.cfg, str(self.config_path), self.python)
        return {self.unit_dir / name: text for name, text in rendered.items()}

    def install(self, *, dry_run: bool = False, start: bool = True) -> list[Path]:
        written: list[Path] = []
        planned = self.files()
        sysctl = U.render_sysctl(self.cfg)
        if sysctl:
            planned[self.sysctl_dir / U.SYSCTL_FILE] = sysctl

        for path, text in sorted(planned.items()):
            log.info("%s %s", "would write" if dry_run else "writing", path)
            written.append(path)
            if dry_run:
                continue
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")

        if dry_run or self.prefix != Path("/"):
            return written

        self._systemctl("daemon-reload")
        if start:
            for name in ("stack-latency.slice", "stack-batch.slice", U.GATE_SLICE):
                if self.unit_dir / name.exists():
                    self._systemctl("enable", "--now", name, check=False)
            for service in self.cfg.services_named("always"):
                self._systemctl("enable", "--now", self.cfg.unit_name(service), check=False)
            self._systemctl("enable", "--now", U.GATE_UNIT)
        return written

    def uninstall(self, *, dry_run: bool = False) -> None:
        targets = list(self.unit_dir.glob("stack-*"))
        targets += list(self.unit_dir.glob("*.d/50-stackctl.conf"))
        sysctl = self.sysctl_dir / U.SYSCTL_FILE
        if sysctl.exists():
            targets.append(sysctl)
        for path in targets:
            log.info("%s %s", "would remove" if dry_run else "removing", path)
            if not dry_run:
                path.unlink(missing_ok=True)
                parent = path.parent
                if parent.name.endswith(".d") and not any(parent.iterdir()):
                    parent.rmdir()
        if not dry_run and self.prefix == Path("/"):
            self._systemctl("daemon-reload")

    # -- helpers -----------------------------------------------------------

    def _systemctl(self, *args: str, check: bool = True) -> None:
        cmd = ["systemctl", *args]
        log.info("$ %s", " ".join(cmd))
        result = subprocess.run(cmd, capture_output=True, text=True, check=False)  # noqa: S603
        if result.returncode != 0 and check:
            log.warning("systemctl %s failed: %s", " ".join(args), result.stderr.strip())


def install(cfg: StackConfig, config_path: str | Path, **kwargs) -> list[Path]:
    return Installer(cfg, config_path, **kwargs).install(**kwargs)


def uninstall(cfg: StackConfig, config_path: str | Path, **kwargs) -> None:
    Installer(cfg, config_path, **kwargs).uninstall(**kwargs)