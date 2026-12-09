"""``stackctl`` command line."""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import subprocess
import sys
from pathlib import Path

from . import __version__
from .config import ConfigError, StackConfig
from .gate import GateDaemon
from .install import Installer
from .monitor import Dashboard
from .serve import ServeServer
from . import units as U


def _log(level: str) -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s %(name)s %(levelname)s %(message)s",
    )


def _load(args: argparse.Namespace) -> StackConfig:
    try:
        return StackConfig.load(args.config)
    except ConfigError as exc:
        sys.exit(f"config error: {exc}")


def cmd_check(args: argparse.Namespace) -> None:
    cfg = _load(args)
    print(f"stack {cfg.name!r}: OK — {len(cfg.services)} service(s)")
    for s in cfg.services:
        cpu = f" [{s.cpu} CPUs]" if s.cpu else ""
        probe = " (gate input)" if s in cfg.gate_inputs else ""
        gpus = ""
        if s.gpus is not None:
            gpus = " [gpus " + "+".join(str(g) for g in s.gpus) + "]"
        elif s.gpus_auto:
            gpus = " [gpus: auto]"
        elif s.serve is not None:
            gpus = " [gpus: all cards by default]"
        print(f"  {s.name:<24} {s.policy:<10}{cpu}{gpus}{probe}")
    if shutil.which("nvidia-smi"):
        # T10: live calibration — a declared footprint that drifted from
        # measured usage warns here and on the monitor card
        try:
            from .monitor import Collector
            snap = Collector(cfg).collect()
            for entry in snap.get("services", []):
                if entry.get("vram_warn"):
                    print(f"  ! {entry['name']}: {entry['vram_warn']}")
        except Exception:  # noqa: BLE001 — check validates, it does not demand telemetry
            pass


def cmd_render(args: argparse.Namespace) -> None:
    cfg = _load(args)
    installer = Installer(cfg, args.config, python=args.python or shutil.which("python3"))
    files = installer.files()
    if args.out_dir:
        out = Path(args.out_dir)
        out.mkdir(parents=True, exist_ok=True)
        for path, text in files.items():
            dest = out / path.relative_to(installer.unit_dir)
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(text, encoding="utf-8")
            print(dest)
    else:
        for path, text in sorted(files.items()):
            print(f"===== {path} =====\n{text}")
    sysctl = U.render_sysctl(cfg)
    if sysctl:
        print(f"===== {U.SYSCTL_DIR}/{U.SYSCTL_FILE} =====\n{sysctl}")


def cmd_install(args: argparse.Namespace) -> None:
    cfg = _load(args)
    installer = Installer(cfg, args.config, prefix=Path(args.prefix), user=args.user, python=args.python)
    written = installer.install(dry_run=args.dry_run, start=not args.no_start)
    if args.dry_run:
        print(f"{len(written)} file(s) would be written")
    else:
        print(f"installed {len(written)} file(s); gate: systemctl status {U.GATE_UNIT}")


def cmd_uninstall(args: argparse.Namespace) -> None:
    cfg = _load(args)
    Installer(cfg, args.config, prefix=Path(args.prefix), user=args.user).uninstall(dry_run=args.dry_run)


def cmd_gate(args: argparse.Namespace) -> None:
    cfg = _load(args)
    daemon = GateDaemon(cfg)
    try:
        daemon.run()
    except KeyboardInterrupt:
        pass


def cmd_monitor(args: argparse.Namespace) -> None:
    cfg = _load(args)
    user = True if args.user else False if args.system else None
    dashboard = Dashboard(
        cfg,
        host=args.host or cfg.monitor.host,
        port=args.port if args.port is not None else cfg.monitor.port,
        user=user,
        poll_seconds=args.poll,
    )
    try:
        dashboard.serve_forever()
    except KeyboardInterrupt:
        pass


def cmd_serve(args: argparse.Namespace) -> None:
    cfg = _load(args)
    user = True if args.user else False if args.system else None
    server = ServeServer(
        cfg,
        host=args.host or cfg.serve.host,
        port=args.port if args.port is not None else cfg.serve.port,
        user=user,
        tick_seconds=args.tick,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


def cmd_status(args: argparse.Namespace) -> None:
    cfg = _load(args)
    state_path = Path(cfg.gate.state_file)
    if state_path.exists():
        print(json.dumps(json.loads(state_path.read_text(encoding="utf-8")), indent=2))
    else:
        print(f"no state file at {state_path} — is the gate running?")
    print()
    for service in cfg.services:
        unit = cfg.unit_name(service)
        result = subprocess.run(  # noqa: S603, S607
            ["systemctl", "is-active", "--quiet", unit], check=False
        )
        mark = "active" if result.returncode == 0 else "inactive"
        print(f"  {service.name:<24} {service.policy:<10} {unit:<28} {mark}")
    if shutil.which("nvidia-smi"):
        print()
        result = subprocess.run(  # noqa: S603, S607
            ["nvidia-smi", "--query-gpu=index,memory.used,memory.total", "--format=csv,noheader"],
            capture_output=True, text=True, check=False,
        )
        print(result.stdout.strip())


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="stackctl",
        description="Schedule a shared GPU/CPU box between realtime and bursty model services.",
    )
    parser.add_argument("--version", action="version", version=f"stackctl {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    def add_config(p: argparse.ArgumentParser, required: bool = True) -> None:
        p.add_argument("--config", "-c", default="stack.toml", help="stack TOML config (default: ./stack.toml)")

    p = sub.add_parser("check", help="validate a config and list what it declares")
    add_config(p)
    p.set_defaults(func=cmd_check)

    p = sub.add_parser("render", help="print or write the systemd files without installing")
    add_config(p)
    p.add_argument("--out-dir", help="write files here instead of printing")
    p.add_argument("--python", help="python interpreter for the gate unit (auto-detected)")
    p.set_defaults(func=cmd_render)

    p = sub.add_parser("install", help="install units + sysctl, reload systemd, start the gate")
    add_config(p)
    p.add_argument("--prefix", default="/", help="install under this root instead of / (testing)")
    p.add_argument("--user", action="store_true", help="user-level systemd in ~/.config/systemd/user, no root")
    p.add_argument("--python", help="python interpreter for the gate unit (auto-detected)")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--no-start", action="store_true", help="install units but do not enable/start anything")
    p.set_defaults(func=cmd_install)

    p = sub.add_parser("uninstall", help="remove stackctl units and sysctl file")
    add_config(p)
    p.add_argument("--prefix", default="/")
    p.add_argument("--user", action="store_true", help="uninstall user-level units from ~/.config/systemd/user")
    p.add_argument("--dry-run", action="store_true")
    p.set_defaults(func=cmd_uninstall)

    p = sub.add_parser("gate", help="run the gate daemon in the foreground")
    add_config(p)
    p.set_defaults(func=cmd_gate)

    p = sub.add_parser("monitor", help="serve the dashboard (gate banner, service cards, meters)")
    add_config(p)
    p.add_argument("--host", help="bind address (default: from [monitor])")
    p.add_argument("--port", type=int, help="bind port (default: from [monitor])")
    p.add_argument("--poll", type=float, help="snapshot refresh seconds (default: from [monitor])")
    p.add_argument("--user", action="store_true", help="read user-level units (default: auto-detect)")
    p.add_argument("--system", action="store_true", help="read system-level units")
    p.set_defaults(func=cmd_monitor)

    p = sub.add_parser("serve", help="unified endpoint: /v1/jobs gateway + monitor page on one port")
    add_config(p)
    p.add_argument("--host", help="bind address (default: from [serve])")
    p.add_argument("--port", type=int, help="bind port (default: from [serve])")
    p.add_argument("--tick", type=float, help="dispatcher tick seconds (default: from [serve])")
    p.add_argument("--user", action="store_true", help="read user-level units (default: auto-detect)")
    p.add_argument("--system", action="store_true", help="read system-level units")
    p.set_defaults(func=cmd_serve)

    p = sub.add_parser("status", help="gate state, unit states and GPU memory")
    add_config(p)
    p.set_defaults(func=cmd_status)

    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    _log("info")
    args.func(args)


if __name__ == "__main__":
    main()