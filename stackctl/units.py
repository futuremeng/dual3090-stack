"""Render systemd slices, service units, drop-ins and sysctl files from a stack config.

Pure string generation — no systemd calls here, so ``stackctl render`` works on
any machine and ``stackctl install`` is just copy-and-reload on top.
"""

from __future__ import annotations

import re

from .config import StackConfig, expand_service

UNIT_DIR = "/etc/systemd/system"
SYSCTL_DIR = "/etc/sysctl.d"
SYSCTL_FILE = "99-stackctl.conf"
GATE_UNIT = "stack-gate.service"
GATE_SLICE = "stack-gate.slice"
SERVE_UNIT = "stack-serve.service"
MONITOR_UNIT = "stack-monitor.service"
USER_UNIT_DIR = "~/.config/systemd/user"
USER_SYSCTL_FILE = "/etc/sysctl.d/99-stackctl.conf"  # system-level even in --user mode


def _escape_exec(cmd: str) -> str:
    """Flatten newlines (TOML triple-quoted strings keep a leading one) and quote for
    ExecStart=/bin/sh -c '...'; single quotes inside need shell escaping."""
    cmd = re.sub(r"\s*\n\s*", " ", cmd).strip()
    return cmd.replace("'", "'\\''")


def render_slice(name: str, description: str, cpus: str | None) -> str:
    lines = [
        "[Unit]",
        f"Description={description}",
        "",
        "[Slice]",
    ]
    if cpus:
        # AllowedCPUs needs the cgroup cpuset controller delegated to the subtree
        # (root installs, or Delegate= in user mode); CPUAffinity is applied by
        # systemd itself with sched_setaffinity and always works. Both: the
        # kernel takes the intersection, and neither can leave a service unpinned.
        lines.append(f"AllowedCPUs={cpus}")
        lines.append(f"CPUAffinity={cpus}")
    lines.append("")
    return "\n".join(lines)


def render_latency_slice(cfg: StackConfig) -> str:
    return render_slice("stack-latency.slice", "stackctl: latency-critical services", cfg.cpu.latency_cpus)


def render_batch_slice(cfg: StackConfig) -> str:
    return render_slice("stack-batch.slice", "stackctl: bursty / batch services", cfg.cpu.batch_cpus)


def render_service(cfg: StackConfig, service) -> str | None:
    """Unit for a stackctl-managed service (created from its start_cmd)."""
    if not service.start_cmd or (service.unit and not service.clone):
        return None  # it lives in its own unit or nowhere; no unit to render
    slice_name = f"stack-{service.cpu}.slice" if service.cpu in ("latency", "batch") else None
    resident = service.policy in ("always", "shared")  # shared tenants keep running; they auto-evict models
    wants = ["multi-user.target"] if resident else []
    after = ["network-online.target"]
    if slice_name:
        after.append(slice_name)

    lines = [
        "[Unit]",
        f"Description=stackctl: {service.name} ({service.policy})",
        # systemd 254+ wants space-separated dependency lists; commas are invalid
        f"After={' '.join(after)}",
    ]
    if wants:
        lines.append(f"Wants={' '.join(wants)}")
    lines += [
        "",
        "[Service]",
        "Type=simple",
    ]
    if slice_name:
        lines.append(f"Slice={slice_name}")
        # systemd 255 ignores CPUAffinity on [Slice] in user sessions without
        # cpuset delegation; per-service it is applied with sched_setaffinity
        cpus = cfg.cpu.tier_cpus(service.cpu)
        if cpus:
            lines.append(f"CPUAffinity={cpus}")
    lines += [
        f"ExecStart=/bin/sh -c '{_escape_exec(service.start_cmd)}'",
        "Restart=on-failure",
        "RestartSec=5",
    ]
    if service.gpus:
        # T5: the declaration lands in the environment — an explicit export
        # in start_cmd still wins, because it runs inside the shell.
        lines.insert(len(lines) - 2,
                     "Environment=CUDA_VISIBLE_DEVICES=" + ",".join(str(g) for g in service.gpus))
    if resident:
        lines += ["", "[Install]", "WantedBy=multi-user.target"]
    lines.append("")
    return "\n".join(line for line in lines if not line.startswith("# "))


def render_dropin(cfg: StackConfig, service) -> tuple[str, str]:
    """Override dropping CPU affinity onto a pre-existing unit (service.unit set)."""
    cpus = cfg.cpu.tier_cpus(service.cpu) if service.cpu else None
    lines = [
        "[Service]",
        f"# installed by stackctl for stack {cfg.name!r}, service {service.name!r}",
    ]
    if service.gpus:
        lines.append("Environment=CUDA_VISIBLE_DEVICES=" + ",".join(str(g) for g in service.gpus))
    if cpus:
        lines.append(f"CPUAffinity={cpus}")
    else:
        lines.append("CPUAffinity=")  # clear affinity: unpin
    lines.append("")
    return service.unit, "\n".join(lines)


def render_sysctl(cfg: StackConfig) -> str | None:
    if cfg.tune.swappiness is None:
        return None
    return "\n".join([
        f"# installed by stackctl for stack {cfg.name!r}",
        f"vm.swappiness = {cfg.tune.swappiness}",
        "",
    ])


def render_gate_unit(cfg: StackConfig, config_path: str, python: str = "/usr/bin/python3") -> str:
    return "\n".join([
        "[Unit]",
        f"Description=stackctl gate for stack {cfg.name!r}",
        "After=network-online.target",
        "",
        "[Service]",
        "Type=exec",
        f"Slice={GATE_SLICE}",
        f"ExecStart={python} -m stackctl.cli gate --config {config_path}",
        "Restart=always",
        "RestartSec=3",
        "",
        "[Install]",
        "WantedBy=multi-user.target",
        "",
    ])


def render_monitor_unit(cfg: StackConfig, config_path: str, python: str = "/usr/bin/python3") -> str:
    return "\n".join([
        "[Unit]",
        f"Description=stackctl monitor for stack {cfg.name!r}",
        "After=network-online.target",
        "",
        "[Service]",
        "Type=exec",
        f"ExecStart={python} -m stackctl.cli monitor --config {config_path} --host {cfg.monitor.host} --port {cfg.monitor.port}",
        "Restart=always",
        "RestartSec=3",
        "",
        "[Install]",
        "WantedBy=multi-user.target",
        "",
    ])


def render_serve_unit(cfg: StackConfig, config_path: str, python: str = "/usr/bin/python3") -> str:
    return "\n".join([
        "[Unit]",
        f"Description=stackctl serve (gateway + monitor) for stack {cfg.name!r}",
        "After=network-online.target",
        "",
        "[Service]",
        "Type=exec",
        f"ExecStart={python} -m stackctl.cli serve --config {config_path} --host {cfg.serve.host} --port {cfg.serve.port}",
        "Restart=always",
        "RestartSec=3",
        "",
        "[Install]",
        "WantedBy=multi-user.target",
        "",
    ])


def rendered_files(cfg: StackConfig, config_path: str, python: str = "/usr/bin/python3") -> dict[str, str]:
    """Everything ``stackctl install`` would write, keyed by path under the unit dir."""
    files: dict[str, str] = {}
    if cfg.cpu.latency_cpus:
        files["stack-latency.slice"] = render_latency_slice(cfg)
    if cfg.cpu.batch_cpus:
        files["stack-batch.slice"] = render_batch_slice(cfg)
    for service in cfg.services:
        for clone in expand_service(service):
            unit = render_service(cfg, clone)
            if unit:
                files[f"{clone.unit or f'stack-{clone.name}'}.service"] = unit
            if clone.unit and clone.cpu and (service.unit or clone.instance is None):
                unit_name, dropin = render_dropin(cfg, clone)
                files[f"{unit_name}.d/50-stackctl.conf"] = dropin
    files[GATE_UNIT] = render_gate_unit(cfg, config_path, python)
    files[GATE_SLICE] = render_slice(GATE_SLICE, "stackctl: gate daemon", None)
    # serve hosts the page too: it supersedes a standalone monitor on the port
    if cfg.serve.enabled:
        files[SERVE_UNIT] = render_serve_unit(cfg, config_path, python)
    elif cfg.monitor.enabled:
        files[MONITOR_UNIT] = render_monitor_unit(cfg, config_path, python)
    return files