import socket
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory

from stackctl import probe as probe_mod
from stackctl.config import Probe
from stackctl.install import Installer
from stackctl.config import StackConfig
from stackctl import units as U

EXAMPLE = Path(__file__).parent.parent / "examples" / "dual3090.toml"


class TestProbes(unittest.TestCase):
    def test_command_exit0(self):
        self.assertTrue(probe_mod.run_probe(Probe(kind="command", cmd="true")))
        self.assertFalse(probe_mod.run_probe(Probe(kind="command", cmd="false")))

    def test_command_exit_nonzero(self):
        self.assertFalse(probe_mod.run_probe(Probe(kind="command", cmd="true", busy_when="exit-nonzero")))

    def test_command_match(self):
        probe = Probe(kind="command", cmd="echo hello", match=r"ell", busy_when="match")
        self.assertTrue(probe_mod.run_probe(probe))
        probe.match = r"xyz"
        self.assertFalse(probe_mod.run_probe(probe))

    def test_command_stdout_gt(self):
        self.assertTrue(probe_mod.run_probe(Probe(kind="command", cmd="echo 3", busy_when="stdout-gt:0")))
        self.assertFalse(probe_mod.run_probe(Probe(kind="command", cmd="echo 0", busy_when="stdout-gt:0")))

    def test_command_broken_counts_busy(self):
        probe = Probe(kind="command", cmd="echo x", busy_when="stdout-gt:0")
        self.assertTrue(probe_mod.run_probe(probe))  # not a number -> probe error -> busy

    def test_http(self):
        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):  # noqa: N802
                body = b'{"sessions": ["abc"]}'
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args):
                pass

        server = HTTPServer(("127.0.0.1", 0), Handler)
        port = server.server_address[1]
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            probe = Probe(kind="http", url=f"http://127.0.0.1:{port}/")
            self.assertTrue(probe_mod.run_probe(probe))  # 200 = busy
            probe.busy_when = "match"
            probe.match = r"sessions"
            self.assertTrue(probe_mod.run_probe(probe))
            probe.match = r"nonexistent"
            self.assertFalse(probe_mod.run_probe(probe))
        finally:
            server.shutdown()
            server.server_close()

    def test_port(self):
        sock = socket.socket()
        sock.bind(("127.0.0.1", 0))
        sock.listen(1)
        port = sock.getsockname()[1]
        try:
            self.assertTrue(probe_mod.run_probe(Probe(kind="port", host="127.0.0.1", port=port)))
            self.assertFalse(probe_mod.run_probe(Probe(kind="port", host="127.0.0.1", port=port + 1)))
        finally:
            sock.close()


class TestUnits(unittest.TestCase):
    def setUp(self):
        self.cfg = StackConfig.load(EXAMPLE)

    def test_latency_slice_pins_p_cores(self):
        text = U.render_latency_slice(self.cfg)
        self.assertIn("AllowedCPUs=0-15", text)
        # CPUAffinity works without cgroup cpuset delegation (user-level installs)
        self.assertIn("CPUAffinity=0-15", text)

    def test_haru_unit_goes_in_latency_slice(self):
        haru = next(s for s in self.cfg.services if s.name == "haru")
        text = U.render_service(self.cfg, haru)
        self.assertIn("Slice=stack-latency.slice", text)
        self.assertIn("CPUAffinity=0-15", text)  # works without cpuset delegation
        self.assertIn("WantedBy=multi-user.target", text)
        self.assertIn("ExecStart=/bin/sh -c '", text)
        # systemd 254+: space-separated, never comma
        self.assertIn("After=network-online.target stack-latency.slice", text)
        self.assertNotIn(",stack-latency.slice", text)

    def test_multiline_start_cmd_is_flattened(self):
        from stackctl.config import Service
        service = Service(name="m", policy="always", start_cmd='"""\ncd /tmp \\\n  && serve --x 1"""'.replace('"""\n', "").replace('"""', ""))
        text = U.render_service(self.cfg, service)
        exec_line = [l for l in text.splitlines() if l.startswith("ExecStart")][0]
        self.assertNotIn("\n", exec_line)
        self.assertEqual(exec_line.count("'"), 2)  # balanced quotes on one physical line

    def test_quoted_cmd_is_escaped(self):
        from stackctl.config import Service
        service = Service(name="q", policy="always", start_cmd="echo 'it works'")
        text = U.render_service(self.cfg, service)
        self.assertIn("'\\''", text)

    def test_shared_tenant_is_resident_and_batch_pinned(self):
        comfy = next(s for s in self.cfg.services if s.name == "comfyui")
        text = U.render_service(self.cfg, comfy)
        self.assertIn("Slice=stack-batch.slice", text)
        # shared services keep running: they are enabled at boot
        self.assertIn("WantedBy=multi-user.target", text.split("[Install]")[1])
        # idle/nightly tenants are not enabled at boot: no [Install] section at all
        mineru = next(s for s in self.cfg.services if s.name == "mineru-popo")
        idle_text = U.render_service(self.cfg, mineru)
        self.assertNotIn("[Install]", idle_text)

    def test_on_demand_unit_gets_dropin(self):
        strata = next(s for s in self.cfg.services if s.name == "strata")
        self.assertEqual(strata.unit, "strata-server.service")
        files = U.rendered_files(self.cfg, "/etc/stackctl/stack.toml")
        self.assertIn("strata-server.service.d/50-stackctl.conf", files)
        self.assertIn("CPUAffinity=16-31", files["strata-server.service.d/50-stackctl.conf"])

    def test_instances_render_one_unit_per_clone(self):
        from stackctl.config import Service
        worker = Service(name="w", policy="shared", cpu="batch",
                         start_cmd="serve --port {port}", on_busy="free",
                         instances=2, port_base=8188)
        self.cfg.services.append(worker)
        files = U.rendered_files(self.cfg, "/etc/stackctl/stack.toml")
        self.assertIn("stack-w-0.service", files)
        self.assertIn("stack-w-1.service", files)
        self.assertIn("serve --port 8189", files["stack-w-1.service"])
        self.assertNotIn("stack-w.service", files)

    def test_sysctl_rendered(self):
        text = U.render_sysctl(self.cfg)
        self.assertIn("vm.swappiness = 10", text)

    def test_declared_gpus_inject_cuda_visible_devices(self):
        # T5: the declaration lands in the unit environment; haru spans 0,1.
        haru = next(s for s in self.cfg.services if s.name == "haru")
        text = U.render_service(self.cfg, haru)
        self.assertIn("Environment=CUDA_VISIBLE_DEVICES=0,1", text)

    def test_auto_gpus_inject_nothing_static(self):
        from stackctl.config import Service
        service = Service(name="a", policy="on-demand", start_cmd="serve", gpus_auto=True)
        text = U.render_service(self.cfg, service)
        self.assertNotIn("CUDA_VISIBLE_DEVICES", text)  # per-job: rides on the job record

    def test_existing_unit_dropin_carries_gpus(self):
        strata = next(s for s in self.cfg.services if s.name == "strata")
        unit, dropin = U.render_dropin(self.cfg, strata)
        self.assertIn("Environment=CUDA_VISIBLE_DEVICES=0,1", dropin)

    def test_gate_unit_uses_config_flag_and_absolute_path(self):
        files = U.rendered_files(self.cfg, "/etc/stackctl/stack.toml")
        gate = files[U.GATE_UNIT]
        self.assertIn("-m stackctl.cli gate --config /etc/stackctl/stack.toml", gate)


    def test_relative_python_becomes_absolute(self):
        # ExecStart demands an absolute path; a relative --python must be
        # resolved, not passed through verbatim (systemd rejects ".venv/…").
        # It lands on the gate unit — services run their own start_cmd.
        import os
        cfg = StackConfig.load(EXAMPLE)
        with TemporaryDirectory() as tmp:
            repo = Path(tmp)
            venv = repo / ".venv" / "bin"
            venv.mkdir(parents=True)
            real = repo / "real-python"
            real.write_text("")
            real.chmod(0o755)
            (venv / "python3").symlink_to(real)
            cwd = os.getcwd()
            try:
                os.chdir(repo)
                installer = Installer(cfg, EXAMPLE, prefix=Path("/"), user=True,
                                      python=".venv/bin/python3")
            finally:
                os.chdir(cwd)
        self.assertTrue(Path(installer.python).is_absolute())
        # absolute, but the venv path survives: resolving the symlink would
        # escape the venv and systemd would run the bare interpreter
        self.assertTrue(installer.python.endswith(".venv/bin/python3"))
        gate = U.render_gate_unit(cfg, str(EXAMPLE), installer.python)
        self.assertIn(f"ExecStart={installer.python} -m stackctl.cli", gate)
        self.assertNotIn("ExecStart=.venv", gate)

class TestInstall(unittest.TestCase):
    def test_dry_run_writes_nothing(self):
        with TemporaryDirectory() as tmp:
            cfg = StackConfig.load(EXAMPLE)
            installer = Installer(cfg, EXAMPLE, prefix=Path(tmp))
            written = installer.install(dry_run=True)
            self.assertTrue(written)
            self.assertEqual(list(Path(tmp).rglob("*")), [])

    def test_prefixed_install_lays_out_files(self):
        with TemporaryDirectory() as tmp:
            cfg = StackConfig.load(EXAMPLE)
            installer = Installer(cfg, EXAMPLE, prefix=Path(tmp), python="/usr/bin/python3")
            installer.install()
            base = Path(tmp) / "etc" / "systemd" / "system"
            self.assertTrue((base / "stack-haru.service").exists())
            self.assertTrue((base / "stack-comfyui.service").exists())
            self.assertTrue((base / "stack-latency.slice").exists())
            self.assertTrue((base / "stack-gate.service").exists())
            self.assertTrue((base / "strata-server.service.d" / "50-stackctl.conf").exists())
            self.assertTrue((Path(tmp) / "etc" / "sysctl.d" / "99-stackctl.conf").exists())

    def test_user_installer_uses_user_unit_dir(self):
        from pathlib import Path as P
        from unittest.mock import patch
        cfg = StackConfig.load(EXAMPLE)
        installer = Installer(cfg, EXAMPLE, user=True)
        self.assertEqual(installer.unit_dir, P.home() / ".config" / "systemd" / "user")
        self.assertIsNone(installer.sysctl_dir)
        # --user must arrive as a single argv element, never string-split
        with patch("stackctl.install.subprocess.run") as run:
            run.return_value.returncode = 0
            installer._systemctl("daemon-reload")
        self.assertEqual(run.call_args[0][0], ["systemctl", "--user", "daemon-reload"])

    def test_uninstall_removes(self):
        with TemporaryDirectory() as tmp:
            cfg = StackConfig.load(EXAMPLE)
            installer = Installer(cfg, EXAMPLE, prefix=Path(tmp), python="/usr/bin/python3")
            installer.install()
            installer.uninstall()
            base = Path(tmp) / "etc" / "systemd" / "system"
            self.assertFalse((base / "stack-haru.service").exists())
            self.assertFalse(Path(tmp, "etc", "sysctl.d", "99-stackctl.conf").exists())


if __name__ == "__main__":
    unittest.main()