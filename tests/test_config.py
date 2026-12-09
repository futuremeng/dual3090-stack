import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from stackctl.config import ConfigError, StackConfig

EXAMPLE = Path(__file__).parent.parent / "examples" / "dual3090.toml"

MINIMAL = """
[cpu]
latency_cpus = "0-15"
batch_cpus = "16-31"

[[service]]
name = "primary"
policy = "always"
start_cmd = "serve-primary"
"""


class TestMonitorConfig(unittest.TestCase):
    def test_defaults(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "stack.toml"
            path.write_text(MINIMAL)
            cfg = StackConfig.load(path)
        self.assertFalse(cfg.monitor.enabled)
        self.assertEqual((cfg.monitor.host, cfg.monitor.port), ("127.0.0.1", 8080))

    def test_enabled_parses(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "stack.toml"
            path.write_text(MINIMAL + '\n[monitor]\nenabled = true\nhost = "0.0.0.0"\nport = 9000\n')
            cfg = StackConfig.load(path)
        self.assertTrue(cfg.monitor.enabled)
        self.assertEqual((cfg.monitor.host, cfg.monitor.port), ("0.0.0.0", 9000))

    def test_bad_port(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "stack.toml"
            path.write_text(MINIMAL + "\n[monitor]\nport = 99999\n")
            with self.assertRaises(ConfigError):
                StackConfig.load(path)


class TestLoad(unittest.TestCase):
    def test_minimal(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "stack.toml"
            path.write_text(MINIMAL)
            cfg = StackConfig.load(path)
        self.assertEqual(len(cfg.services), 1)
        self.assertEqual(cfg.services[0].policy, "always")
        self.assertEqual(cfg.gate_inputs, [])

    def test_example_deployment_parses(self):
        cfg = StackConfig.load(EXAMPLE)
        names = {s.name for s in cfg.services}
        self.assertEqual(names, {"haru", "comfyui", "h3-video-worker", "mineru-popo", "jev-train", "strata", "openmaic"})
        self.assertEqual([s.name for s in cfg.gate_inputs], ["haru"])
        self.assertEqual(cfg.unit_name(cfg.services[4]), "stack-jev-train")

    def test_no_services(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "stack.toml"
            path.write_text("[stack]\nname = 'x'\n")
            with self.assertRaises(ConfigError):
                StackConfig.load(path)

    def test_no_primary(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "stack.toml"
            path.write_text(MINIMAL.replace('policy = "always"', 'policy = "on-demand"'))
            with self.assertRaises(ConfigError):
                StackConfig.load(path)


class TestValidation(unittest.TestCase):
    def _load(self, body: str) -> StackConfig:
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "stack.toml"
            path.write_text(MINIMAL + body)
            return StackConfig.load(path)

    def test_bad_policy(self):
        with self.assertRaises(ConfigError):
            self._load('\n[[service]]\nname = "x"\npolicy = "whenever"\n')

    def test_duplicate_name(self):
        with self.assertRaises(ConfigError):
            self._load('\n[[service]]\nname = "primary"\npolicy = "on-demand"\n')

    def test_bad_cpu_tier(self):
        with self.assertRaises(ConfigError):
            self._load('\n[[service]]\nname = "x"\npolicy = "on-demand"\ncpu = "middle"\n')

    def test_nightly_without_windows(self):
        with self.assertRaises(ConfigError):
            self._load('\n[[service]]\nname = "x"\npolicy = "nightly"\nstart_cmd = "train"\n')

    def test_nightly_bad_window(self):
        with self.assertRaises(ConfigError):
            self._load(
                '\n[[service]]\nname = "x"\npolicy = "nightly"\nstart_cmd = "t"\nwindows = ["25:00-26:00"]\n'
            )

    def test_idle_needs_way_to_run(self):
        with self.assertRaises(ConfigError):
            self._load('\n[[service]]\nname = "x"\npolicy = "idle"\n')

    def test_idle_with_both_launcher_and_hooks(self):
        with self.assertRaises(ConfigError):
            self._load(
                '\n[[service]]\nname = "x"\npolicy = "idle"\nstart_cmd = "t"\non_idle = "echo hi"\n'
            )

    def test_shared_without_hooks(self):
        with self.assertRaises(ConfigError):
            self._load('\n[[service]]\nname = "x"\npolicy = "shared"\nstart_cmd = "t"\n')

    def test_dispatch_start_cmd_needs_ready_url(self):
        with self.assertRaises(ConfigError):
            self._load(
                '\n[[service]]\nname = "x"\npolicy = "shared"\nstart_cmd = "t"\n'
                '[service.dispatch]\nkind = "http"\nurl = "http://x/prompt"\nid_field = "prompt_id"\n'
                'done_url = "http://x/history/{id}"\nstart_cmd = "systemctl --user start x"\n'
            )

    def test_dispatch_ready_timeout_parses(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "stack.toml"
            path.write_text(
                MINIMAL
                + '\n[[service]]\nname = "y"\npolicy = "shared"\nstart_cmd = "t"\non_busy = "free"\n'
                '[service.dispatch]\nkind = "http"\nurl = "http://x/prompt"\nid_field = "prompt_id"\n'
                'done_url = "http://x/history/{id}"\nstart_cmd = "boot"\nready_url = "http://x/ready"\n'
                'ready_timeout = 900\n[service.serve]\navg_job_seconds = 60\n'
            )
            cfg = StackConfig.load(path)
        spec = [s for s in cfg.services if s.name == "y"][0].dispatch
        self.assertEqual(spec.start_cmd, "boot")
        self.assertEqual(spec.ready_url, "http://x/ready")
        self.assertEqual(spec.ready_timeout, 900.0)

    def test_serve_min_free_gib(self):
        base = ('\n[[service]]\nname = "y"\npolicy = "shared"\nstart_cmd = "t"\non_busy = "free"\n'
                '[service.serve]\nmin_free_gib = {v}\n[service.dispatch]\nkind = "command"\ncmd = "echo"\n')
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "stack.toml"
            path.write_text(MINIMAL + base.format(v="16"))
            cfg = StackConfig.load(path)
        self.assertEqual([s for s in cfg.services if s.name == "y"][0].serve.min_free_gib, 16.0)
        with self.assertRaises(ConfigError):
            self._load(base.format(v="0"))

    def test_probe_command_requires_cmd(self):
        with self.assertRaises(ConfigError):
            self._load('\n[[service]]\nname = "x"\npolicy = "always"\nstart_cmd = "t"\nbusy_probe = { kind = "command" }\n')

    def test_probe_stdout_gt_malformed(self):
        with self.assertRaises(ConfigError):
            self._load(
                '\n[[service]]\nname = "x"\npolicy = "always"\nstart_cmd = "t"\n'
                'busy_probe = { kind = "command", cmd = "true", busy_when = "stdout-gt:" }\n'
            )

    def test_bad_cpu_list(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "stack.toml"
            path.write_text('[cpu]\nlatency_cpus = "zero-15"\n' + MINIMAL)
            with self.assertRaises(ConfigError):
                StackConfig.load(path)


if __name__ == "__main__":
    unittest.main()
    def test_serve_idle_unload_parses(self):
        cfg = StackConfig.load(self._write_toml("""
[stack]
name = "t"
[service]
name = "backup"
policy = "on-demand"
[service.serve]
idle_unload_seconds = 60
"""))
        self.assertEqual(cfg.services[0].serve.idle_unload_seconds, 60.0)
