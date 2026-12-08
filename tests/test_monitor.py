import json
import unittest
import urllib.request
from pathlib import Path
from tempfile import TemporaryDirectory

from stackctl.config import ConfigError, Service, StackConfig, GateConfig, CpuLayout, Probe
from stackctl.monitor import Collector, Dashboard, HTML_PATH
from stackctl import units as U

EXAMPLE = Path(__file__).parent.parent / "examples" / "dual3090.toml"


def build_cfg(state_file: str) -> StackConfig:
    return StackConfig(
        name="test",
        services=[
            Service(name="haru", policy="always", cpu="latency", start_cmd="serve", busy_probe=Probe(kind="command", cmd="true")),
            Service(name="batch", policy="idle", cpu="batch", start_cmd="run"),
            Service(name="strata", policy="on-demand", unit="strata-server.service"),
        ],
        gate=GateConfig(state_file=state_file),
        cpu=CpuLayout(latency_cpus="0-15", batch_cpus="16-31"),
    )


class TestCollector(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.cfg = build_cfg(str(Path(self.tmp.name) / "state.json"))
        self.meminfo = Path(self.tmp.name) / "meminfo"
        self.meminfo.write_text(
            "MemTotal:       131072000 kB\n"
            "MemFree:          1024000 kB\n"
            "MemAvailable:   116000000 kB\n"
            "SwapTotal:        8388608 kB\n"
            "SwapFree:         4194304 kB\n"
        )

        def fake_run(argv):
            joined = " ".join(argv)
            if "systemctl" in joined and "stack-haru" in joined:
                return "loaded\nactive\n"
            if "systemctl" in joined and "stack-batch" in joined:
                return "loaded\ninactive\n"
            if "systemctl" in joined and "strata-server" in joined:
                return "not-found\ninactive\n"
            if "nvidia-smi" in joined:
                return "0, RTX 3090, 21825, 24576, 4\n1, RTX 3090, 22202, 24576, 0\n"
            raise AssertionError(f"unexpected command: {argv}")

        self.collector = Collector(
            self.cfg, user=True, probe=lambda p: True, run=fake_run, meminfo_path=str(self.meminfo)
        )

    def test_collect_shape(self):
        snap = self.collector.collect()
        self.assertEqual(len(snap["services"]), 3)
        haru = snap["services"][0]
        self.assertTrue(haru["installed"])
        self.assertTrue(haru["active"])
        self.assertEqual(haru["pinned"], "0-15")
        self.assertTrue(haru["busy"])  # fake probe says busy
        batch = snap["services"][1]
        self.assertTrue(batch["installed"])
        self.assertFalse(batch["active"])
        strata = snap["services"][2]
        self.assertFalse(strata["installed"])
        self.assertEqual(len(snap["gpu"]), 2)
        self.assertEqual(snap["gpu"][0]["used_mib"], 21825)
        self.assertEqual(snap["memory"]["mem_available_bytes"], 116000000 * 1024)
        self.assertEqual(len(snap["loadavg"]), 3)

    def test_gate_state_file_is_read(self):
        (Path(self.tmp.name) / "state.json").write_text(json.dumps({"gate": "busy", "busy": ["haru"], "stack": "test", "started_by_gate": []}))
        snap = self.collector.collect()
        self.assertEqual(snap["gate"]["gate"], "busy")

    def test_missing_meminfo_is_empty(self):
        c = Collector(self.cfg, meminfo_path=str(Path(self.tmp.name) / "nope"))
        self.assertEqual(c.memory(), {})


class TestDashboardHTTP(unittest.TestCase):
    def test_serves_page_and_api(self):
        with TemporaryDirectory() as tmp:
            cfg = build_cfg(str(Path(tmp) / "state.json"))
            dash = Dashboard(cfg, host="127.0.0.1", port=0, user=True, poll_seconds=2)
            dash.start()
            try:
                base = f"http://127.0.0.1:{dash._bound_port}"
                with urllib.request.urlopen(base + "/") as r:
                    page = r.read().decode()
                self.assertEqual(r.status, 200)
                self.assertIn("stackctl", page)
                with urllib.request.urlopen(base + "/api/status") as r:
                    data = json.loads(r.read())
                self.assertFalse(data["loading"])
                self.assertEqual(len(data["services"]), 3)
                with self.assertRaises(urllib.error.HTTPError) as ctx:
                    urllib.request.urlopen(base + "/nope")
                self.assertEqual(ctx.exception.code, 404)
            finally:
                dash.stop()


class TestMonitorUnit(unittest.TestCase):
    def test_rendered_when_enabled(self):
        cfg = StackConfig.load(EXAMPLE)
        self.assertTrue(cfg.monitor.enabled)
        files = U.rendered_files(cfg, "/etc/stackctl/stack.toml")
        self.assertIn("stack-monitor.service", files)
        unit = files["stack-monitor.service"]
        self.assertIn("-m stackctl.cli monitor", unit)
        self.assertIn("--config /etc/stackctl/stack.toml", unit)
        self.assertIn("--port 8080", unit)

    def test_absent_when_disabled(self):
        cfg = StackConfig.load(EXAMPLE)
        cfg.monitor.enabled = False
        files = U.rendered_files(cfg, "/etc/stackctl/stack.toml")
        self.assertNotIn("stack-monitor.service", files)

    def test_html_is_packaged(self):
        self.assertTrue(HTML_PATH.exists())
        pyproject = (EXAMPLE.parent.parent / "pyproject.toml").read_text()
        self.assertIn("monitor.html", pyproject)


if __name__ == "__main__":
    unittest.main()