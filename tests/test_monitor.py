import json
import unittest
import urllib.request
from pathlib import Path
from tempfile import TemporaryDirectory

from stackctl.config import (
    ConfigError,
    CpuLayout,
    DispatchSpec,
    GateConfig,
    MetricsSpec,
    Probe,
    RelationsSpec,
    ServeSpec,
    Service,
    StackConfig,
)
from stackctl.monitor import Collector, Dashboard, HTML_PATH
from stackctl import units as U

EXAMPLE = Path(__file__).parent.parent / "examples" / "dual3090.toml"


def build_cfg(state_file: str) -> StackConfig:
    return StackConfig(
        name="test",
        services=[
            Service(name="haru", policy="always", cpu="latency", start_cmd="serve", vram_gib=43.0, busy_probe=Probe(kind="command", cmd="true")),
            Service(
                name="batch", policy="idle", cpu="batch", start_cmd="run", gpus=[0],
                metrics=MetricsSpec(url="http://h/queue", queue_path="queue_pending", label="queued"),
                relations=RelationsSpec(coexists_with="haru", note="streams from RAM"),
                serve=ServeSpec(),
                dispatch=DispatchSpec(kind="command", cmd="echo ok"),
            ),
            Service(
                name="heavy", policy="on-demand", start_cmd="run", vram_gib=8.0,
                relations=RelationsSpec(blocks=["haru"], note="evicts the primary"),
            ),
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
                return "LoadState=loaded\nActiveState=active\nMainPID=111\n"
            if "systemctl" in joined and "stack-batch" in joined:
                return "LoadState=loaded\nActiveState=inactive\nMainPID=0\n"
            if "systemctl" in joined and "strata-server" in joined:
                return "LoadState=not-found\nActiveState=inactive\nMainPID=0\n"
            if "compute-apps" in joined:
                return "111, 42000\n112, 800\n"   # haru main + a child process
            if "ps" in joined:
                return "PID PPID\n1 0\n111 1\n112 111\n222 1\n"
            if "nvidia-smi" in joined:
                return "0, RTX 3090, 21825, 24576, 4\n1, RTX 3090, 22202, 24576, 0\n"
            raise AssertionError(f"unexpected command: {argv}")

        self.now = 1000.0
        self.collector = Collector(
            self.cfg, user=True, probe=lambda p: True, run=fake_run, meminfo_path=str(self.meminfo),
            fetch=lambda url: '{"queue_pending": ["a", "b"]}',
            ledger_path=str(Path(self.tmp.name) / "uptime.json"),
            clock=lambda: self.now,
        )

    def test_collect_shape(self):
        snap = self.collector.collect()
        self.assertEqual(len(snap["services"]), 4)
        haru = snap["services"][0]
        self.assertTrue(haru["installed"])
        self.assertTrue(haru["active"])
        self.assertEqual(haru["pinned"], "0-15")
        self.assertTrue(haru["busy"])  # fake probe says busy
        batch = snap["services"][1]
        self.assertTrue(batch["installed"])
        self.assertFalse(batch["active"])
        heavy = snap["services"][2]
        self.assertFalse(heavy["installed"])
        strata = snap["services"][3]
        self.assertFalse(strata["installed"])
        self.assertEqual(len(snap["gpu"]), 2)
        self.assertEqual(snap["gpu"][0]["used_mib"], 21825)
        self.assertEqual(snap["memory"]["mem_available_bytes"], 116000000 * 1024)
        self.assertEqual(len(snap["loadavg"]), 3)

    def test_collect_relations_and_metrics(self):
        snap = self.collector.collect()
        batch = snap["services"][1]
        self.assertEqual(batch["metrics"], {"label": "queued", "queue": 2})  # list depth
        self.assertEqual(batch["relations"]["coexists_with"], "haru")
        self.assertEqual(batch["gpus"], [0])
        self.assertEqual(batch["served"], {"when": "any", "max_parallel": 1})
        heavy = snap["services"][2]
        self.assertEqual(heavy["relations"]["blocks"], ["haru"])  # exclusivity travels too

    def test_vram_attribution_through_process_tree(self):
        snap = self.collector.collect()
        haru = snap["services"][0]
        self.assertEqual(haru["vram_gib"], 43.0)             # declared footprint
        self.assertEqual(haru["vram_mib"], 42800)            # 42000 main + 800 child
        self.assertNotIn("vram_mib", snap["services"][1])    # inactive: nothing attributed

    def test_proc_stats_rss_and_cpu(self):
        proc = Path(self.tmp.name) / "proc"
        (proc / "111").mkdir(parents=True)
        (proc / "112").mkdir()

        def stat(pid, utime, stime, rss_pages):
            f = ["S", "1"] + ["0"] * 9 + [str(utime), str(stime)] + ["0"] * 8 + [str(rss_pages)] + ["0"] * 10
            (proc / str(pid) / "stat").write_text(" ".join([str(pid), "(x)"] + f))

        import os as _os
        hz = _os.sysconf("SC_CLK_TCK")
        stat(111, 0, 0, 17000000)  # haru main: 17M pages ≈ 65 GiB
        stat(112, 0, 0, 60)
        c = Collector(
            self.cfg, user=True, probe=lambda p: True, run=self.collector._run,
            meminfo_path=str(self.meminfo), fetch=lambda url: "{}",
            proc_root=str(proc), ledger_path=str(Path(self.tmp.name) / "led2.json"),
            clock=lambda: self.now,
        )
        c.collect()                       # baseline sample, cpu must be None
        stat(111, 200, 100, 17000000)     # 300 ticks burned in 10 s of wall
        stat(112, 10, 0, 60)
        self.now += 10
        snap = c.collect()
        haru = snap["services"][0]
        self.assertAlmostEqual(haru["cpu_pct"], 310 / hz / 10 * 100, places=1)  # 300 main + 10 child, both attributed
        self.assertAlmostEqual(haru["rss_gib"], 17000060 * 4096 / 1024 ** 3, places=1)

    def test_uptime_ledger_accumulates_and_persists(self):
        first = self.collector.collect()
        self.assertEqual(first["services"][0]["uptime_seconds"], 0)
        self.now += 3600
        self.collector.collect()
        self.now += 1800
        snap = self.collector.collect()
        self.assertEqual(snap["services"][0]["uptime_seconds"], 5400)  # 90 min active
        self.assertEqual(snap["services"][1]["uptime_seconds"], 0)     # never was active
        # a fresh collector on the same file keeps the history (restart-proof)
        again = Collector(
            self.cfg, user=True, probe=lambda p: True, run=self.collector._run,
            meminfo_path=str(self.meminfo), ledger_path=str(Path(self.collector._ledger.path)),
            clock=lambda: self.now,
        )
        snap2 = again.collect()
        self.assertEqual(snap2["services"][0]["uptime_seconds"], 5400)

    def test_dead_metrics_endpoint_is_quiet(self):
        def refuse(url):
            raise OSError("refused")

        self.collector._fetch = refuse
        snap = self.collector.collect()
        self.assertIsNone(snap["services"][1]["metrics"]["queue"])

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

            class FastCollector:
                def collect(self):
                    snap = self_snapshot
                    return snap

            self_snapshot = {
                "ts": 0.0, "loading": False,
                "services": [{"name": n} for n in ("haru", "batch", "strata")],
                "gpu": [], "memory": {}, "loadavg": [], "gate": None,
            }
            dash = Dashboard(cfg, host="127.0.0.1", port=0, user=True, poll_seconds=2,
                             collector=FastCollector())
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
    def test_serve_unit_supersedes_monitor(self):
        cfg = StackConfig.load(EXAMPLE)
        self.assertTrue(cfg.serve.enabled)
        files = U.rendered_files(cfg, "/etc/stackctl/stack.toml")
        self.assertIn(U.SERVE_UNIT, files)
        self.assertNotIn(U.MONITOR_UNIT, files)
        unit = files[U.SERVE_UNIT]
        self.assertIn("-m stackctl.cli serve", unit)
        self.assertIn("--config /etc/stackctl/stack.toml", unit)
        self.assertIn("--port 8080", unit)

    def test_standalone_monitor_when_serve_disabled(self):
        cfg = StackConfig.load(EXAMPLE)
        cfg.serve.enabled = False
        cfg.monitor.enabled = True
        files = U.rendered_files(cfg, "/etc/stackctl/stack.toml")
        self.assertIn(U.MONITOR_UNIT, files)
        self.assertNotIn(U.SERVE_UNIT, files)

    def test_html_is_packaged(self):
        self.assertTrue(HTML_PATH.exists())
        pyproject = (EXAMPLE.parent.parent / "pyproject.toml").read_text()
        self.assertIn("monitor.html", pyproject)


if __name__ == "__main__":
    unittest.main()

class TestVramCalibration(unittest.TestCase):
    """T10: a declared footprint that drifted from measured usage warns."""

    def test_thresholds(self):
        from stackctl.monitor import vram_warning
        self.assertIsNone(vram_warning(None, 100))          # blind: no verdict
        self.assertIsNone(vram_warning(5.0, None))          # unmeasured: no verdict
        self.assertIsNone(vram_warning(5.0, 6000))          # 5.9 GiB: within 1.5x
        self.assertIn("under-declared", vram_warning(5.0, 12 * 1024))   # 12 > 7.5
        self.assertIn("over-declared", vram_warning(20.0, 5000))        # 4.9 < 10
