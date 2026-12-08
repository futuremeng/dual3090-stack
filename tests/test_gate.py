import unittest
from datetime import datetime
from tempfile import TemporaryDirectory
from pathlib import Path

from stackctl.config import Probe, Service, StackConfig, GateConfig, CpuLayout
from stackctl.gate import GateDaemon, GATE_BUSY, GATE_IDLE, GATE_UNKNOWN, in_window


def build_cfg() -> StackConfig:
    services = [
        Service(name="haru", policy="always", start_cmd="serve",
                busy_probe=Probe(kind="command", cmd="true")),
        Service(name="comfy", policy="shared", start_cmd="serve",
                on_busy="free-vram", on_idle="reload-vram"),
        Service(name="batch", policy="idle", start_cmd="run-batch"),
    ]
    return StackConfig(name="test", services=services, gate=GateConfig(idle_after_minutes=0.0, poll_seconds=1))


class FakeClock:
    def __init__(self, dt: datetime):
        self.dt = dt

    def __call__(self) -> datetime:
        return self.dt


class TestGate(unittest.TestCase):
    def setUp(self):
        with TemporaryDirectory() as tmp:
            self.tmp = tmp
            self.cfg = build_cfg()
            self.cfg.gate.state_file = str(Path(tmp) / "state.json")
            self.actions: list[str] = []
            self.busy = True
            self.clock = FakeClock(datetime(2026, 1, 1, 12, 0))
            self.daemon = GateDaemon(
                self.cfg,
                probe=lambda p: self.busy,
                run_action=self.actions.append,
                wallclock=self.clock,
            )

    def test_unknown_to_busy_immediate(self):
        self.busy = True
        self.daemon.tick()
        self.assertEqual(self.daemon.gate_state, GATE_BUSY)

    def test_busy_to_idle_after_threshold(self):
        self.busy = False
        self.daemon.tick()
        self.assertEqual(self.daemon.gate_state, GATE_UNKNOWN)  # timer just started
        self.daemon.tick()
        self.assertEqual(self.daemon.gate_state, GATE_IDLE)     # threshold 0 reached

    def test_threshold_holds_until_quiet_enough(self):
        self.cfg.gate.idle_after_minutes = 30
        self.busy = False
        for _ in range(5):
            self.daemon.tick()
        self.assertNotEqual(self.daemon.gate_state, GATE_IDLE)

    def test_shared_hooks_fire_on_transitions_only(self):
        self.busy = True
        self.daemon.tick()
        self.assertEqual(self.actions, [])                       # unknown -> busy: no hooks
        self.busy = False
        self.daemon.tick(); self.daemon.tick()                   # -> idle
        self.assertIn("reload-vram", self.actions)
        before = len(self.actions)
        self.daemon.tick()                                       # stays idle
        self.assertEqual(len(self.actions), before)
        self.busy = True
        self.daemon.tick()
        self.assertIn("free-vram", self.actions)

    def test_idle_service_start_stop(self):
        self.busy = True
        self.daemon.tick()
        self.assertNotIn("systemctl --no-block start stack-batch", self.actions)
        self.busy = False
        self.daemon.tick(); self.daemon.tick()
        self.assertIn("systemctl --no-block start stack-batch", self.actions)
        self.busy = True
        self.daemon.tick()
        self.assertIn("systemctl --no-block stop stack-batch", self.actions)

    def test_idle_hook_service(self):
        self.cfg.services.append(
            Service(name="hookjob", policy="idle", on_idle="queue-drain", on_busy="queue-halt")
        )
        self.busy = True
        self.daemon.tick()
        self.busy = False
        self.daemon.tick(); self.daemon.tick()
        self.assertIn("queue-drain", self.actions)
        self.busy = True
        self.daemon.tick()
        self.assertIn("queue-halt", self.actions)

    def test_probe_error_counts_as_busy(self):
        from stackctl import probe as probe_mod
        daemon = GateDaemon(self.cfg, probe=probe_mod.run_probe, wallclock=self.clock)
        self.cfg.services[0].busy_probe = Probe(kind="command", cmd="echo notanumber", busy_when="stdout-gt:0")
        daemon.tick()
        self.assertEqual(daemon.gate_state, GATE_BUSY)  # broken probe protects the primary

    def test_closed_port_counts_as_idle(self):
        from stackctl import probe as probe_mod
        daemon = GateDaemon(self.cfg, probe=probe_mod.run_probe, wallclock=self.clock)
        self.cfg.services[0].busy_probe = Probe(kind="port", host="127.0.0.1", port=1)
        daemon.tick()
        self.daemon_state = daemon
        self.assertEqual(daemon.last_busy, [])

    def test_state_file_written(self):
        self.busy = False
        self.daemon.tick(); self.daemon.tick()
        import json
        state = json.loads((Path(self.tmp) / "state.json").read_text())
        self.assertEqual(state["gate"], GATE_IDLE)
        self.assertEqual(state["busy"], [])


class TestWindows(unittest.TestCase):
    def test_simple_window(self):
        self.assertTrue(in_window(datetime(2026, 1, 1, 3, 0), "01:00-08:00"))
        self.assertFalse(in_window(datetime(2026, 1, 1, 9, 0), "01:00-08:00"))

    def test_midnight_crossing(self):
        self.assertTrue(in_window(datetime(2026, 1, 1, 23, 30), "22:00-06:00"))
        self.assertTrue(in_window(datetime(2026, 1, 1, 3, 0), "22:00-06:00"))
        self.assertFalse(in_window(datetime(2026, 1, 1, 12, 0), "22:00-06:00"))

    def test_nightly_service_lifecycle(self):
        with TemporaryDirectory() as tmp:
            cfg = build_cfg()
            cfg.gate.state_file = str(Path(tmp) / "state.json")
            cfg.services.append(
                Service(name="train", policy="nightly", cpu="batch",
                        start_cmd="train", windows=["22:00-06:00"])
            )
            actions: list[str] = []
            clock = FakeClock(datetime(2026, 1, 1, 21, 0))
            daemon = GateDaemon(cfg, probe=lambda p: False, run_action=actions.append, wallclock=clock)
            daemon.tick()
            self.assertNotIn("systemctl --no-block start stack-train", actions)
            clock.dt = datetime(2026, 1, 1, 22, 30)
            daemon.tick()
            self.assertIn("systemctl --no-block start stack-train", actions)
            daemon.tick()  # still inside: no second start
            self.assertEqual(actions.count("systemctl --no-block start stack-train"), 1)
            clock.dt = datetime(2026, 1, 1, 7, 0)
            daemon.tick()
            self.assertIn("systemctl --no-block stop stack-train", actions)


if __name__ == "__main__":
    unittest.main()