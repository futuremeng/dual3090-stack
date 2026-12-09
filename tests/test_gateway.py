import unittest

from stackctl.config import (
    CpuLayout,
    DispatchSpec,
    GateConfig,
    MetricsSpec,
    RelationsSpec,
    ServeSpec,
    Service,
    StackConfig,
    Probe,
)
from stackctl.gateway import Gateway, Job, NotServed, STATE_DONE, STATE_FAILED, STATE_RUNNING


def build_cfg(comfy_extra=None, dispatch=None, serve=None):
    comfy = Service(
        name="comfyui",
        policy="shared",
        start_cmd="serve-comfy",
        on_busy="free",
        metrics=MetricsSpec(url="http://x/queue", queue_path="queue_pending"),
        relations=RelationsSpec(coexists_with="haru", note="streams from RAM"),
        **({} if comfy_extra is None else comfy_extra),
    )
    if serve is not None:
        comfy.serve = serve or ServeSpec()
        comfy.dispatch = dispatch or DispatchSpec(
            url="http://x/prompt", id_field="prompt_id",
            done_url="http://x/history/{id}", done_match="success", fail_match="error",
        )
    return StackConfig(
        name="test",
        services=[
            Service(name="haru", policy="always", start_cmd="s", busy_probe=Probe(kind="command", cmd="true")),
            comfy,
        ],
        gate=GateConfig(state_file="/tmp/does-not-exist.json"),
        cpu=CpuLayout(latency_cpus="0-15", batch_cpus="16-31"),
    )


class FakeTransport:
    """Records POSTs; serves GETs from a scripted response table."""

    def __init__(self):
        self.posts = []
        self.gets = []
        self.get_response = ("200", "{}")
        self.get_sequence = None  # when set: popped per GET until empty
        self.post_response = ("200", '{"prompt_id": "abc123"}')

    def post(self, url, body, timeout=15.0):
        self.posts.append((url, body))
        status, payload = self.post_response
        return int(status), payload

    def get(self, url, timeout=10.0):
        self.gets.append(url)
        if self.get_sequence:
            status, payload = self.get_sequence.pop(0)
            return int(status), payload
        status, payload = self.get_response
        return int(status), payload


class TestQueueing(unittest.TestCase):
    def setUp(self):
        self.cfg = build_cfg(serve=ServeSpec(avg_job_seconds=30.0))
        self.t = FakeTransport()
        self.now = 1000.0
        self.gw = Gateway(self.cfg, post=self.t.post, get=self.t.get, clock=lambda: self.now)

    def test_submit_returns_position_and_eta(self):
        j1 = self.gw.submit("comfyui", {"prompt": {"a": 1}})
        j2 = self.gw.submit("comfyui", {"prompt": {"b": 2}})
        self.assertEqual(self.gw.position(j1), 0)
        self.assertEqual(self.gw.position(j2), 1)
        self.gw.tick("idle")
        # j1 dispatched, j2 queued behind one running job
        self.assertEqual(len(self.t.posts), 1)
        self.assertEqual(j2.state, "queued")
        self.assertAlmostEqual(self.gw.eta_seconds(j2), 30.0)  # (1 ahead + 1 running) * 30

    def test_unknown_and_unserved(self):
        with self.assertRaises(Exception):
            self.gw.submit("nope", {})
        plain = build_cfg()  # no serve
        gw = Gateway(plain, post=self.t.post, get=self.t.get)
        with self.assertRaises(KeyError):
            gw.submit("comfyui", {})

    def test_cold_start_waits_for_ready(self):
        served = ServeSpec(avg_job_seconds=30.0)
        dispatch = DispatchSpec(
            url="http://x/prompt", id_field="prompt_id",
            done_url="http://x/history/{id}", done_match="success", fail_match="error",
            start_cmd="systemctl --user start stack-comfyui",
            ready_url="http://x/ready", ready_timeout=30,
        )
        cfg = build_cfg(comfy_extra={"unit": "stack-comfyui"}, dispatch=dispatch, serve=served)
        self.now = 1000.0
        self.gw = Gateway(
            cfg, post=self.t.post, get=self.t.get, clock=lambda: self.now,
            active_check=lambda s: False, sleep=lambda _s: setattr(self, "now", self.now + 2),
            spawn=lambda t: t(),
        )
        # two failed readiness probes, then the service answers
        self.t.get_sequence = [("503", "booting"), ("503", "booting"), ("200", "ok")]
        job = self.gw.submit("comfyui", {})
        self.gw.tick("idle")
        self.assertEqual(len(self.t.posts), 1)
        self.assertEqual(self.t.posts[0][0], "http://x/prompt")
        self.assertIsNotNone(job.remote_id)
        self.assertEqual(self.t.gets[:2], ["http://x/ready", "http://x/ready"])

    def test_cold_start_timeout_fails_job(self):
        served = ServeSpec(avg_job_seconds=30.0)
        dispatch = DispatchSpec(
            url="http://x/prompt", id_field="prompt_id",
            done_url="http://x/history/{id}", done_match="success", fail_match="error",
            start_cmd="boot", ready_url="http://x/ready", ready_timeout=10,
        )
        cfg = build_cfg(comfy_extra={"unit": "stack-comfyui"}, dispatch=dispatch, serve=served)
        self.now = 1000.0
        self.gw = Gateway(
            cfg, post=self.t.post, get=self.t.get,
            clock=lambda: self.now, active_check=lambda s: False,
            sleep=lambda _s: setattr(self, "now", self.now + 2),
            spawn=lambda t: t(),
        )
        self.t.get_response = ("503", "booting")
        job = self.gw.submit("comfyui", {})
        self.gw.tick("idle")  # 5 probes over 10 s, still booting → job fails
        self.assertEqual(job.state, "failed")
        self.assertIn("not ready", job.error)
        self.assertEqual(self.t.posts, [])

    def test_ready_match_gates_dispatch(self):
        served = ServeSpec(avg_job_seconds=30.0)
        dispatch = DispatchSpec(
            url="http://x/prompt", id_field="prompt_id",
            done_url="http://x/history/{id}", done_match="success", fail_match="error",
            start_cmd="boot", ready_url="http://x/health", ready_match='"loaded": true',
            ready_timeout=30,
        )
        cfg = build_cfg(comfy_extra={"unit": "stack-comfyui"}, dispatch=dispatch, serve=served)
        self.now = 1000.0
        self.gw = Gateway(
            cfg, post=self.t.post, get=self.t.get, clock=lambda: self.now,
            active_check=lambda s: False, sleep=lambda _s: setattr(self, "now", self.now + 2),
            spawn=lambda t: t(),
        )
        # /health answers 200 while the model is still loading; dispatch waits
        self.t.get_sequence = [("200", '{"status": "ok", "loaded": false}'),
                               ("200", '{"status": "ok", "loaded": true}')]
        self.gw.submit("comfyui", {})
        self.gw.tick("idle")
        self.assertEqual(self.t.gets, ["http://x/health", "http://x/health"])
        self.assertEqual(len(self.t.posts), 1)

    def test_command_dispatch_cold_starts(self):
        served = ServeSpec(avg_job_seconds=30.0)
        dispatch = DispatchSpec(kind="command", cmd="echo hi", start_cmd="boot",
                                ready_url="http://x/ready", ready_timeout=30)
        cfg = build_cfg(comfy_extra={"unit": "stack-comfyui"}, dispatch=dispatch, serve=served)
        self.now = 1000.0
        self.gw = Gateway(
            cfg, post=self.t.post, get=self.t.get, clock=lambda: self.now,
            active_check=lambda s: False, sleep=lambda _s: setattr(self, "now", self.now + 2),
            spawn=lambda t: t(),
        )
        self.t.get_response = ("200", "ok")
        job = self.gw.submit("comfyui", {})
        self.gw.tick("idle")
        self.assertEqual(job.state, "done")
        self.assertIn("hi", job.result.get("raw", ""))  # non-JSON stdout is wrapped as raw

    def test_admit_blocks_dispatch(self):
        cfg = build_cfg(serve=ServeSpec(avg_job_seconds=30.0))
        blocked = [True]
        gw = Gateway(cfg, post=self.t.post, get=self.t.get, clock=lambda: self.now,
                     admit=lambda s: not blocked[0])
        job = gw.submit("comfyui", {})
        gw.tick("idle")
        self.assertEqual(self.t.posts, [])          # no VRAM: stays queued
        self.assertEqual(job.state, "queued")
        blocked[0] = False
        gw.tick("idle")
        self.assertEqual(len(self.t.posts), 1)      # space freed: dispatch proceeds

    def test_completion_updates_eta(self):
        self.gw.submit("comfyui", {"prompt": 1})
        self.gw.tick("idle")
        job = self.cfg and next(j for j in self.gw._jobs.values())
        self.t.get_response = ("200", '{"status": {"status_str": "success"}, "outputs": {"8": {"images": [{"filename": "x.png"}]}}}')
        self.now += 20
        self.gw.tick("idle")
        self.assertEqual(job.state, STATE_DONE)
        self.assertEqual(job.result["outputs"]["8"]["images"][0]["filename"], "x.png")
        # EWMA: 0.3*20 + 0.7*30 = 27
        self.assertAlmostEqual(self.gw._avg["comfyui"], 27.0, places=1)
        # the tally survives as a cumulative counter
        summary = self.gw.summary()
        self.assertEqual(summary["services"]["comfyui"]["done_total"], 1)
        self.assertEqual(summary["services"]["comfyui"]["failed_total"], 0)

    def test_history_envelope_unwrapped(self):
        self.gw.submit("comfyui", {})
        self.gw.tick("idle")
        job = next(j for j in self.gw._jobs.values())
        self.t.get_response = ("200", '{"abc123": {"status": {"status_str": "success"}}}')
        self.now += 5
        self.gw.tick("idle")
        self.assertEqual(job.state, STATE_DONE)
        self.assertEqual(job.result["status"]["status_str"], "success")

    def test_failure_detected(self):
        self.gw.submit("comfyui", {})
        self.gw.tick("idle")
        job = next(j for j in self.gw._jobs.values())
        self.t.get_response = ("200", '{"status": {"status_str": "error"}}')
        self.gw.tick("idle")
        self.assertEqual(job.state, STATE_FAILED)

    def test_pending_history_keeps_running(self):
        self.gw.submit("comfyui", {})
        self.gw.tick("idle")
        job = next(j for j in self.gw._jobs.values())
        self.t.get_response = ("200", "{}")  # not finished yet
        self.gw.tick("idle")
        self.assertEqual(job.state, STATE_RUNNING)

    def test_idle_rule_holds_dispatch(self):
        self.cfg.served  # touch
        self.cfg.services[1].serve.when = "idle"
        self.gw.submit("comfyui", {})
        self.gw.submit("comfyui", {})
        self.gw.tick("busy")
        self.assertEqual(len(self.t.posts), 0)  # gate busy: nothing dispatched
        self.gw.tick("idle")
        self.assertEqual(len(self.t.posts), 1)  # gate idle: first goes out

    def test_cancel(self):
        j1 = self.gw.submit("comfyui", {})
        j2 = self.gw.submit("comfyui", {})
        self.assertTrue(self.gw.cancel(j2.id))
        self.assertFalse(self.gw.cancel("nope"))
        self.gw.tick("idle")
        self.assertEqual(len(self.t.posts), 1)
        self.assertEqual(self.t.posts[0][1], {"prompt": None} if False else j1.payload)

    def test_command_dispatch(self):
        dispatch = DispatchSpec(kind="command", cmd="echo done-payload")
        self.gw2 = Gateway(build_cfg(dispatch=dispatch, serve=ServeSpec()), post=self.t.post, get=self.t.get,
                           clock=lambda: self.now, spawn=lambda target: target())
        self.gw2.submit("comfyui", {"x": 1})
        self.gw2.tick("idle")
        job = next(j for j in self.gw2._jobs.values())
        self.assertEqual(job.state, STATE_DONE)
        self.assertIn("done-payload", job.result.get("raw", ""))


class TestUnitActive(unittest.TestCase):
    """_unit_active must agree with the unit install actually renders.

    serve's self-unload and _make_room already use ``_unit_of`` (stack-<name>
    when no explicit unit); the gateway checked only ``service.unit`` and
    assumed any unitless service runs — so a rendered-but-stopped service
    never cold-started. comfyui only escaped this by being always-on.
    """

    def _gw(self) -> Gateway:
        return Gateway(build_cfg())

    def test_rendered_unit_name_is_consulted(self):
        from unittest import mock

        gw = self._gw()
        svc = gw.cfg.services[1]  # comfyui: start_cmd rendered, no explicit unit
        self.assertIsNone(svc.unit)
        completed = mock.Mock(stdout="inactive\n", returncode=3)
        with mock.patch("stackctl.gateway.subprocess.run", return_value=completed) as run:
            self.assertFalse(gw._unit_active(svc))
        args = run.call_args[0][0]
        self.assertEqual(args[args.index("is-active") + 1], "stack-comfyui.service")

    def test_active_rendered_unit_passes(self):
        from unittest import mock

        gw = self._gw()
        svc = gw.cfg.services[1]
        completed = mock.Mock(stdout="active\n", returncode=0)
        with mock.patch("stackctl.gateway.subprocess.run", return_value=completed):
            self.assertTrue(gw._unit_active(svc))

    def test_no_unit_no_start_cmd_assumes_running(self):
        from unittest import mock

        gw = self._gw()
        svc = Service(name="openmaic", policy="on-demand", cpu="batch")
        with mock.patch("stackctl.gateway.subprocess.run") as run:
            self.assertTrue(gw._unit_active(svc))
        run.assert_not_called()


class TestConfigSections(unittest.TestCase):
    def _cfg(self, body: str) -> StackConfig:
        import tempfile
        from pathlib import Path

        text = (
            '[cpu]\nlatency_cpus = "0-15"\n\n'
            '[[service]]\nname = "primary"\npolicy = "always"\nstart_cmd = "s"\n' + body
        )
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "stack.toml"
            p.write_text(text)
            return StackConfig.load(p)

    def test_full_service_sections_parse(self):
        cfg = self._cfg(
            '\n[[service]]\nname = "comfy"\npolicy = "shared"\nstart_cmd = "s"\non_busy = "free"'
            '\n[service.metrics]\nurl = "http://h/queue"\nqueue_path = "queue_pending"\nlabel = "queued"'
            '\n[service.relations]\ncoexists_with = "primary"\nnote = "streams"'
            "\n[service.serve]\nwhen = \"idle\"\navg_job_seconds = 90\nmax_parallel = 2"
            '\n[service.dispatch]\nkind = "command"\ncmd = "run.sh"\n'
        )
        s = cfg.services[1]
        self.assertEqual(s.metrics.queue_path, "queue_pending")
        self.assertEqual(s.relations.coexists_with, "primary")
        self.assertEqual(s.serve.when, "idle")
        self.assertEqual(s.dispatch.kind, "command")
        self.assertEqual([x.name for x in cfg.served], ["comfy"])

    def test_serve_without_dispatch(self):
        from stackctl.config import ConfigError

        with self.assertRaises(ConfigError):
            self._cfg('\n[service.serve]\n' + '\n[[service]]\nname = "x"\npolicy = "on-demand"\n')

    def test_dispatch_without_serve(self):
        from stackctl.config import ConfigError

        with self.assertRaises(ConfigError):
            self._cfg('\n[service.dispatch]\nkind = "command"\ncmd = "c"\n')

    def test_bad_serve_when(self):
        from stackctl.config import ConfigError

        with self.assertRaises(ConfigError):
            self._cfg('\n[service.serve]\nwhen = "sometimes"\n[service.dispatch]\nkind = "command"\ncmd = "c"\n')

    def test_metrics_without_queue_path(self):
        from stackctl.config import ConfigError

        with self.assertRaises(ConfigError):
            self._cfg('\n[service.metrics]\nurl = "http://h/queue"\n')

    def test_gpus_and_blocks_parse(self):
        cfg = self._cfg(
            '\n[[service]]\nname = "heavy"\npolicy = "on-demand"\ngpus = "0, 1"'
            '\n[service.relations]\nblocks = "primary"\n'
        )
        heavy = cfg.services[1]
        self.assertEqual(heavy.gpus, [0, 1])
        self.assertEqual(heavy.relations.blocks, ["primary"])

    def test_blocks_unknown_service(self):
        from stackctl.config import ConfigError

        with self.assertRaises(ConfigError):
            self._cfg('\n[[service]]\nname = "x"\npolicy = "on-demand"\n[service.relations]\nblocks = "ghost"\n')

    def test_serve_enabled_needs_served_service(self):
        from stackctl.config import ConfigError

        with self.assertRaises(ConfigError):
            self._cfg("\n[serve]\nenabled = true\n")


if __name__ == "__main__":
    unittest.main()