import json
import unittest
import urllib.error
import urllib.request

from stackctl.config import DispatchSpec, GateConfig, ServeSpec, Service, StackConfig
from stackctl.gateway import Gateway
from stackctl.serve import ServeServer

try:  # works both under `unittest discover -s tests` and `tests.test_serve`
    from .test_gateway import FakeTransport, build_cfg
except ImportError:
    from test_gateway import FakeTransport, build_cfg


def req(url, method="GET", body=None):
    data = json.dumps(body).encode() if body is not None else None
    request = urllib.request.Request(url, data=data, method=method, headers={"Content-Type": "application/json"} if data else {})
    try:
        with urllib.request.urlopen(request, timeout=10) as r:
            return r.status, r.read().decode()
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode()


class TestVramAdmission(unittest.TestCase):
    def _server(self, min_free=16.0, comfy_gpus=(0,), haru_busy=False):
        cfg = build_cfg(serve=ServeSpec(avg_job_seconds=30.0, min_free_gib=min_free))
        comfy, haru = cfg.services[1], cfg.services[0]
        comfy.gpus = list(comfy_gpus)
        haru.gpus = [0, 1]   # no explicit unit: admission falls back to stack-haru.service
        extra = Service(name="extra", policy="on-demand", on_busy="free")
        extra.gpus = [0]     # a second idle co-tenant with a free hook
        cfg.services.append(extra)
        cmds = []
        server = ServeServer(cfg, host="127.0.0.1", port=0, user=True,
                             tick_seconds=99.0, run=cmds.append)

        class FakeCol:
            def gpu(self):
                return [
                    {"index": 0, "used_mib": 22915, "total_mib": 24576, "util_pct": 11, "name": "3090"},
                    {"index": 1, "used_mib": 22467, "total_mib": 24576, "util_pct": 0, "name": "3090"},
                ]
        server.collector = FakeCol()
        server._snapshot = {"services": [
            {"name": "haru", "gpus": [0, 1], "active": True, "busy": haru_busy},
            {"name": "comfyui", "gpus": list(comfy_gpus), "active": True, "busy": False},
            {"name": "extra", "gpus": [0], "active": True, "busy": False},
        ]}
        return server, cmds, comfy

    def test_evicts_idle_occupant(self):
        server, cmds, comfy = self._server()
        clock = [1000.0]
        server._monotonic = lambda: clock[0]
        self.assertFalse(server._admit(comfy))       # 1.6 GiB free < 16 → waits
        self.assertEqual(cmds, ["systemctl --user stop stack-haru.service", "free"])
        self.assertEqual(server._evicted, {"haru", "extra"})
        self.assertFalse(server._admit(comfy))       # within the 10 s throttle: no repeat
        self.assertEqual(len(cmds), 2)
        clock[0] += 11                               # throttle expired: retry the evicts
        self.assertFalse(server._admit(comfy))
        self.assertEqual(len(cmds), 4)

    def test_busy_occupant_blocks_without_evicting(self):
        server, cmds, comfy = self._server(haru_busy=True)
        self.assertFalse(server._admit(comfy))
        self.assertEqual(cmds, [])

    def test_enough_room_passes_through(self):
        server, cmds, comfy = self._server(min_free=1.0)
        self.assertTrue(server._admit(comfy))
        self.assertEqual(cmds, [])

    def test_undeclared_need_passes_through(self):
        server, cmds, comfy = self._server()
        comfy.serve.min_free_gib = None
        self.assertTrue(server._admit(comfy))
        self.assertEqual(cmds, [])

    def test_restore_after_queues_drain(self):
        server, cmds, comfy = self._server()
        clock = [1000.0]
        server._monotonic = lambda: clock[0]
        self.assertFalse(server._admit(comfy))
        cmds.clear()
        server._restore_evictions()                  # drained: re-issue comfyui's free hook
        self.assertEqual(cmds, ["free"])             # and start a 20 s grace period
        self.assertGreater(server._restore_after, 1000.0)
        clock[0] += 21                               # grace passed → restore runs
        cmds.clear()
        server._restore_evictions()
        self.assertEqual(cmds, [
            "systemctl --user start stack-extra.service",
            "systemctl --user start stack-haru.service",
        ])
        self.assertEqual(server._evicted, set())

    def test_restore_deferred_until_vram_actually_frees(self):
        # A restart is admission for the way back: a running job still holds
        # the card, so the 43 GB reload waits instead of racing it.
        server, cmds, comfy = self._server()
        server._service(comfy.name).vram_gib = 18.0
        server._service("haru").vram_gib = 43.0
        server._service("extra").vram_gib = 10.0
        clock = [1000.0]
        server._monotonic = lambda: clock[0]
        server._admit(comfy)
        cmds.clear()
        server._restore_evictions()                  # first drain: free hooks
        cmds.clear()
        clock[0] += 21                               # grace passed
        server._restore_evictions()
        # gpu 0 has 1.6 GiB free: every restart defers — and the deferred
        # cycle keeps making room instead of stalling silently
        self.assertEqual(cmds, [
            "systemctl --user stop stack-haru.service",
            "free", "free",
        ])
        self.assertGreater(server._restore_after, 1000.0)
        self.assertEqual(server._evicted, {"haru", "extra", "comfyui"})

        class FreeingCol:
            def gpu(self):
                return [
                    {"index": 0, "used_mib": 1200, "total_mib": 24576, "util_pct": 0, "name": "3090"},
                    {"index": 1, "used_mib": 500, "total_mib": 24576, "util_pct": 0, "name": "3090"},
                ]
        server.collector = FreeingCol()
        clock[0] += 11
        cmds.clear()
        server._restore_evictions()
        self.assertEqual(cmds, [
            "systemctl --user start stack-comfyui.service",
            "systemctl --user start stack-extra.service",
            "systemctl --user start stack-haru.service",
        ])
        self.assertEqual(server._evicted, set())
        self.assertEqual(server._restore_after, 0.0)

    def test_restore_waits_while_jobs_run(self):
        server, cmds, comfy = self._server()
        self.assertFalse(server._admit(comfy))
        cmds.clear()
        server.gateway.submit("comfyui", {})          # a job in flight keeps haru down
        server._restore_evictions()
        self.assertEqual(cmds, [])
        self.assertEqual(server._restore_after, 0.0)  # timer disarmed while busy
        self.assertEqual(server._evicted, {"haru", "extra"})


    def test_escalates_to_hard_stop_after_three_soft_tries(self):
        # ComfyUI's /free moved 19 GB once and 3.5 GB another time. After
        # three requests that freed nothing, admission stops the unit.
        server, cmds, comfy = self._server()
        clock = [1000.0]
        server._monotonic = lambda: clock[0]
        server._admit(comfy)                    # first pass: unit-stop haru, "free" extra
        self.assertEqual(cmds, ["systemctl --user stop stack-haru.service", "free"])
        frees = 0
        for _ in range(2):
            clock[0] += 11
            cmds.clear()
            server._admit(comfy)
            frees += sum(1 for c in cmds if c == "free")
        self.assertEqual(frees, 2)              # tries 2-3: soft hook again
        cmds.clear()
        clock[0] += 11
        server._admit(comfy)                    # try 4: escalate
        self.assertIn("systemctl --user stop stack-extra.service", cmds)
        self.assertNotIn("free", cmds)

    def test_successful_admission_forgets_the_tries(self):
        server, cmds, comfy = self._server()
        server._evict_tries["extra"] = 3

        class FreeingCol:
            def gpu(self):
                return [
                    {"index": 0, "used_mib": 1200, "total_mib": 24576, "util_pct": 0, "name": "3090"},
                    {"index": 1, "used_mib": 500, "total_mib": 24576, "util_pct": 0, "name": "3090"},
                ]
        server.collector = FreeingCol()
        self.assertTrue(server._admit(comfy))   # 23 GiB free ≥ 16
        self.assertEqual(server._evict_tries, {})



    def test_mid_job_tenant_is_waited_out(self):
        # A tenant cold-starting a model still counts as working: its job
        # waits in the gateway, and evicting it mid-load fails that job.
        server, cmds, comfy = self._server()
        clock = [1000.0]
        server._monotonic = lambda: clock[0]

        class BusyGw:
            def summary(self):
                return {"services": {"extra": {"queued": 1, "running": 0}}, "jobs": []}

        server.gateway = BusyGw()
        self.assertFalse(server._admit(comfy))
        self.assertEqual(cmds, ["systemctl --user stop stack-haru.service"])
        self.assertNotIn("free", cmds)          # extra has a live job: never evicted
    def test_deferred_restore_keeps_making_room(self):
        # A silent defer once stalled a box: cached 19 GB blocked the 43 GB
        # reload and nobody kept making room. Deferred cycles re-issue hooks.
        server, cmds, comfy = self._server()
        server._service("haru").vram_gib = 43.0
        server._service("extra").vram_gib = 10.0
        clock = [1000.0]
        server._monotonic = lambda: clock[0]
        server._admit(comfy)                 # evicts haru + extra
        cmds.clear()
        server._restore_evictions()          # first drain: hooks + 20 s grace
        cmds.clear()
        clock[0] += 21                       # grace passed; VRAM still tight
        server._restore_evictions()          # deferred: keep making room
        self.assertIn("free", cmds)          # hooks re-issued for the evicted
        self.assertIn("systemctl --user stop stack-haru.service", cmds)
        self.assertGreater(server._restore_after, 1000.0)   # cycle re-arms


class TestPlan(unittest.TestCase):
    """Negotiation, not preemption: ask what a job would face before you
    owe the box one — and let an open reservation window defer strangers."""

    def _server(self, wall_hour=12, gpu0_used=22915):
        import datetime as _dt
        cfg = build_cfg(serve=ServeSpec(avg_job_seconds=30.0, min_free_gib=16.0))
        comfy = cfg.services[1]
        comfy.gpus = [0]
        cfg.services[0].gpus = [0, 1]   # the ledger reads config, not the snapshot mirror
        night = Service(name="night", policy="on-demand")
        night.serve = ServeSpec(avg_job_seconds=30.0, window="01:00-08:00")
        night.gpus = [0]
        cfg.services.append(night)
        cmds = []
        server = ServeServer(cfg, host="127.0.0.1", port=0, user=True,
                             tick_seconds=99.0, run=cmds.append,
                             wall=lambda: _dt.datetime(2026, 12, 9, wall_hour, 0))
        clock = [1000.0]
        server._monotonic = lambda: clock[0]
        server._snapshot = {"services": [
            {"name": "haru", "gpus": [0, 1], "active": True, "busy": False},
            {"name": "comfyui", "gpus": [0], "active": True, "busy": False},
            {"name": "night", "gpus": [0], "active": False, "busy": False},
        ]}

        class Col:
            def gpu(self):
                return [
                    {"index": 0, "used_mib": gpu0_used, "total_mib": 24576, "util_pct": 0, "name": "3090"},
                    {"index": 1, "used_mib": 500, "total_mib": 24576, "util_pct": 0, "name": "3090"},
                ]
        server.collector = Col()
        state = {"comfyui": {"queued": 0, "running": 0}, "night": {"queued": 0, "running": 0}}

        class FakeGw:
            def summary(self):
                svcs = {n: dict(v, avg_job_seconds=30.0) for n, v in state.items()}
                return {"services": svcs, "jobs": []}
        server.gateway = FakeGw()
        return server, cmds, comfy, state, clock

    def test_plan_reports_eviction_and_next(self):
        server, cmds, comfy, state, clock = self._server()
        p = server.plan("comfyui")
        self.assertEqual(p["admit"], "evicts:haru")
        self.assertEqual(p["evicts"], ["haru"])
        self.assertTrue(p["next"])           # a short eviction is still a yes
        self.assertEqual(p["behind"], 0)
        self.assertEqual(cmds, [])           # plan reports; it does not act

    def test_plan_counts_owed_requests(self):
        server, cmds, comfy, state, clock = self._server()
        state["comfyui"] = {"queued": 2, "running": 0}
        p = server.plan("comfyui")
        self.assertEqual(p["behind"], 2)
        self.assertEqual(p["eta_seconds"], 60.0)
        self.assertFalse(p["next"])

    def test_plan_waits_for_a_working_tenant(self):
        server, cmds, comfy, state, clock = self._server()
        server._snapshot["services"][0]["busy"] = True
        p = server.plan("comfyui")
        self.assertEqual(p["admit"], "waits:haru")
        self.assertFalse(p["next"])

    def test_open_window_defers_others_but_not_its_owner(self):
        server, cmds, comfy, state, clock = self._server(wall_hour=3)
        state["night"] = {"queued": 1, "running": 0}
        p = server.plan("comfyui")
        self.assertEqual(p["admit"], "deferred:night")
        self.assertFalse(p["next"])
        self.assertFalse(server._admit(comfy))       # dispatch waits…
        self.assertEqual(cmds, [])                   # …and nobody gets evicted
        self.assertTrue(server._admit(server._service("night")))  # owner passes


class TestServeHTTP(unittest.TestCase):
    def setUp(self):
        self.cfg = build_cfg(serve=ServeSpec(avg_job_seconds=30.0))
        self.t = FakeTransport()
        self.now = 1000.0
        self.gw = Gateway(self.cfg, post=self.t.post, get=self.t.get, clock=lambda: self.now)
        self.server = ServeServer(self.cfg, host="127.0.0.1", port=0, user=True, gateway=self.gw, tick_seconds=99.0)
        self.server.start()
        self.base = f"http://127.0.0.1:{self.server._bound_port}"

    def tearDown(self):
        self.server.stop()

    def test_submit_then_poll_to_done(self):
        status, body = req(self.base + "/v1/jobs", "POST", {"service": "comfyui", "payload": {"prompt": {"x": 1}}})
        self.assertEqual(status, 202)
        accepted = json.loads(body)
        self.assertEqual(accepted["state"], "queued")
        self.assertEqual(accepted["position"], 0)
        self.assertEqual(accepted["eta_seconds"], 0.0)

        # one tick: dispatch goes out, second position computes against running job
        req(self.base + "/v1/jobs", "POST", {"service": "comfyui", "payload": {"prompt": {"y": 2}}})
        self.gw.tick("idle")
        status, body = req(self.base + "/v1/jobs/" + accepted["job_id"])
        job = json.loads(body)
        self.assertEqual(job["state"], "running")
        self.assertGreater(job["eta_seconds"], 0)

        self.t.get_response = ("200", '{"status": {"status_str": "success"}}')
        self.now += 25
        self.gw.tick("idle")
        status, body = req(self.base + "/v1/jobs/" + accepted["job_id"])
        job = json.loads(body)
        self.assertEqual(job["state"], "done")
        self.assertEqual(job["result"], {"status": {"status_str": "success"}})



    def test_status_carries_negotiation_scheduler_and_reservations(self):
        # The page reads the negotiation model from one snapshot: verdicts
        # per served service, the live eviction ledger, declared windows.
        self.cfg.services[1].gpus = [0]
        night = Service(name="night", policy="on-demand")
        night.serve = ServeSpec(avg_job_seconds=30.0, window="01:00-08:00")
        night.dispatch = DispatchSpec(kind="command", cmd="true")
        self.cfg.services.append(night)
        status, body = req(self.base + "/api/status")
        self.assertEqual(status, 200)
        d = json.loads(body)
        self.assertIn("admit", d["negotiation"]["comfyui"])
        self.assertEqual(d["scheduler"]["evicted"], [])
        self.assertEqual(d["scheduler"]["waking"], {})
        kinds = {(r["service"], r["kind"]) for r in d["reservations"]}
        self.assertIn(("night", "reservation"), kinds)

    def test_scheduler_ledger_reflects_evictions(self):
        # After an admission eviction the ledger says who is out.
        comfy = self.cfg.services[1]
        comfy.gpus = [0]
        comfy.serve.min_free_gib = 16.0
        self.cfg.services[0].gpus = [0, 1]   # a co-tenant on the same card
        self.server.refresh = lambda: None    # freeze measurements for the test
        self.server._snapshot = {"services": [
            {"name": "haru", "gpus": [0, 1], "active": True, "busy": False},
            {"name": "comfyui", "gpus": [0], "active": True, "busy": False},
        ]}

        class Col:
            def gpu(self):
                return [
                    {"index": 0, "used_mib": 22915, "total_mib": 24576, "util_pct": 0, "name": "3090"},
                    {"index": 1, "used_mib": 22467, "total_mib": 24576, "util_pct": 0, "name": "3090"},
                ]
        self.server.collector = Col()
        self.assertFalse(self.server._admit(comfy))
        status, body = req(self.base + "/api/status")
        d = json.loads(body)
        self.assertIn("haru", d["scheduler"]["evicted"])

    def test_plan_endpoint(self):
        status, body = req(self.base + "/v1/plan?service=comfyui")
        self.assertEqual(status, 200)
        p = json.loads(body)
        self.assertEqual(p["admit"], "now")
        self.assertTrue(p["next"])
        status, body = req(self.base + "/v1/plan?service=haru")
        self.assertEqual(status, 404)          # not served
        status, body = req(self.base + "/v1/plan")
        self.assertEqual(status, 400)          # no ?service

    def test_submit_response_negotiates(self):
        status, body = req(self.base + "/v1/jobs", "POST",
                           {"service": "comfyui", "payload": {"prompt": {"x": 1}}})
        self.assertEqual(status, 202)
        v = json.loads(body)
        self.assertEqual(v["state"], "queued")
        self.assertEqual(v["admit"], "now")
        self.assertEqual(v["behind"], 1)       # your own request counts as owed
        self.assertFalse(v["next"])            # one owed: hold the next one
        self.assertEqual(v["position"], 0)     # the familiar fields all remain

    def test_unknown_service(self):
        status, body = req(self.base + "/v1/jobs", "POST", {"service": "haru"})
        self.assertEqual(status, 404)
        self.assertIn("served", json.loads(body))

    def test_missing_service_field(self):
        status, _ = req(self.base + "/v1/jobs", "POST", {"payload": {}})
        self.assertEqual(status, 400)

    def test_instances_balance_the_queue(self):
        # instances = 2, max_parallel = 1: two jobs run at once on the two
        # clones; the third waits its turn
        self.cfg.services[1].instances = 2
        gw = Gateway(self.cfg, post=self.t.post, get=self.t.get,
                     clock=lambda: self.now)
        gw.submit("comfyui", {"prompt": {"a": 1}})
        gw.submit("comfyui", {"prompt": {"b": 2}})
        gw.submit("comfyui", {"prompt": {"c": 3}})
        gw.tick("idle")
        gw.tick("idle")
        running = [j for j in gw.summary()["jobs"] if j["state"] == "running"]
        self.assertEqual(len(running), 2)
        self.assertEqual({j["instance"] for j in running}, {0, 1})
        queued = [j for j in gw.summary()["jobs"] if j["state"] == "queued"]
        self.assertEqual(len(queued), 1)

    def test_single_instance_keeps_instance_none(self):
        gw = Gateway(self.cfg, post=self.t.post, get=self.t.get,
                     clock=lambda: self.now)
        gw.submit("comfyui", {"prompt": {}})
        gw.tick("idle")
        job = [j for j in gw.summary()["jobs"] if j["state"] == "running"][0]
        self.assertIsNone(job["instance"])

    def test_admit_verdict_list_stamps_placement(self):
        # an auto placement rides the admit verdict onto the job record
        gw = Gateway(self.cfg, post=self.t.post, get=self.t.get,
                     clock=lambda: self.now, admit=lambda s: [1])
        jid = gw.submit("comfyui", {"prompt": {}}).id
        gw.tick("idle")
        job = [j for j in gw.summary()["jobs"] if j["id"] == jid][0]
        self.assertEqual(job["placement"], [1])

    def test_admit_false_still_holds_the_queue(self):
        gw = Gateway(self.cfg, post=self.t.post, get=self.t.get,
                     clock=lambda: self.now, admit=lambda s: False)
        jid = gw.submit("comfyui", {"prompt": {}}).id
        gw.tick("idle")
        job = [j for j in gw.summary()["jobs"] if j["id"] == jid][0]
        self.assertEqual(job["state"], "queued")
        self.assertIsNone(job["placement"])

    def test_cancel(self):
        _, body = req(self.base + "/v1/jobs", "POST", {"service": "comfyui", "payload": {}})
        job_id = json.loads(body)["job_id"]
        status, _ = req(self.base + "/v1/jobs/" + job_id, "DELETE")
        self.assertEqual(status, 200)
        status, _ = req(self.base + "/v1/jobs/" + job_id, "DELETE")
        self.assertEqual(status, 404)

    def test_status_page_and_api(self):
        status, page = req(self.base + "/")
        self.assertEqual(status, 200)
        self.assertIn("stackctl", page)
        status, body = req(self.base + "/api/status")
        self.assertEqual(status, 200)
        data = json.loads(body)
        self.assertIn("gateway", data)
        self.assertIn("comfyui", data["gateway"]["services"])

    def test_docs_endpoints(self):
        status, body = req(self.base + "/api/docs")
        self.assertEqual(status, 200)
        data = json.loads(body)
        self.assertEqual([s["name"] for s in data["served"]], ["comfyui"])
        comfy = data["served"][0]
        self.assertIn(self.base + "/v1/jobs", comfy["submit"])
        status, page = req(self.base + "/docs")
        self.assertEqual(status, 200)
        self.assertIn("comfyui", page)
        self.assertIn("Common verbs", page)

    def test_no_such_job(self):
        status, _ = req(self.base + "/v1/jobs/deadbeef")
        self.assertEqual(status, 404)


class TestDualSemantics(unittest.TestCase):
    """min_free_gib is a single-card ruler; min_free_gib_total sums across
    the declared cards. A split model declares the total; an unsplittable
    model declares the per-card need. On one card they are equivalent."""

    def _server(self, free_per_card, **serve_kw):
        """Two cards, each with exactly free_per_card MiB free."""
        cfg = build_cfg(serve=ServeSpec(avg_job_seconds=30.0, **serve_kw))
        comfy, haru = cfg.services[1], cfg.services[0]
        comfy.gpus = [0, 1]
        haru.gpus = [0, 1]
        cmds = []
        server = ServeServer(cfg, host="127.0.0.1", port=0, user=True,
                             tick_seconds=99.0, run=cmds.append)

        class FakeCol:
            def gpu(self):
                return [
                    {"index": 0, "used_mib": 24576 - free_per_card, "total_mib": 24576, "util_pct": 0, "name": "3090"},
                    {"index": 1, "used_mib": 24576 - free_per_card, "total_mib": 24576, "util_pct": 0, "name": "3090"},
                ]
        server.collector = FakeCol()
        server._snapshot = {"services": [
            {"name": "haru", "gpus": [0, 1], "active": True, "busy": False},
            {"name": "comfyui", "gpus": [0, 1], "active": True, "busy": False},
        ]}
        return server, cmds, comfy

    def test_total_semantics_admits_split_model(self):
        # 1.5 GiB per card: no card alone holds 2 GiB, the pair holds 3.
        # A splittable model declares the total and is admitted.
        server, cmds, comfy = self._server(1500, min_free_gib_total=2.5)
        self.assertTrue(server._admit(comfy))
        self.assertEqual(cmds, [])

    def test_per_card_semantics_rejects_when_only_sum_fits(self):
        # Same box, unsplittable ruler: 2.5 GiB must live on ONE card.
        # The sum fits but no card does — this is the fragmentation trap.
        server, cmds, comfy = self._server(1500, min_free_gib=2.5)
        self.assertFalse(server._admit(comfy))
        self.assertEqual(cmds, ["systemctl --user stop stack-haru.service"])
        self.assertEqual(server.plan(comfy.name)["admit"], "evicts:haru")

    def test_both_rulers_must_hold(self):
        # per-card passes (1.5 GiB >= 1), total fails (3 < 3.5 GiB)
        server, cmds, comfy = self._server(1500, min_free_gib=1.0, min_free_gib_total=3.5)
        self.assertFalse(server._admit(comfy))
        # and the mirror: per-card fails, total passes — still rejected
        server, cmds, comfy = self._server(1500, min_free_gib=2.5, min_free_gib_total=2.5)
        self.assertFalse(server._admit(comfy))

    def test_single_card_equivalence(self):
        # One card: total == per-card; 1.5 GiB free admits a 1 GiB ruler.
        server, cmds, comfy = self._server(1500, min_free_gib_total=1.0)
        comfy.gpus = [0]
        self.assertTrue(server._admit(comfy))


class TestDefaultGpus(unittest.TestCase):
    """A served service that declares no gpus is measured against every card
    the box has — silence means 'use everything', not 'never measured'. A
    non-served service stays exactly as before: no declaration, no admission."""

    def _server(self, collector=None, **serve_kw):
        cfg = build_cfg(serve=ServeSpec(avg_job_seconds=30.0, **serve_kw))
        comfy, haru = cfg.services[1], cfg.services[0]
        haru.gpus = [0, 1]   # co-tenant spanning both cards; comfy declares nothing
        extra = Service(name="extra", policy="on-demand", on_busy="free")
        extra.gpus = [0]
        cfg.services.append(extra)
        cmds = []
        server = ServeServer(cfg, host="127.0.0.1", port=0, user=True,
                             tick_seconds=99.0, run=cmds.append)

        class FakeCol:
            def gpu(self):
                if collector == "blind":
                    raise RuntimeError("no nvidia-smi")
                return [
                    {"index": 0, "used_mib": 22915, "total_mib": 24576, "util_pct": 0, "name": "3090"},
                    {"index": 1, "used_mib": 22467, "total_mib": 24576, "util_pct": 0, "name": "3090"},
                ]
        server.collector = FakeCol()
        server._snapshot = {"services": [
            {"name": "haru", "gpus": [0, 1], "active": True, "busy": False},
            {"name": "comfyui", "gpus": [], "active": True, "busy": False},
            {"name": "extra", "gpus": [0], "active": True, "busy": False},
        ]}
        return server, cmds, comfy, haru

    def test_admits_when_a_card_fits(self):
        server, cmds, comfy, _ = self._server(min_free_gib=1.0)
        self.assertTrue(server._admit(comfy))    # 1.6 GiB free on card 0 ≥ 1
        self.assertEqual(cmds, [])

    def test_evicts_when_no_card_fits(self):
        server, cmds, comfy, _ = self._server(min_free_gib=2.5)
        self.assertFalse(server._admit(comfy))   # no single card holds 2.5 GiB
        self.assertEqual(cmds, ["systemctl --user stop stack-haru.service", "free"])
        self.assertEqual(server.plan(comfy.name)["admit"], "evicts:haru,extra")

    def test_unserved_stays_unmeasured(self):
        server, cmds, comfy, haru = self._server()
        bystander = Service(name="bystander", policy="on-demand")  # no serve, no gpus
        self.assertIsNone(server._effective_gpus(bystander))   # not served: no default set
        self.assertFalse(server._way_back_short(bystander))    # and nothing to measure

    def test_blind_box_passes_through(self):
        server, cmds, comfy, _ = self._server(collector="blind", min_free_gib=99.0)
        self.assertTrue(server._admit(comfy))    # no measurements: no admission


class TestCardLedger(unittest.TestCase):
    """card_view is the one ledger: statuses strongest-first, plan carries
    it, and a down tenant is neither evicted nor waited on."""

    def _server(self):
        cfg = build_cfg(serve=ServeSpec(avg_job_seconds=30.0, min_free_gib=16.0))
        comfy, haru = cfg.services[1], cfg.services[0]
        comfy.gpus = [0]
        haru.gpus = [0, 1]
        dormant = Service(name="dormant", policy="on-demand", gpus=[0])
        cfg.services.append(dormant)
        cmds = []
        server = ServeServer(cfg, host="127.0.0.1", port=0, user=True,
                             tick_seconds=99.0, run=cmds.append)
        server._snapshot = {"services": [
            {"name": "haru", "gpus": [0, 1], "active": True, "busy": False},
            {"name": "comfyui", "gpus": [0], "active": True, "busy": False},
            {"name": "dormant", "gpus": [0], "active": False, "busy": False},
        ]}

        class FakeCol:
            def gpu(self):
                return [
                    {"index": 0, "used_mib": 22915, "total_mib": 24576, "util_pct": 0, "name": "3090"},
                    {"index": 1, "used_mib": 22467, "total_mib": 24576, "util_pct": 0, "name": "3090"},
                ]
        server.collector = FakeCol()
        state = {n: {"queued": 0, "running": 0}
                 for n in ("comfyui", "haru", "dormant")}

        class FakeGw:
            def summary(self):
                return {"services": {n: dict(v) for n, v in state.items()}, "jobs": []}
        server.gateway = FakeGw()
        return server, cmds, comfy, state

    def test_status_mapping_and_free(self):
        server, cmds, comfy, state = self._server()
        view = server.card_view()
        self.assertEqual(view[0]["free_mib"], 24576 - 22915)
        got = {o["name"]: o["status"] for o in view[0]["occupants"]}
        self.assertEqual(got, {"haru": "idle", "comfyui": "idle", "dormant": "down"})
        self.assertEqual([o["name"] for o in view[1]["occupants"]], ["haru"])

    def test_working_and_down_in_the_verdict(self):
        server, cmds, comfy, state = self._server()
        state["haru"]["running"] = 1
        p = server.plan(comfy.name)
        self.assertEqual(p["admit"], "waits:haru")
        # a down co-tenant is neither evicted nor waited on
        state["haru"]["running"] = 0
        p = server.plan(comfy.name)
        self.assertEqual(p["evicts"], ["haru"])   # dormant (down) absent

    def test_plan_carries_the_ledger(self):
        server, cmds, comfy, state = self._server()
        p = server.plan(comfy.name)
        self.assertEqual(len(p["cards"]), 1)
        card = p["cards"][0]
        self.assertEqual(card["gpu"], 0)
        self.assertEqual(card["free_mib"], 24576 - 22915)
        self.assertIn("haru", card["occupants"])

    def test_evicted_status_flows_into_the_ledger(self):
        server, cmds, comfy, state = self._server()
        clock = [1000.0]
        server._monotonic = lambda: clock[0]
        self.assertFalse(server._admit(comfy))     # evicts haru on both cards
        view = server.card_view()
        got = {o["name"]: o["status"] for o in view[0]["occupants"]}
        self.assertEqual(got["haru"], "evicted")
        self.assertEqual(cmds, ["systemctl --user stop stack-haru.service"])


class TestAutoPlacement(unittest.TestCase):
    """'auto' placement: the roomiest card that satisfies the declared rulers
    picks itself per job; the choice is auditable on /v1/plan and the job."""

    def _server(self, **serve_kw):
        cfg = build_cfg(serve=ServeSpec(avg_job_seconds=30.0, **serve_kw))
        comfy, haru = cfg.services[1], cfg.services[0]
        comfy.gpus_auto = True          # says nothing about cards: it asks
        comfy.gpus = None
        haru.gpus = [0, 1]
        cmds = []
        server = ServeServer(cfg, host="127.0.0.1", port=0, user=True,
                             tick_seconds=99.0, run=cmds.append)

        class FakeCol:
            def gpu(self):
                return [
                    {"index": 0, "used_mib": 22915, "total_mib": 24576, "util_pct": 0, "name": "3090"},  # 1.6 free
                    {"index": 1, "used_mib": 500, "total_mib": 24576, "util_pct": 0, "name": "3090"},    # 23.5 free
                ]
        server.collector = FakeCol()
        server._snapshot = {"services": [
            {"name": "haru", "gpus": [0, 1], "active": True, "busy": False},
            {"name": "comfyui", "gpus": [], "active": True, "busy": False},
        ]}
        return server, cmds, comfy

    def test_picks_the_roomiest_card(self):
        server, cmds, comfy = self._server(min_free_gib=2.0)
        p = server.plan(comfy.name)
        self.assertEqual(p["placement"], [1])
        self.assertEqual(p["admit"], "now")
        self.assertEqual(server._admit(comfy), [1])   # the choice rides the verdict

    def test_nothing_fits_the_roomiest_card_gets_the_eviction(self):
        server, cmds, comfy = self._server(min_free_gib=25.0)
        self.assertFalse(server._admit(comfy))
        # eviction follows the chosen card: haru spans card 1
        self.assertEqual(cmds, ["systemctl --user stop stack-haru.service"])
        self.assertEqual(server.plan(comfy.name)["placement"], [1])


class TestReservations(unittest.TestCase):
    """A nightly training run books its room before it exists: windows +
    vram_gib + gpus hold that VRAM for placement while the service lies
    down — and are never double-counted once it runs."""

    def _server(self, wall_hour=3, train_active=False, comfy_min=1.0, train_windows=None):
        import datetime as _dt
        cfg = build_cfg(serve=ServeSpec(avg_job_seconds=30.0, min_free_gib=comfy_min))
        comfy, haru = cfg.services[1], cfg.services[0]
        comfy.gpus_auto = True
        comfy.gpus = None
        haru.gpus = [0]
        train = Service(name="train", policy="nightly",
                        windows=train_windows or ["01:00-08:00"],
                        gpus=[1], vram_gib=4.0)
        cfg.services.append(train)
        cmds = []
        server = ServeServer(cfg, host="127.0.0.1", port=0, user=True,
                             tick_seconds=99.0, run=cmds.append,
                             wall=lambda: _dt.datetime(2026, 12, 9, wall_hour, 0))

        class FakeCol:
            def gpu(self):
                return [
                    {"index": 0, "used_mib": 22915, "total_mib": 24576, "util_pct": 0, "name": "3090"},  # 1.6 free
                    {"index": 1, "used_mib": 23000, "total_mib": 24576, "util_pct": 0, "name": "3090"},  # 1.5 free
                ]
        server.collector = FakeCol()
        server._snapshot = {"services": [
            {"name": "haru", "gpus": [0], "active": True, "busy": False},
            {"name": "comfyui", "gpus": [], "active": True, "busy": False},
            {"name": "train", "gpus": [1], "active": train_active, "busy": False},
        ]}
        return server, cmds, comfy

    def test_open_window_holds_vram(self):
        server, cmds, comfy = self._server()
        view = server.card_view()
        self.assertEqual(view[1]["free_mib"], 0)   # 1.5 free − 4 reserved
        self.assertEqual([(o["name"], o["status"]) for o in view[1]["occupants"]],
                         [("train", "reserved")])  # one entry, not down + reserved

    def test_placement_avoids_the_reserved_card(self):
        server, cmds, comfy = self._server()   # card 0 fits 1 GiB; card 1 held to 0
        self.assertEqual(server._placement_gpus(comfy), [0])
        self.assertEqual(server.plan(comfy.name)["placement"], [0])

    def test_closed_window_frees_the_card(self):
        server, cmds, comfy = self._server(wall_hour=12)
        self.assertEqual(server.card_view()[1]["free_mib"], 1576)
        self.assertNotIn("train",
                         [o["name"] for o in server.card_view()[1]["occupants"]
                          if o["status"] == "reserved"])

    def test_running_train_is_not_double_counted(self):
        server, cmds, comfy = self._server(train_active=True)
        self.assertEqual(server.card_view()[1]["free_mib"], 1576)  # its VRAM is measured

    def test_dated_reservation_expires_after_its_night(self):
        # pinned to 2026-12-09's night: at 23:00 the reservation holds...
        server, cmds, comfy = self._server(wall_hour=23, train_windows=["2026-12-09 22:00-23:30"])
        self.assertEqual([(o["name"], o["status"]) for o in server.card_view()[1]["occupants"]],
                         [("train", "reserved")])
        # ...and once 22:30 has passed, the same declaration is paper again
        server, cmds, comfy = self._server(wall_hour=23, train_windows=["2026-12-09 22:00-22:30"])
        self.assertEqual(server.card_view()[1]["free_mib"], 1576)
        # train returns to the ledger as an ordinary down resident — no longer reserved
        self.assertEqual([(o["name"], o["status"]) for o in server.card_view()[1]["occupants"]],
                         [("train", "down")])

    def test_reserved_tenant_is_never_evicted(self):
        server, cmds, comfy = self._server()
        server._make_room([1], exclude="comfyui")
        self.assertEqual(cmds, [])   # a paper reservation is not a tenant to evict


if __name__ == "__main__":
    unittest.main()

class TestSelfHeal(unittest.TestCase):
    """A resident tenant that is down gets back up — eviction bookkeeping
    is memory-only, and a deploy restart must not strand Haru lying down."""

    def _server(self, gpu0_used=500):
        cfg = build_cfg(serve=ServeSpec(avg_job_seconds=30.0))
        haru, comfy = cfg.services
        haru.gpus = [0, 1]
        haru.vram_gib = 43.0
        comfy.gpus = [0]
        cmds = []
        server = ServeServer(cfg, host="127.0.0.1", port=0, user=True,
                             tick_seconds=99.0, run=cmds.append)
        clock = [1000.0]
        server._monotonic = lambda: clock[0]
        server._snapshot = {"services": [
            {"name": "haru", "gpus": [0, 1], "active": False},
            {"name": "comfyui", "gpus": [0], "active": True},
        ]}

        class Col:
            def gpu(self):
                return [
                    {"index": 0, "used_mib": gpu0_used, "total_mib": 24576, "util_pct": 0, "name": "3090"},
                    {"index": 1, "used_mib": 500, "total_mib": 24576, "util_pct": 0, "name": "3090"},
                ]
        server.collector = Col()
        state = {"running": 0}

        class FakeGw:
            def summary(self):
                return {"services": {"comfyui": {"queued": 0, "running": state["running"]}},
                        "jobs": []}
        server.gateway = FakeGw()
        return server, cmds, haru, comfy, state, clock

    def test_heals_down_resident_when_room_exists(self):
        server, cmds, haru, comfy, state, clock = self._server()
        server._self_heal()
        self.assertEqual(cmds, ["systemctl --user start stack-haru.service"])
        server._self_heal()
        self.assertEqual(len(cmds), 1)          # 30 s throttle: no repeat

    def test_makes_room_before_healing(self):
        server, cmds, haru, comfy, state, clock = self._server(gpu0_used=22915)
        server._self_heal()
        self.assertEqual(cmds, ["free"])        # comfyui soft-evicted; haru waits
        self.assertEqual(server._evicted, {"comfyui"})
        clock[0] += 31

        class FreeCol:
            def gpu(self):
                return [
                    {"index": 0, "used_mib": 500, "total_mib": 24576, "util_pct": 0, "name": "3090"},
                    {"index": 1, "used_mib": 500, "total_mib": 24576, "util_pct": 0, "name": "3090"},
                ]
        server.collector = FreeCol()
        server._evicted.discard("comfyui")      # the restore path brought it back
        server._self_heal()
        self.assertIn("systemctl --user start stack-haru.service", cmds)

    def test_no_heal_while_work_in_flight(self):
        server, cmds, haru, comfy, state, clock = self._server()
        state["running"] = 1
        server._self_heal()
        self.assertEqual(cmds, [])

    def test_no_heal_for_tracked_eviction(self):
        server, cmds, haru, comfy, state, clock = self._server()
        server._evicted.add("haru")             # the restore path owns it
        server._self_heal()
        self.assertEqual(cmds, [])
    def test_waking_service_is_not_re_evicted(self):
        # Heal and restore bring a resident up; eviction 12 s later used to
        # kill it mid-load. A service we just asked back is untouchable 90 s.
        server, cmds, haru, comfy, state, clock = self._server()
        server._self_heal()                       # haru asked back, marked waking
        self.assertIn("systemctl --user start stack-haru.service", cmds)
        cmds.clear()
        server._snapshot["services"][0]["active"] = True   # haru back and loaded
        server._make_room([0], why="test")
        self.assertNotIn("systemctl --user stop stack-haru.service", cmds)
        self.assertIn("free", cmds)               # comfyui: the evictable one
        clock[0] += 91                            # 91 s: waking expired
        cmds.clear()
        server._make_room([0], why="test")
        self.assertIn("systemctl --user stop stack-haru.service", cmds)



class TestIdleUnload(unittest.TestCase):
    """Backup duty: a served service with idle_unload_seconds takes itself
    down once its queues have been quiet — then re-arms for the next job."""

    def _server(self, unload=60.0):
        serve = ServeSpec(avg_job_seconds=30.0, idle_unload_seconds=unload)
        cfg = build_cfg(serve=serve)
        target = cfg.services[1]  # comfyui: unit falls back to stack-comfyui.service
        cmds = []
        server = ServeServer(cfg, host="127.0.0.1", port=0, user=True,
                             tick_seconds=99.0, run=cmds.append)
        clock = [1000.0]
        server._monotonic = lambda: clock[0]
        state = {"running": 0, "finished": 990.0, "served": True}

        class FakeGw:
            def summary(self):
                jobs = [{"service": target.name, "finished": state["finished"]}] if state["served"] else []
                return {"services": {target.name: {"queued": 0, "running": state["running"]}},
                        "jobs": jobs}

        server.gateway = FakeGw()
        return server, cmds, target, state, clock

    def test_never_served_backup_is_left_alone(self):
        server, cmds, target, state, _ = self._server()
        state["served"] = False
        server._self_unload()
        self.assertEqual(cmds, [])
        self.assertEqual(server._unloaded, {})

    def test_waits_while_busy_and_until_quiet(self):
        server, cmds, target, state, clock = self._server()
        state["running"] = 1
        server._self_unload()
        self.assertEqual(cmds, [])            # a job is in flight
        state["running"] = 0
        server._self_unload()
        self.assertEqual(cmds, [])            # 10 s quiet: under the 60 s line
        state["finished"] = 1040.0            # fresh work just wrapped
        clock[0] += 51
        server._self_unload()
        self.assertEqual(cmds, [])            # 11 s quiet: still under the line
        clock[0] += 50
        server._self_unload()
        self.assertEqual(cmds, ["systemctl --user stop stack-comfyui.service"])  # 61 s: over

    def test_stops_once_and_rearms_for_next_job(self):
        server, cmds, target, state, clock = self._server()
        clock[0] += 51
        server._self_unload()
        self.assertEqual(cmds, ["systemctl --user stop stack-comfyui.service"])
        server._self_unload()
        self.assertEqual(len(cmds), 1)        # no repeat for the same job
        state["running"] = 1                  # new work flows...
        state["finished"] = 995.0
        clock[0] += 9
        server._self_unload()
        self.assertEqual(len(cmds), 1)
        state["running"] = 0                  # ...and drains again
        clock[0] += 56
        server._self_unload()
        self.assertEqual(len(cmds), 2)        # rearmed: stops a second time



class TestOwnRoom(unittest.TestCase):
    """T8: a second job on the same cards must see the service's own
    footprint free while a job is in flight — the first model load is
    asynchronous and the measurement may not see it yet."""

    def _server(self, running=0, used=20480):
        cfg = build_cfg(serve=ServeSpec(avg_job_seconds=30.0))
        comfy = cfg.services[1]
        comfy.gpus = [0]
        comfy.vram_gib = 8.0
        cfg.services[0].gpus = [1]   # a co-tenant on the OTHER card
        cmds = []
        server = ServeServer(cfg, host="127.0.0.1", port=0, user=True,
                             tick_seconds=99.0, run=cmds.append)

        class FakeCol:
            def gpu(self):
                return [
                    {"index": 0, "used_mib": used, "total_mib": 24576, "util_pct": 0, "name": "3090"},
                    {"index": 1, "used_mib": 500, "total_mib": 24576, "util_pct": 0, "name": "3090"},
                ]
        server.collector = FakeCol()
        server._snapshot = {"services": [
            {"name": "haru", "gpus": [1], "active": True, "busy": False},
            {"name": "comfyui", "gpus": [0], "active": True, "busy": False},
        ]}
        jobs = [{"id": f"j{i}", "service": "comfyui", "state": "running"} for i in range(running)]
        state = {"comfyui": {"queued": running, "running": running},
                 "haru": {"queued": 0, "running": 0}}

        class FakeGw:
            def summary(self):
                svcs = {n: dict(v, avg_job_seconds=30.0) for n, v in state.items()}
                return {"services": svcs, "jobs": jobs}
        server.gateway = FakeGw()
        return server, cmds, comfy

    def test_first_job_needs_no_own_room(self):
        server, cmds, comfy = self._server(running=0)
        self.assertTrue(server._admit(comfy))    # no ruler, no job in flight

    def test_second_job_waits_for_own_share(self):
        server, cmds, comfy = self._server(running=1)   # 4 GiB free < 8 GiB share
        self.assertFalse(server._admit(comfy))
        self.assertEqual(cmds, [])            # co-tenant lives on the other card
        p = server.plan(comfy.name)
        self.assertEqual(p["admit"], "waits:comfyui")
        self.assertFalse(p["next"])

    def test_second_job_fits_when_room_exists(self):
        server, cmds, comfy = self._server(running=1, used=4096)   # 20 GiB free
        self.assertTrue(server._admit(comfy))
