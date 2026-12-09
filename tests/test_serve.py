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

