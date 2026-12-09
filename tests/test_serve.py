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