import json
import unittest

from stackctl.config import DispatchSpec, ServeSpec
from stackctl.docs import _submit_command, docs_payload, render_docs_html

try:  # works both under `unittest discover -s tests` and `tests.test_docs`
    from .test_gateway import build_cfg
except ImportError:
    from test_gateway import build_cfg


class TestDocsPayload(unittest.TestCase):
    def test_served_and_manual_split(self):
        cfg = build_cfg(serve=ServeSpec(avg_job_seconds=30.0))
        served = [s["name"] for s in docs_payload(cfg, "http://box:8080")["served"]]
        self.assertEqual(served, ["comfyui"])  # haru has no serve table → manual

    def test_example_is_verbatim_json(self):
        dispatch = DispatchSpec(
            kind="command", cmd="echo",
            example='{"messages": [{"role": "user", "content": "hi"}]}',
        )
        cfg = build_cfg(serve=ServeSpec(), dispatch=dispatch)
        svc = docs_payload(cfg, "http://box:8080")["served"][0]
        self.assertEqual(json.loads(svc["payload_example"]), json.loads(dispatch.example))
        self.assertIn('"service": "comfyui"', svc["submit"])

    def test_malformed_example_survives(self):
        dispatch = DispatchSpec(kind="command", cmd="echo", example="not json at all")
        cfg = build_cfg(serve=ServeSpec(), dispatch=dispatch)
        svc = docs_payload(cfg, "http://box:8080")["served"][0]
        self.assertEqual(svc["payload_example"], "not json at all")
        self.assertIn("not json at all", svc["submit"])

    def test_no_example_placeholder(self):
        cfg = build_cfg(serve=ServeSpec())
        svc = docs_payload(cfg, "http://box:8080")["served"][0]
        self.assertIsNone(svc["payload_example"])
        self.assertIn("payload here", svc["submit"])

    def test_manual_hint_uses_unit(self):
        cfg = build_cfg(serve=ServeSpec())
        cfg.services[0].unit = "stack-haru"
        manual = docs_payload(cfg, "http://box:8080")["manual"][0]
        self.assertEqual(manual["name"], "haru")
        self.assertEqual(manual["start"], "systemctl --user start stack-haru")

    def test_html_escapes_and_contains_verbs(self):
        dispatch = DispatchSpec(kind="command", cmd="echo", example='{"x": 1}')
        cfg = build_cfg(serve=ServeSpec(description="does <things> & more"), dispatch=dispatch)
        page = render_docs_html(cfg, "http://box:8080")
        self.assertIn("Common verbs", page)
        self.assertIn("curl -s -X POST http://box:8080/v1/jobs", page)
        self.assertIn("does &lt;things&gt; &amp; more", page)  # description escaped
        self.assertNotIn("does <things>", page)

    def test_submit_command_indentation(self):
        cmd = _submit_command("http://b", "gen", '{\n  "a": 1\n}')
        self.assertIn('    "a": 1', cmd)  # example lines get two-space indent inside payload
        self.assertTrue(cmd.startswith("curl -s -X POST http://b/v1/jobs -d '{"))

    def test_reference_submit_is_short(self):
        cmd = _submit_command("http://b", "gen", '{\n  "a": 1\n}', reference=True)
        self.assertIn("<payload example below>", cmd)
        self.assertNotIn('"a"', cmd)  # the point: no embedded graph on the page


if __name__ == "__main__":
    unittest.main()
