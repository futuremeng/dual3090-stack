"""API call documentation, generated from the config alone.

Nothing about ComfyUI, Haru or Strata lives here: every word comes from the
``[service.serve] description`` and ``[service.dispatch] example`` keys a
deployment declares. A service with no example still gets its submit and poll
verbs; a service with neither still gets listed, marked manual.
"""

from __future__ import annotations

import html
import json
from typing import TYPE_CHECKING

if TYPE_CHECKING:  # pragma: no cover
    from .config import StackConfig


def _example_json(raw: str | None):
    """Pretty-print the declared example, falling back to the raw text."""
    if raw is None:
        return None
    try:
        return json.dumps(json.loads(raw), indent=2, ensure_ascii=False)
    except json.JSONDecodeError:
        return raw


def _submit_command(base: str, name: str, example: str, reference: bool = False) -> str:
    """A paste-ready curl for one service.

    ``reference=True`` emits the short form — payload points at the example
    printed next to it on the page instead of embedding it, which keeps a huge
    ComfyUI graph from doubling the page length.
    """
    if reference and example is not None:
        return (
            f"curl -s -X POST {base}/v1/jobs -d '{{\n"
            f"  \"service\": \"{name}\",\n"
            f"  \"payload\": <payload example below>\n"
            f"}}'"
        )
    if example is None:
        return (
            f"curl -s -X POST {base}/v1/jobs \\\n"
            f"  -d '{{\"service\": \"{name}\", \"payload\": {{\"put\": \"payload here\"}}}}'"
        )
    indented = "\n".join("  " + line for line in example.splitlines())
    return (
        f"curl -s -X POST {base}/v1/jobs -d '{{\n"
        f"  \"service\": \"{name}\",\n"
        f"  \"payload\": {{\n{indented}\n  }}\n"
        f"}}'"
    )


def docs_payload(cfg: "StackConfig", base: str) -> dict:
    """The machine-readable half: what /api/docs returns."""
    served, manual = [], []
    for service in cfg.services:
        if service.serve is not None and service.dispatch is not None:
            example = _example_json(service.dispatch.example)
            served.append({
                "name": service.name,
                "description": service.serve.description,
                "when": service.serve.when,
                "avg_job_seconds": service.serve.avg_job_seconds,
                "max_parallel": service.serve.max_parallel,
                "cold_starts": bool(service.dispatch.start_cmd),
                "payload_example": example,
                "submit": _submit_command(base, service.name, example),
            })
        else:
            start = f"systemctl --user start {service.unit}" if service.unit else None
            manual.append({
                "name": service.name,
                "policy": service.policy,
                "unit": service.unit,
                "start": start,
                "note": (service.relations.note if service.relations else None),
            })
    return {
        "base": base,
        "common": {
            "submit": "POST {base}/v1/jobs  body: {\"service\": NAME, \"payload\": {...}}",
            "poll": "GET  {base}/v1/jobs/<id>   queued | running | done | failed",
            "queue": "GET  {base}/v1/jobs           per-service depth + recent jobs",
            "cancel": "DELETE {base}/v1/jobs/<id>   cancel while queued",
        },
        "served": served,
        "manual": manual,
    }


# -- the page -----------------------------------------------------------------

_PAGE_CSS = """
:root { --ink:#16130f; --surface:#1f1b16; --line:#37302a; --ivory:#eae3d6;
        --steel:#9c9184; --phos:#f2a33c; --safe:#78c98b; }
* { box-sizing:border-box; } body { margin:0; background:var(--ink); color:var(--ivory);
  font:15px/1.55 -apple-system,"Segoe UI","Noto Sans SC",sans-serif; }
main { max-width:980px; margin:0 auto; padding:40px 24px 80px; }
h1 { font-size:20px; font-weight:700; margin:0 0 6px; }
.sub { color:var(--steel); margin:0 0 28px; }
section { background:var(--surface); border:1px solid var(--line); border-radius:8px;
  padding:18px 20px; margin:0 0 18px; }
h2 { font-size:15px; margin:0 0 4px; font-weight:700; }
h2 + .desc { color:var(--steel); margin:0 0 12px; }
pre { background:#131009; border:1px solid var(--line); border-radius:6px;
  padding:12px 14px; overflow-x:auto; font:12.5px/1.5 ui-monospace,Menlo,Consolas,monospace;
  color:var(--ivory); white-space:pre-wrap; word-break:break-word; margin:10px 0 0; }
pre.cmd { color:var(--safe); }
.meta { display:flex; gap:14px; flex-wrap:wrap; margin-top:10px; }
.tag { font-size:12px; color:var(--steel); border:1px solid var(--line); border-radius:4px;
  padding:1px 8px; }
.tag.good { color:var(--safe); }
.tag.warn { color:var(--phos); }
a { color:var(--phos); } footer { color:var(--steel); font-size:12px; margin-top:28px; }
"""


def render_docs_html(cfg: "StackConfig", base: str) -> str:
    """The human half of /docs: one page, every call copy-pasteable."""
    docs = docs_payload(cfg, base)
    esc = html.escape
    out = [
        "<!doctype html><html lang=\"en\"><head><meta charset=\"utf-8\">",
        "<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">",
        f"<title>{esc(cfg.name)} — model API</title>",
        f"<style>{_PAGE_CSS}</style></head><body><main>",
        f"<h1>{esc(cfg.name)} — calling the models</h1>",
        "<p class=\"sub\">One port: submit a job, poll it, read the result. "
        "Everything below is generated from the deployment config.</p>",
        "<section><h2>Common verbs</h2><pre class=\"cmd\">"
        + esc(docs["common"]["submit"]) + "\n\n" + esc(docs["common"]["poll"]) + "\n"
        + esc(docs["common"]["queue"]) + "\n" + esc(docs["common"]["cancel"]) + "</pre></section>",
    ]
    for svc in docs["served"]:
        meta = [f"<span class=\"tag good\">served</span>"]
        meta.append(
            f"<span class=\"tag\">ETA seed ~{svc['avg_job_seconds']:.0f}s"
            + (" · refined by measurement" if svc["when"] == "idle" else "")
            + "</span>"
        )
        if svc["cold_starts"]:
            meta.append("<span class=\"tag warn\">cold-starts on demand</span>")
        if svc["when"] == "idle":
            meta.append("<span class=\"tag\">waits for a quiet gate</span>")
        body = [f"<section><h2>{esc(svc['name'])}</h2>"]
        if svc["description"]:
            body.append(f"<p class=\"desc\">{esc(svc['description'])}</p>")
        body.append(f"<div class=\"meta\">{''.join(meta)}</div>")
        body.append(f"<pre class=\"cmd\">{esc(_submit_command(base, svc['name'], svc['payload_example'], reference=True))}</pre>")
        if svc["payload_example"]:
            body.append(
                "<pre>" + esc(svc["payload_example"]) + "</pre>"
            )
        body.append("</section>")
        out.append("".join(body))
    if docs["manual"]:
        rows = []
        for svc in docs["manual"]:
            hint = esc(svc["start"]) if svc["start"] else "start it however this box starts it"
            note = f" — {esc(svc['note'])}" if svc["note"] else ""
            rows.append(
                f"<section><h2>{esc(svc['name'])}</h2>"
                f"<p class=\"desc\">on demand · not in the gateway{note}</p>"
                f"<pre class=\"cmd\">{hint}</pre></section>"
            )
        out.append("".join(rows))
    out.append(
        f"<footer>served through <a href=\"/\">the monitor</a> · "
        "examples come from [service.dispatch] example in stack.toml</footer>"
    )
    out.append("</main></body></html>")
    return "".join(out)
