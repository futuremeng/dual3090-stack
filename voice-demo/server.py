#!/usr/bin/env python3
"""纠错回路演示页的服务（item 341）：stdlib HTTP 零依赖，端口 8406。

形态与 8301 studio 的 host 同惯例（小服务把页面 serve 起来 + 按需重跑
管道），三个职责：

1. 静态页：serve `pages/` 下的演示页与共用样式（页面风格参照 8301
   studio 惯例——令牌体系、卡片、语义色同一套）；
2. 结果与录音：`/results/<录音>.json`（管道产物）、`/vtt/<文件>`
   （WebVTT 双轨导出）、`/audio/<文件>.wav`（testdata 持久位回放，
   带 Range 支持，时间轴点按可跳转）；
3. 按需重跑：`POST /api/run {"recording": <id>}` 以子进程执行
   pipeline.py，`GET /api/results` 列已归档结果与管道耗时收据。

配置走环境变量（端口、数据位、ASR/LLM 地址），默认值与 100 部署位
一致；本模块不硬编码路径以外的服务地址。

启停：voice-demo/scripts/demo_start.sh / demo_stop.sh / demo_status.sh。
"""

from __future__ import annotations

import argparse
import json
import mimetypes
import os
import subprocess
import sys
import threading
import time
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
PAGES_DIR = HERE / "pages"
RESULTS_DIR = HERE / "results"

DATA_DIR = Path(os.environ.get("VOICE_DEMO_DATA",
                              "/mnt/data/services/narrative-stack-voice/testdata"))
ASR_BASE = os.environ.get("VOICE_DEMO_ASR", "http://127.0.0.1:8403")
LLM_BASE = os.environ.get("VOICE_DEMO_LLM", "http://127.0.0.1:8100")

_run_lock = threading.Lock()

# 会话纠正表（§3.3 / 契约 11.4）：进程内模拟，接口形状照契约——
# POST 登记 {session_id, surface, reading, context} 即时对后续帧生效
#（demo 的生效面在 8406 页面的音标轨渲染：查表顺序 会话表→全局→
# 默认）；会话结束后记录进提炼队列（只读展示 fixture，真源＝离线
# 提炼步骤）。记录带 layer 字段（当代层入 tts-lexicon 转正队列，
# 历史层入音系案例库——§9.6 四）。
SESSIONS: dict[str, list[dict]] = {}
_session_lock = threading.Lock()

REFINE_QUEUE_FIXTURE = [
    {"来源": "会话引用", "类型": "读音类通例", "状态": "待提炼（fixture）",
     "去向": "tts-lexicon 待核定队列（同类纠正 ≥N 次且无冲突可转正）"},
    {"来源": "会话引用", "类型": "专名类个例", "状态": "待提炼（fixture）",
     "去向": "corpus-hard 归档，留待同领域多次出现后人工判定"},
]


class Handler(BaseHTTPRequestHandler):
    log_prefix = "[voice-demo]"

    def log_message(self, fmt, *args):
        sys.stderr.write(f"{self.log_prefix} " + fmt % args + "\n")

    # ---------------------------------------------------------- 工具

    def _send(self, code, ctype, data, extra=None):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        if extra:
            for k, v in extra.items():
                self.send_header(k, v)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(data)

    def _json(self, code, obj):
        self._send(code, "application/json; charset=utf-8",
                   json.dumps(obj, ensure_ascii=False).encode())

    def _file(self, path: Path, ctype: str | None = None, rangeable=False):
        if not path.is_file():
            self._send(404, "text/plain", "not found".encode())
            return
        data = path.read_bytes()
        ctype = ctype or mimetypes.guess_type(str(path))[0] or \
            "application/octet-stream"
        range_hdr = self.headers.get("Range")
        if rangeable and range_hdr and range_hdr.startswith("bytes="):
            spec = range_hdr[6:].split("-")
            start = int(spec[0]) if spec[0] else 0
            end = int(spec[1]) if len(spec) > 1 and spec[1] else len(data) - 1
            end = min(end, len(data) - 1)
            length = end - start + 1
            self.send_response(206)
            self.send_header("Content-Type", ctype)
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Range",
                             f"bytes {start}-{end}/{len(data)}")
            self.send_header("Content-Length", str(length))
            self.end_headers()
            self.wfile.write(data[start:end + 1])
            return
        self._send(200, ctype, data, {"Accept-Ranges": "bytes"})

    # ---------------------------------------------------------- 路由

    def do_HEAD(self):
        self.do_GET()

    def do_GET(self):
        path = urllib.parse.urlparse(self.path).path
        if path in ("/", "/index.html"):
            self._file(PAGES_DIR / "index.html",
                       "text/html; charset=utf-8")
        elif path.startswith("/assets/"):
            self._file(PAGES_DIR / path.lstrip("/"),
                       "text/css; charset=utf-8" if path.endswith(".css")
                       else "application/javascript; charset=utf-8")
        elif path.startswith("/results/"):
            self._file(RESULTS_DIR / path[len("/results/"):],
                       "application/json; charset=utf-8")
        elif path.startswith("/vtt/"):
            self._file(RESULTS_DIR / "vtt" / path[len("/vtt/"):],
                       "text/vtt; charset=utf-8")
        elif path.startswith("/audio/"):
            self._file(DATA_DIR / path[len("/audio/"):],
                       "audio/wav", rangeable=True)
        elif path == "/api/session/corrections":
            qs = urllib.parse.parse_qs(
                urllib.parse.urlparse(self.path).query)
            sid = (qs.get("session_id") or [None])[0]
            with _session_lock:
                if sid:
                    rows = SESSIONS.get(sid, [])
                else:
                    rows = [r for rs in SESSIONS.values() for r in rs]
            self._json(200, {"corrections": rows})
        elif path == "/api/session/refine_queue":
            # 提炼队列只读展示（fixture：真源＝离线提炼步骤）；
            # 会话表实时内容一并列出供展示（§11.4：断连不弃，提炼
            # 消费在弃置前完成）
            with _session_lock:
                pending = [r for rs in SESSIONS.values() for r in rs]
            self._json(200, {"queue": REFINE_QUEUE_FIXTURE,
                             "session_records": pending})
        elif path == "/api/results":
            out = []
            for f in sorted(RESULTS_DIR.glob("*.json")):
                try:
                    r = json.loads(f.read_text(encoding="utf-8"))
                    out.append({
                        "id": r["recording"]["id"],
                        "label": r["recording"]["label"],
                        "generated_at": r.get("generated_at"),
                        "timings": r.get("timings", {}),
                        "verify_summary": r.get("verify", {}).get("summary", {}),
                    })
                except Exception as e:
                    out.append({"id": f.stem, "error": repr(e)})
            self._json(200, {"results": out,
                             "asr": ASR_BASE, "llm": LLM_BASE})
        else:
            self._send(404, "text/plain", b"not found")

    def do_POST(self):
        path = urllib.parse.urlparse(self.path).path
        n = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(n) or b"{}") if n else {}
        if path == "/api/session/correction":
            # 契约 11.4：{session_id, surface, reading, context?}
            # → 登记回执（scope: session，即时对后续帧生效）
            sid = body.get("session_id") or "demo"
            surface = body.get("surface")
            reading = body.get("reading")
            if not surface or not reading:
                self._json(400, {"ok": False,
                                 "error": "缺 surface / reading"})
                return
            rec = {"session_id": sid, "surface": surface,
                   "reading": reading, "context": body.get("context"),
                   "scope": "session", "layer": "contemporary",
                   "来源": "会话引用",
                   "登记时刻": time.strftime("%Y-%m-%d %H:%M:%S")}
            with _session_lock:
                SESSIONS.setdefault(sid, []).append(rec)
            self._json(200, {"ok": True, "registered": rec})
            return
        if path != "/api/run":
            self._send(404, "text/plain", b"not found")
            return
        rec_id = body.get("recording")
        if not rec_id:
            self._json(400, {"ok": False, "error": "缺 recording 参数"})
            return
        if not _run_lock.acquire(blocking=False):
            self._json(409, {"ok": False, "error": "已有管道在跑，稍后再试"})
            return
        try:
            proc = subprocess.Popen(
                [sys.executable, str(HERE / "pipeline.py"),
                 "--only", rec_id,
                 "--data", str(DATA_DIR), "--out", str(RESULTS_DIR),
                 "--asr", ASR_BASE, "--llm", LLM_BASE],
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            stdout, _ = proc.communicate(timeout=1800)
            ok = proc.returncode == 0
            self._json(200 if ok else 500,
                       {"ok": ok, "recording": rec_id,
                        "returncode": proc.returncode,
                        "log_tail": (stdout or "").strip().splitlines()[-8:]})
        finally:
            _run_lock.release()


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--port", type=int,
                    default=int(os.environ.get("VOICE_DEMO_PORT", 8406)))
    args = ap.parse_args()
    RESULTS_DIR.mkdir(exist_ok=True)
    srv = ThreadingHTTPServer(("0.0.0.0", args.port), Handler)
    print(f"[voice-demo] 纠错回路演示页 :{args.port}"
          f"  数据位={DATA_DIR}  ASR={ASR_BASE}  LLM={LLM_BASE}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()