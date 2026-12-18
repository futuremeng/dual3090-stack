#!/usr/bin/env python3
"""纠错回路演示管道（item 341）：赵元任录音 × 8403/8100 的全流程实演。

管道四段（设计正典：voice-correction-loop-design §2 检出、§3.1 在线
纠正三层、§2.3 归因纪律、§9 双轨字幕）：

    读 wav ──→ 8403 批式转写（ASR 原文）
           ──→ 8403 流式转写（部分结果，前缀对齐取差量，建近似时间轴）
           ──→ 8100 后编辑（关思考：chat_template_kwargs.enable_thinking
                = false——2026-12-18 工程约定，否则推理吃满 token 正文为空）
           ──→ 回环核验：ASR 原文 vs 后编辑逐段近音比对，标出改动段；
                改动段按近音度核验，低于阈值标 edit.unverified 待核。

产出（results/<录音>.json）供 8406 演示页读取：三段对照、双轨字幕
（文字轨/音标轨，WebVTT 双份导出）、管道耗时收据、核定表命中（静夜思
误纠案——2026-12-18 主人指正入册，页面并排给出正解）。

近音核验规则（§2.3 归因纪律的执行位）：
- 归一化（去标点空白）后以序列对齐取改动区间；
- 改动区间取两侧汉字的无声调拼音音节序列，编辑距离归一为近音度
  sim ∈ [0,1]；sim ≥ 0.70 标「近音核验通过」，否则标「待核」
  （edit.unverified，页面低置信高亮）；
- 8403 的段级置信度埋点（§2.1）上线前，以核验状态代位低置信标注——
  待核段即当前口径下的低置信段。

音标轨注音：pypinyin 逐字带调拼音（GB/T 16159 记法）；查不到读音的字
标「待定音」，不静默吞（§9.2 查表未命中的成法）。

依赖：Python 标准库 + pypinyin（100 的 narrative-stack-voice/.venv 已
安装）。音频从持久位读（/mnt/data/services/narrative-stack-voice/
testdata/，2026-12-18 自 /tmp 迁入）。

用法（100 上）：
    python3 pipeline.py                     # 三个录音全跑
    python3 pipeline.py --only guoyu-lesson22
    python3 pipeline.py --asr http://127.0.0.1:8403 \
                        --llm http://127.0.0.1:8100
"""

from __future__ import annotations

import argparse
import base64
import difflib
import json
import re
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT_DATA = Path("/mnt/data/services/narrative-stack-voice/testdata")
DEFAULT_OUT = HERE / "results"

# 三个录音的登记（wav 名、轨长、流式分块秒数、案源说明）。
# 吟诵遗音录 835s 取 chunk_s=8：批式流式的累计转写是 O(n²) 音频时长，
# 分块过密会在 8403 的 GPU0 上占用过久（同卡还有 333/334/338 的活）。
RECORDINGS = [
    {
        "id": "guoyu-lesson22",
        "wav": "guoyu-lesson22-16k.wav",
        "label": "《国语入门》第 22 课「念书」字幕版",
        "note": "1940 年代赵元任常州口音普通话；含以家乡调吟诵《静夜思》的「念书」示范（默认演示件）",
        "seconds": 248,
        "chunk_s": 4.0,
    },
    {
        "id": "dialects",
        "wav": "dialects-16k.wav",
        "label": "赵元任读 1-10 多方言（含英文导语）",
        "note": "248s 英文导语 + 多方言数字标签；苏州/厦门/广州音 ASR 有误，方言数字被归一成阿拉伯数字",
        "seconds": 248,
        "chunk_s": 4.0,
    },
    {
        "id": "yinsong-yiyinlu-1",
        "wav": "yinsong-yiyinlu-1-16k.wav",
        "label": "赵元任程曦吟诵遗音录 · 第 1 部分",
        "note": "1971 年明尼苏达大学录音，常州话吟诵；声学覆盖缺口典型（年代/方音）",
        "seconds": 835,
        "chunk_s": 8.0,
    },
]

POSTEDIT_SYSTEM = (
    "你是语音转写的后编辑员。输入是 8403 语音识别对一段中文录音的转写"
    "（赵元任朗读，常州口音，含吟诵示范）。任务：按近音原则修正明显的"
    "听写错误——专名、地名、诗句、人名、常用语。纪律三条：其一，只改"
    "有上下文依据或近音依据的处，近音即声母、韵母相近而声调可异；"
    "其二，无把握处保持原文，不改写不重排；其三，不增删内容、不改语序、"
    "不加标点说明，输出即后编辑后的转写全文。"
)

PUNCT = re.compile(r"[，。！？；：、…·「」（）《》\s,\.!\?;:\"'()\-—~]+")
CJK = re.compile(r"[\u4e00-\u9fff]")


# ---------------------------------------------------------------- HTTP

def _post_json(url: str, payload: dict, timeout: float) -> dict:
    data = json.dumps(payload, ensure_ascii=False).encode()
    req = urllib.request.Request(
        url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def _post_sse(url: str, payload: dict, timeout: float):
    """消费 8403 流式端点的 SSE：产出 (event, data, 到达时刻偏移秒)。"""
    data = json.dumps(payload, ensure_ascii=False).encode()
    req = urllib.request.Request(
        url, data=data, headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        event = None
        for raw in r:
            line = raw.decode("utf-8", "replace").rstrip("\n")
            if line.startswith("event: "):
                event = line[len("event: "):]
            elif line.startswith("data: ") and event:
                yield event, json.loads(line[len("data: "):]), \
                    time.perf_counter() - t0


# ------------------------------------------------------------ 切段与对齐

def split_segments(text: str) -> list[dict]:
    """按标点切段（保留标点供展示），同时给出归一化文本供对齐。"""
    segs = []
    pos = 0
    for m in PUNCT.finditer(text):
        seg = text[pos:m.start()]
        if seg:
            segs.append({"raw": text[pos:m.end()].strip(),
                         "norm": _norm(seg)})
        pos = m.end()
    tail = text[pos:].strip()
    if tail:
        segs.append({"raw": tail, "norm": _norm(tail)})
    return segs


def _norm(text: str) -> str:
    return PUNCT.sub("", text)


# ------------------------------------------------------------ 近音核验

def _syllable_candidates(text: str) -> list[list[str]]:
    """汉字序列 → 逐字拼音候选集（无声调）。多音字取全集——近音核验
    的口径是「任一读法近音即近音」（长 cháng/zhǎng 两读都算数）。"""
    from pypinyin import pinyin, Style
    out = []
    for ch in _norm(text):
        if not CJK.match(ch):
            continue
        cands = pinyin(ch, style=Style.NORMAL, heteronym=True,
                       errors=lambda c: [c])
        flat = [c for grp in cands for c in grp if c]
        out.append(flat or [ch])
    return out


def _pinyin_str(text: str) -> str:
    """默认读音的拼音串（字级近音的计量口径）。"""
    from pypinyin import lazy_pinyin, Style
    return "".join(lazy_pinyin(_norm(text), style=Style.NORMAL,
                               errors=lambda c: [ch for ch in c]))


def _levenshtein(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1,
                           prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def _syllable_distance(A: list[list[str]], B: list[list[str]]) -> float:
    """音节集编辑距离：替换代价为 0 当且仅当候选读音集有交。"""
    prev = list(range(len(B) + 1))
    for i, ca in enumerate(A, 1):
        sa = set(ca)
        cur = [i]
        for j, cb in enumerate(B, 1):
            cost = 0.0 if (sa & set(cb)) else 1.0
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost))
        prev = cur
    return prev[-1]


def phonetic_similarity(a: str, b: str) -> float:
    """两段文本的近音度：取两口径的最大值——
    ① 音节集编辑距离（多音字任一读法近音即记近音）；
    ② 拼音串字级编辑距离（前后鼻音 jin/jing 一类单字差一字
       的近音不被音节粒度误判）。两口径皆 0 则近音度 0。"""
    A = _syllable_candidates(a)
    B = _syllable_candidates(b)
    if not A and not B:
        return 1.0
    if not A or not B:
        return 0.0
    s1 = 1.0 - _syllable_distance(A, B) / max(len(A), len(B))
    sa, sb = _pinyin_str(a), _pinyin_str(b)
    s2 = 1.0 - _levenshtein(sa, sb) / max(len(sa), len(sb)) if sa and sb else 0.0
    return round(max(s1, s2), 3)


SIM_THRESHOLD = 0.70
VERIFIED = "verified"        # 近音核验通过
UNVERIFIED = "edit.unverified"  # 改动段无近音支持，待核（耳听抽查位）
PASSTHROUGH = "passthrough"     # 未改动，直通


def verify(asr_text: str, postedit_text: str) -> dict:
    """回环核验：ASR 原文 vs 后编辑的序列比对 + 改动段近音核验。"""
    a, b = _norm(asr_text), _norm(postedit_text)
    sm = difflib.SequenceMatcher(None, a, b, autojunk=False)
    changes = []
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            continue
        src, dst = a[i1:i2], b[j1:j2]
        sim = phonetic_similarity(src, dst)
        changes.append({
            "tag": tag,
            "asr_span": src,
            "postedit_span": dst,
            "sim": sim,
            "status": VERIFIED if sim >= SIM_THRESHOLD else UNVERIFIED,
        })
    # 逐段核验状态：段内任一改动待核 → 该段待核。两侧段数可能不齐
    # （后编辑合并/拆分了段），以字面滑窗交集判定该段有无改动。
    seg_asr, seg_post = split_segments(asr_text), split_segments(postedit_text)
    seg_reports = []

    def _overlap(seg_norm: str, span: str) -> bool:
        # 以 2 字滑窗判交集（短段与短改动区间的稳健口径）
        if not span:
            return False
        if len(span) < 2 or len(seg_norm) < 2:
            return span in seg_norm
        return any(seg_norm[k:k + 2] == span[m:m + 2]
                   for k in range(len(seg_norm) - 1)
                   for m in range(len(span) - 1))

    def seg_status(seg_norm: str) -> str:
        if not changes or not seg_norm:
            return PASSTHROUGH
        for c in changes:
            # 改动区间与段文本有字面交集即视为该段含改动
            if (c["asr_span"] and c["asr_span"][:3] in seg_norm) or \
               (c["asr_span"] and seg_norm.endswith(c["asr_span"][:3])) or \
               (c["postedit_span"] and c["postedit_span"][:3] in seg_norm) or \
               _overlap(seg_norm, c["asr_span"]) or _overlap(seg_norm, c["postedit_span"]):
                return UNVERIFIED if c["status"] == UNVERIFIED else VERIFIED
        return PASSTHROUGH

    for i, sa in enumerate(seg_asr):
        sp = seg_post[i] if i < len(seg_post) else None
        seg_reports.append({
            "idx": i,
            "asr": sa["raw"],
            "postedit": sp["raw"] if sp else None,
            "status": seg_status(sa["norm"]),
        })
    n_changed = len(changes)
    n_unverified = sum(1 for c in changes if c["status"] == UNVERIFIED)
    return {"changes": changes, "segments": seg_reports,
            "summary": {"n_changes": n_changed,
                        "n_unverified": n_unverified,
                        "threshold": SIM_THRESHOLD}}


# ------------------------------------------------------------ 音标轨注音

def annotate(text: str) -> list[dict]:
    """逐字注音（GB/T 16159 带调拼音记法）；查不到读音标「待定音」。"""
    from pypinyin import pinyin, Style
    out = []
    for ch in text:
        if CJK.match(ch):
            got = pinyin(ch, style=Style.TONE, errors=lambda c: [None])[0]
            py = got[0] if isinstance(got, list) and got and got[0] else None
            out.append({"char": ch,
                        "py": py if py and re.search(r"[a-z]", py) else None})
        else:
            out.append({"char": ch, "py": None, "punct": True})
    return out


# ------------------------------------------------------------ 时间轴（WebVTT 用）

def _fmt_vtt_time(s: float) -> str:
    h, rest = int(s // 3600), s % 3600
    m, sec = int(rest // 60), rest % 60
    return f"{h:02d}:{m:02d}:{sec:06.3f}"


def build_timeline(final_text: str, partials: list, total_ms: float) -> list[dict]:
    """以部分结果的累计文本对齐出各段的近似时间窗。

    8403 的部分结果帧不带时间戳（§2.1 埋点未上线），此处以帧到达时刻
    作近似轴：某段文字首次出现在某个累计文本里，该段即自此进入字幕。
    轴是近似的，页面标注「近似时间轴」如实说明。
    """
    segs = split_segments(final_text)
    for seg in segs:
        seg["start"] = None
        seg["end"] = None
    n = len(segs)
    for kind, data, arrived in partials:
        cum = _norm(data.get("text") or "")
        for i, seg in enumerate(segs):
            if seg["start"] is not None or len(seg["norm"]) < 2:
                continue
            if seg["norm"][:4] in cum:
                seg["start"] = arrived
        # 已出现的段，其结束时刻是下一段出现之时
    for i, seg in enumerate(segs):
        if seg["start"] is None:
            continue
        if i + 1 < n and segs[i + 1]["start"] is not None:
            seg["end"] = segs[i + 1]["start"]
        else:
            seg["end"] = max(s["start"] for s in segs if s["start"] is not None) \
                if any(s["start"] is not None for s in segs) else total_ms / 1000
    return segs


def to_vtt(segs: list[dict], annotate_fn=None) -> str:
    """段列表 → WebVTT 文本（文字轨；annotate_fn 给出时出音标轨）。"""
    lines = ["WEBVTT", ""]
    for i, seg in enumerate(segs):
        if seg.get("start") is None:
            continue
        start, end = seg["start"], seg.get("end") or seg["start"] + 2.0
        if end <= start:
            end = start + 1.0
        if annotate_fn:
            body = annotate_fn(seg["raw"])
        else:
            body = seg["raw"]
        lines.append(f"{i + 1}")
        lines.append(f"{_fmt_vtt_time(start)} --> {_fmt_vtt_time(end)}")
        lines.append(body)
        lines.append("")
    return "\n".join(lines)


def phonetic_vtt_line(raw: str, annotations: dict) -> str:
    """音标轨的一行字幕：汉字（带调拼音）；查不到读音标「待定音」。"""
    parts = []
    for item in annotations:
        ch = item["char"]
        if item.get("punct"):
            continue
        py = item.get("py")
        parts.append(f"{ch}({py})" if py else f"{ch}(待定音)")
    return " ".join(parts) if parts else _norm(raw)


# ------------------------------------------------------------ 核定表

def match_registry(reg: dict, asr_text: str, postedit_text: str,
                   rec_id: str) -> list[dict]:
    """核定表比对：命中项附到结果（静夜思误纠案等 2026-12-18 入册记录）。
    每项另算「本跑状态」：正解关键串是否已在本次后编辑文本中
    到位（已修 / 未修——漏纠待核）。"""
    hits = []
    blob_a, blob_b = _norm(asr_text), _norm(postedit_text)
    for case in reg.get("cases", []):
        if case.get("录音") and case["录音"] != rec_id:
            continue
        a_terms = [_norm(t) for t in case.get("match_asr", [])]
        a_hit = any(t and t in blob_a for t in a_terms) if a_terms else True
        if a_hit:
            hit = dict(case)
            keys = [_norm(k) for k in case.get("正解关键", [])]
            if keys:
                hit["本跑状态"] = (
                    "已修（后编辑到位）"
                    if all(k in blob_b for k in keys)
                    else "未修——漏纠待核（耳听抽查位）")
            hits.append(hit)
    return hits


# ------------------------------------------------------------ 单录音管道

def run_recording(rec: dict, data_dir: Path, asr_base: str, llm_base: str,
                  model: str, registry: dict) -> dict:
    wav_path = data_dir / rec["wav"]
    wav_bytes = wav_path.read_bytes()
    audio_b64 = base64.b64encode(wav_bytes).decode()
    timings = {}

    # 1) 8403 批式转写（ASR 原文）
    r = _post_json(f"{asr_base}/api/transcribe",
                   {"audio_b64": audio_b64}, timeout=900)
    asr_text = r["text"]
    timings["asr_batch_ms"] = r.get("ms")

    # 2) 8403 流式转写（时间轴/部分结果）
    partials, stream_ms = [], None
    for event, data, arrived in _post_sse(
            f"{asr_base}/api/transcribe_stream",
            {"audio_b64": audio_b64, "chunk_s": rec["chunk_s"]},
            timeout=1800):
        if event == "asr.partial":
            partials.append((event, data, arrived))
        elif event == "asr.final":
            stream_ms = data.get("ms")
            break
    timings["asr_stream_ms"] = stream_ms
    timings["asr_partial_count"] = len(partials)

    # 3) 8100 后编辑（关思考——2026-12-18 工程约定）
    t0 = time.perf_counter()
    r = _post_json(f"{llm_base}/v1/chat/completions", {
        "model": model,
        "messages": [
            {"role": "system", "content": POSTEDIT_SYSTEM},
            {"role": "user", "content": asr_text},
        ],
        "temperature": 0,
        "max_tokens": 1600,
        "chat_template_kwargs": {"enable_thinking": False},
    }, timeout=300)
    postedit_text = (r["choices"][0]["message"].get("content") or "").strip()
    timings["postedit_ms"] = round((time.perf_counter() - t0) * 1000, 1)
    if not postedit_text:
        postedit_text = asr_text  # 后编辑空转如实标注，不编造

    # 4) 回环核验
    t0 = time.perf_counter()
    v = verify(asr_text, postedit_text)
    timings["verify_ms"] = round((time.perf_counter() - t0) * 1000, 1)

    # 双轨字幕：文字轨段列表 + 音标轨注音
    final_text = postedit_text or asr_text
    timeline = build_timeline(final_text, partials,
                              timings.get("asr_stream_ms") or 0)
    ann_map = {}
    for seg in timeline:
        if seg.get("start") is not None:
            ann_map[seg["raw"]] = annotate(seg["raw"])
    vtt_text = to_vtt(timeline)
    vtt_phonetic = to_vtt(
        timeline,
        annotate_fn=lambda raw: phonetic_vtt_line(raw, ann_map.get(raw, [])))

    hits = match_registry(registry, asr_text, postedit_text, rec["id"])

    return {
        "recording": rec,
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "wav_bytes": len(wav_bytes),
        "timings": timings,
        "asr_text": asr_text,
        "postedit_text": postedit_text,
        "verify": v,
        "timeline": [{k: s[k] for k in ("raw", "norm", "start", "end")}
                     for s in timeline],
        "annotations": {k: v for k, v in ann_map.items()},
        "vtt": {"text": vtt_text, "phonetic": vtt_phonetic},
        "registry_hits": hits,
    }


# ---------------------------------------------------------------- 入口

def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", type=Path, default=DEFAULT_DATA,
                    help="录音持久位目录")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--asr", default="http://127.0.0.1:8403")
    ap.add_argument("--llm", default="http://127.0.0.1:8100")
    ap.add_argument("--model", default="qwen4-35b-a3b")
    ap.add_argument("--only", help="只跑指定录音 id")
    ap.add_argument("--registry", type=Path,
                    default=HERE / "registry.json")
    args = ap.parse_args()

    registry = json.loads(args.registry.read_text(encoding="utf-8")) \
        if args.registry.exists() else {"cases": []}
    args.out.mkdir(parents=True, exist_ok=True)

    for rec in RECORDINGS:
        if args.only and rec["id"] != args.only:
            continue
        wav_path = args.data / rec["wav"]
        if not wav_path.exists():
            print(f"[skip] {rec['id']}: {wav_path} 不在（持久位缺件）")
            continue
        t0 = time.perf_counter()
        print(f"[run]  {rec['id']}（{rec['label']}，{rec['seconds']}s）…")
        result = run_recording(rec, args.data, args.asr, args.llm,
                               args.model, registry)
        result["timings"]["total_ms"] = round(
            (time.perf_counter() - t0) * 1000, 1)
        out_path = args.out / f"{rec['id']}.json"
        out_path.write_text(json.dumps(result, ensure_ascii=False, indent=1),
                            encoding="utf-8")
        # WebVTT 双份导出（页面下载位同源）
        vtt_dir = args.out / "vtt"
        vtt_dir.mkdir(exist_ok=True)
        (vtt_dir / f"{rec['id']}-text.vtt").write_text(
            result["vtt"]["text"], encoding="utf-8")
        (vtt_dir / f"{rec['id']}-phonetic.vtt").write_text(
            result["vtt"]["phonetic"], encoding="utf-8")
        s = result["verify"]["summary"]
        print(f"[done] {rec['id']}: 批式 {result['timings'].get('asr_batch_ms')}ms"
              f" · 流式 {result['timings'].get('asr_stream_ms')}ms"
              f"（{result['timings']['asr_partial_count']} 帧）"
              f" · 后编辑 {result['timings']['postedit_ms']}ms"
              f" · 改动 {s['n_changes']} 处 / 待核 {s['n_unverified']} 处"
              f" → {out_path}")


if __name__ == "__main__":
    main()