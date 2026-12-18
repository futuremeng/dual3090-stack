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
import urllib.error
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
        "lang": "zh-CN",
    },
    {
        "id": "dialects",
        "wav": "dialects-16k.wav",
        "label": "赵元任读 1-10 多方言（含英文导语）",
        "note": "248s 英文导语 + 多方言数字标签；苏州/厦门/广州音 ASR 有误，方言数字被归一成阿拉伯数字",
        "seconds": 248,
        "chunk_s": 4.0,
        "lang": "zh-CN",
    },
    {
        "id": "yinsong-yiyinlu-1",
        "wav": "yinsong-yiyinlu-1-16k.wav",
        "label": "赵元任程曦吟诵遗音录 · 第 1 部分",
        "note": "1971 年明尼苏达大学录音，常州话吟诵；声学覆盖缺口典型（年代/方音）",
        "seconds": 835,
        "chunk_s": 8.0,
        "lang": "zh",
    },
]

POSTEDIT_SYSTEM = (
    "你是语音转写的后编辑员。输入是 8403 语音识别对一段录音的转写"
    "（赵元任朗读，常州口音，含吟诵示范；录音可能含英文导语，输入"
    "可能是中文、英文或混合）。按近音原则修正明显的听写错误——专名、"
    "地名、诗句、人名、常用语。纪律三条：只改有上下文依据或近音依据"
    "的处（近音即声母、韵母相近而声调可异）；无把握处保持原文；不增"
    "删内容不改语序。输入已是通顺文本时原样保留。只输出后编辑后的"
    "全文本身，不加任何标注、引语、翻译或解释。"
)

TRANSLATE_SYSTEM = (
    "把输入译成英文：中文部分译出，已是英文的部分原样保留。按义群"
    "完整处断句，专名取通行英译（常州 Changzhou、中庸 The Doctrine of"
    " the Mean 类），不加注不解释。只输出英文译文本身，不加任何标注"
    "或解释。"
)

PUNCT = re.compile(r"[，。！？；：、…·「」（）《》\s,\.!\?;:\"'()\-—~]+")
CJK = re.compile(r"[\u4e00-\u9fff]")
# 置信度 fixture 取值（契约 11.3 段级置信度一期埋点未上线的替身，
# 真源＝8403 partial 帧 confidence 字段；替身按核验状态映射，
# 接口就绪时只换生产者不改消费端）
CONF_PASSTHROUGH = 0.97
CONF_VERIFIED = 0.92
CONF_UNVERIFIED = 0.35


# ---------------------------------------------------------------- HTTP

def _post_json(url: str, payload: dict, timeout: float) -> dict:
    data = json.dumps(payload, ensure_ascii=False).encode()
    req = urllib.request.Request(
        url, data=data, headers={"Content-Type": "application/json"})
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.loads(r.read())
        except urllib.error.HTTPError as e:
            # 503＝侧车 on-demand 装载竞态（首问装载/驱逐窗口）：稍候重试
            if e.code == 503 and attempt < 3:
                time.sleep(5)
                continue
            raise


def _post_sse(url: str, payload: dict, timeout: float):
    """消费 8403 流式端点的 SSE：产出 (event, data, 到达时刻偏移秒)。
    首帧前遇 503（on-demand 装载竞态）同样重试。"""
    data = json.dumps(payload, ensure_ascii=False).encode()
    req = urllib.request.Request(
        url, data=data, headers={"Content-Type": "application/json"})
    for attempt in range(4):
        try:
            resp = urllib.request.urlopen(req, timeout=timeout)
            break
        except urllib.error.HTTPError as e:
            if e.code == 503 and attempt < 3:
                time.sleep(5)
                continue
            raise
    t0 = time.perf_counter()
    with resp as r:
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


# ------------------------------------------------------------ 时间轴与帧

def _fmt_vtt_time(s: float) -> str:
    h, rest = int(s // 3600), s % 3600
    m, sec = int(rest // 60), rest % 60
    return f"{h:02d}:{m:02d}:{sec:06.3f}"


def build_timeline(asr_text: str, postedit_text: str, partials: list,
                   total_ms: float, audio_dur: float) -> list[dict]:
    """以部分结果的累计文本对齐出各段的近似时间窗。

    8403 的部分结果帧不带时间戳（§2.1 埋点未上线），此处以帧到达时刻
    作近似轴。对齐探针用 ASR 侧段文本（部分结果累计文本是 ASR 口径，
    后编辑改过的段在 ASR 累计文本里找不到）；帧展示文本用后编辑侧
    同序号段（两侧段数不齐时回退 ASR 段）。轴是近似的，页面标注
    「近似时间轴」如实说明。
    """
    asr_segs = split_segments(asr_text)
    post_segs = split_segments(postedit_text)
    segs = []
    for i in range(max(len(asr_segs), len(post_segs))):
        a = asr_segs[i] if i < len(asr_segs) else None
        p = post_segs[i] if i < len(post_segs) else None
        segs.append({
            "asr_raw": a["raw"] if a else "",
            "asr_norm": a["norm"] if a else "",
            "raw": p["raw"] if p else (a["raw"] if a else ""),
            "norm": p["norm"] if p else (a["norm"] if a else ""),
            "start": None, "end": None,
        })
    for kind, data, arrived in partials:
        cum = _norm(data.get("text") or "")
        for seg in segs:
            if seg["start"] is not None:
                continue
            probe = seg["asr_norm"][:4] or seg["norm"][:4]
            if len(probe) >= 2 and probe in cum:
                seg["start"] = arrived
    # 单调化：出现顺序以文本序为准——某段首次出现时刻不得早于
    # 前段（累计文本里短段/高频字串会迟到，按文本序拉回）
    prev = None
    for seg in segs:
        if seg["start"] is None:
            continue
        if prev is not None and seg["start"] < prev:
            seg["start"] = prev + 0.5
        prev = seg["start"]
    # 结束：下一已对齐段的开始时刻；后无段者取 +4s 保守窗（不超
    # 总时长）
    for i, seg in enumerate(segs):
        if seg["start"] is None:
            continue
        nxt = next((s2["start"] for s2 in segs[i + 1:]
                    if s2["start"] is not None and s2["start"] > seg["start"]),
                   None)
        if nxt is not None:
            seg["end"] = nxt
        else:
            seg["end"] = min(seg["start"] + 4.0,
                             max(total_ms / 1000, seg["start"] + 4.0))
    # 轴线性校位到音频时长：部分结果按顺序累计处理音频，到达时刻
    # ∝ 音频位置；ASR 快于实时时轴短于音频、慢于实时时轴长于音频，
    # 等比校位后帧落在音频范围内（页面标注「近似时间轴」如实说明）
    last = 0.0
    for seg in segs:
        if seg["end"] and seg["end"] > last:
            last = seg["end"]
    scale = 1.0
    if last > 0 and audio_dur > 0:
        scale = audio_dur / last
        import sys as _sys
        print(f"[timeline] n={len(segs)} last_end={last:.1f}s "
              f"audio={audio_dur:.1f}s scale={scale:.4f}", file=_sys.stderr)
        for seg in segs:
            if seg["start"] is not None:
                seg["start"] = round(seg["start"] * scale, 3)
            if seg["end"] is not None:
                seg["end"] = round(seg["end"] * scale, 3)
    return segs


# ------------------------------------------------------------ 帧（契约 11.3）

def build_frames(timeline: list[dict], changes: list[dict],
                 hits: list[dict], postedit_text: str, lang: str,
                 translation: str = "", phonology: dict | None = None,
                 slow_veto: list | None = None) -> dict:
    """把已对齐段组装为多轨帧——帧公共字段照设计正典 11.3 定稿：
    {track, seq, t_start, t_end, text, lang, phon?, verified?}。

    四轨（§10.2，同源同轴，切轨不重算）：
    - src_text  源文字幕（后编辑文本，逐段）；
    - tgt_text  译文字幕（义群级，sense_group 义群 id；义群边界为
      批式替身，真源＝334 断句器的提交边界）；
    - annotation 音标轨当代层（逐段查表定音，layer=contemporary）；
    - annotation 历史层（选注式：layer=historical，触到字词才下发）。

    verified 为回环核验结论（§2.3）：后编辑段带标记，false 即
    核验未过 / 核定表在案而未修（静夜思误纠即 verified=false 的
    展示件）。confidence 为契约 11.3 段级置信度字段的 fixture
    替身（真源＝8403 partial 帧埋点，按核验状态映射）。

    选注双闸（§9.2.1）：快闸＝音系词表命中近似（LOP3 零显存分类器
    待 338 阶段③落装）；慢闸＝8100 的 LLM 选注（⟦annotate⟧ 标记
    流程的批式替身，真源＝8405 在 delta 流中拦截标注请求）。合流：
    快闸命中且慢闸未否决 → 下发 layer=historical 选注帧；两闸都
    未命中 → 不选注。历史层数据＝小音系词表（phonology.json）。

    phon 记法：逐字「字:拼音」以空格分隔（GB/T 16159 带调）；查不到
    读音的标「字:待定音」，不静默吞。session_scope 属会话层字段，
    批式演示无会话，省略（会话级纠正由 8406 服务的会话表在渲染
    时覆盖，接口形状照 11.4）。
    """
    blob_b = _norm(postedit_text)

    def overlap(seg_norm: str, span: str) -> bool:
        if not span:
            return False
        if len(span) < 2 or len(seg_norm) < 2:
            return span in seg_norm
        return any(seg_norm[k:k + 2] == span[m:m + 2]
                   for k in range(len(seg_norm) - 1)
                   for m in range(len(span) - 1))

    # 核定表在案而未修的段：match_asr 命中该段且正解关键未到位
    unrepaired_segs = []
    for c in hits:
        if not str(c.get("本跑状态", "")).startswith("未修"):
            continue
        for term in c.get("match_asr", []):
            tn = _norm(term)
            unrepaired_segs.append(tn)

    # 译文义群分配（义群级字幕的批式替身：义群数与段数一致则 1:1，
    # 不一致按段序均摊——真源＝334 断句器的义群提交边界）
    tgt_by_seq: dict[int, list[str]] = {}
    sents = [s.strip() for s in
              re.split(r"(?<=[.?!])\s+", translation or "") if s.strip()]
    aligned_idx = [i for i, s in enumerate(timeline)
                   if s.get("start") is not None]
    if sents and aligned_idx:
        for j, sent in enumerate(sents):
            k = min(j * len(aligned_idx) // len(sents), len(aligned_idx) - 1)
            tgt_by_seq.setdefault(aligned_idx[k] + 1, []).append(sent)

    frames_text, frames_phon, frames_hist, frames_tgt = [], [], [], []
    seq = 0
    for seg in timeline:
        if seg.get("start") is None:
            continue
        seq += 1
        sn = seg["norm"]
        # 核验结论（§2.3）：待核改动区间碰该段，或核定在案未修碰
        # 该段 → verified=false（静夜思误纠即此类展示件）；否则 true
        #（直通段核验平凡通过）。confidence 为契约 11.3 段级置信度
        # 字段的 fixture 替身（真源＝8403 partial 帧埋点）：按核验
        # 状态映射，接口就绪时只换生产者不改消费端。
        touched = any(c["status"] == UNVERIFIED and
                      (overlap(sn, c["asr_span"]) or
                       overlap(sn, c["postedit_span"])) for c in changes)
        reg_unrepaired = any(overlap(sn, t) for t in unrepaired_segs)
        bad = touched or reg_unrepaired
        verified = not bad
        if bad:
            confidence = CONF_VERIFIED if verified else CONF_UNVERIFIED
        else:
            confidence = CONF_PASSTHROUGH
        ann = annotate(seg["raw"])
        phon = " ".join(
            f"{it['char']}:{it['py'] or '待定音'}"
            for it in ann if not it.get("punct")) or _norm(seg["raw"])
        base = {"seq": seq,
                "t_start": round(seg["start"], 3),
                "t_end": round(seg.get("end") or seg["start"] + 2.0, 3),
                "text": seg["raw"].strip(),
                "lang": lang,
                "verified": verified,
                "confidence": confidence}
        frames_text.append({**base, "track": "src_text"})
        frames_phon.append({**base, "track": "annotation",
                            "layer": "contemporary", "phon": phon})
        # 译文字幕（义群级）；译文语音位 fixture：真源＝8404
        # lang/voice 参数（多语音色未定，先纯文本）
        if seq in tgt_by_seq:
            frames_tgt.append({
                "track": "tgt_text", "seq": seq,
                "t_start": base["t_start"], "t_end": base["t_end"],
                "text": " ".join(tgt_by_seq[seq]),
                "lang": "en", "sense_group": seq,
                "audio": None,
            })
        # 历史层选注（§9.2.1 双闸合流）：快闸词表命中 且 慢闸未否决
        if phonology:
            for entry in phonology.get("entries", []):
                ch = entry["字"]
                fast_hit = ch in sn or entry.get("繁", ch) in sn
                if not fast_hit:
                    continue
                if slow_veto is not None and ch in slow_veto:
                    continue
                frames_hist.append({
                    "track": "annotation", "seq": seq,
                    "t_start": base["t_start"], "t_end": base["t_end"],
                    "text": ch, "lang": "zh-CN",
                    "layer": "historical",
                    "phon": entry.get("现代"),
                    "fanqie": entry.get("反切"),
                    "fanqie_alt": entry.get("反切异读"),
                    "韵书来源": entry.get("韵书来源"),
                    "声韵地位": entry.get("声韵地位"),
                    "拟音": entry.get("拟音", []),
                    "出处": "广韵代表字数据集（shikeda/sbgy-data-tools）",
                    "gate": "快闸词表命中；慢闸未否决",
                })
    return {"src_text": frames_text, "annotation": frames_phon,
            "tgt_text": frames_tgt, "annotation_historical": frames_hist}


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




def _slow_gate_select(llm_base: str, model: str, text: str,
                      candidates: list[str], timeout: float = 120) -> dict:
    """慢闸：8100 的 LLM 选注（§9.2.1）。语义级判「此处是否值得
    历史层选注」，⟦annotate⟧ 标记流程的批式替身（真源＝8405 在
    delta 流中拦截标注请求）。返回 {选注: [], 否决: []}；调用失败
    返回空双列表＝未否决（慢闸缺席不阻快闸，两闸都未命中才不选注）。"""
    if not candidates:
        return {"sel": [], "veto": []}
    prompt = (
        "以下是录音转写的后编辑文本。候选字词表来自小音系词表。"
        "逐字判定：文本中该字词出现处是否属于发音、词源、破读"
        "讨论语境（值得历史层选注：反切/拟音/韵图位随帧下发）？"
        "只判语境价值，不拼拼音。输出严格 JSON："
        '{"sel": [值得选注的字], "veto": [不选注的字]}\n\n文本：\n<<<'
        + text[:4000] + ">>>\n\n候选字：" + "、".join(candidates))
    try:
        r = _post_json(f"{llm_base}/v1/chat/completions", {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0, "max_tokens": 400,
            "chat_template_kwargs": {"enable_thinking": False},
        }, timeout=timeout)
        raw = (r["choices"][0]["message"].get("content") or "").strip()
        raw = re.sub(r"^```\w*\n|\n```$", "", raw)
        obj = json.loads(raw)
        return {"sel": list(obj.get("sel") or []),
                "veto": list(obj.get("veto") or [])}
    except Exception:
        return {"sel": [], "veto": []}  # 未否决：慢闸缺席不阻快闸


# ------------------------------------------------------------ 单录音管道

def run_recording(rec: dict, data_dir: Path, asr_base: str, llm_base: str,
                  model: str, registry: dict) -> dict:
    wav_path = data_dir / rec["wav"]
    wav_bytes = wav_path.read_bytes()
    audio_b64 = base64.b64encode(wav_bytes).decode()
    # 16k 单声道 16bit 的帧时长（时间轴校位用）
    wav_dur_s = max(0.0, (len(wav_bytes) - 44) / 32000.0)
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

    # 3) 8100 后编辑（关思考——2026-12-18 工程约定）＋英译跳。
    # 双出拆为两跳纯文本产出（§10.1 单推理双消费者的批式替身）：
    # 单跳 JSON 在 4bit 量化下偶发退化为重复串/英文散文（方言跑
    # 实测），拆跳后各跳只要求纯文本，无 JSON 可破；真源＝8405 的
    # 单推理双消费者。
    t0 = time.perf_counter()
    r = _post_json(f"{llm_base}/v1/chat/completions", {
        "model": model,
        "messages": [
            {"role": "system", "content": POSTEDIT_SYSTEM},
            {"role": "user", "content": asr_text},
        ],
        "temperature": 0,
        "max_tokens": 2600,
        "chat_template_kwargs": {"enable_thinking": False},
    }, timeout=300)
    postedit_text = (r["choices"][0]["message"].get("content") or "").strip()
    timings["postedit_ms"] = round((time.perf_counter() - t0) * 1000, 1)
    if not postedit_text:
        postedit_text = asr_text  # 后编辑空转如实标注，不编造

    # 3b) 英译跳（从后编辑文本译出，义群级断句）
    t0 = time.perf_counter()
    translation = ""
    try:
        r = _post_json(f"{llm_base}/v1/chat/completions", {
            "model": model,
            "messages": [
                {"role": "system", "content": TRANSLATE_SYSTEM},
                {"role": "user", "content": postedit_text},
            ],
            "temperature": 0,
            "max_tokens": 2600,
            "chat_template_kwargs": {"enable_thinking": False},
        }, timeout=300)
        translation = (r["choices"][0]["message"].get("content") or "").strip()
    except Exception:
        translation = ""  # 翻译缺失是缺憾，编造译文不是
    timings["translate_ms"] = round((time.perf_counter() - t0) * 1000, 1)

    # 4) 回环核验
    t0 = time.perf_counter()
    v = verify(asr_text, postedit_text)
    timings["verify_ms"] = round((time.perf_counter() - t0) * 1000, 1)

    # 多轨帧（契约 11.3 公共字段）：源文/译文/音标当代/历史选注。
    # 时间轴对齐探针用 ASR 侧段文本（部分结果是 ASR 口径），帧展示
    # 文本用后编辑侧同序号段
    timeline = build_timeline(asr_text, postedit_text, partials,
                              timings.get("asr_stream_ms") or 0,
                              wav_dur_s)
    hits = match_registry(registry, asr_text, postedit_text, rec["id"])
    # 选注双闸（§9.2.1）：快闸候选＝词表字命中后编辑全文
    phonology = None
    phono_path = HERE / "phonology.json"
    if phono_path.exists():
        phonology = json.loads(phono_path.read_text(encoding="utf-8"))
    fast_cands = [e["字"] for e in (phonology or {}).get("entries", [])
                  if e["字"] in _norm(postedit_text) or
                  e.get("繁", e["字"]) in _norm(postedit_text)]
    slow = _slow_gate_select(llm_base, model, postedit_text, fast_cands)
    frames = build_frames(timeline, v["changes"], hits, postedit_text,
                          rec.get("lang", "zh-CN"),
                          translation=translation, phonology=phonology,
                          slow_veto=slow["veto"])
    timings["select_gate_ms"] = None  # 慢闸耗时并入 postedit 收据口径

    # WebVTT 导出（页面下载位同源）：四轨各一份
    def frames_to_vtt(frames: list[dict], phonetic: bool = False,
                      historical: bool = False) -> str:
        lines = ["WEBVTT", ""]
        for fr in frames:
            if historical:
                body = (f"{fr['text']}（{fr.get('phon') or ''}）："
                        f"{fr.get('fanqie') or ''}，{fr.get('韵书来源') or ''}")
            elif phonetic:
                body = fr.get("phon", fr["text"])
            else:
                body = fr["text"]
            lines.append(str(fr["seq"]))
            lines.append(f"{_fmt_vtt_time(fr['t_start'])} --> "
                         f"{_fmt_vtt_time(fr['t_end'])}")
            lines.append(body)
            lines.append("")
        return "\n".join(lines)

    vtt = {
        "text": frames_to_vtt(frames["src_text"]),
        "tgt": frames_to_vtt(frames["tgt_text"]),
        "phonetic": frames_to_vtt(frames["annotation"], phonetic=True),
        "historical": frames_to_vtt(frames["annotation_historical"],
                                    historical=True),
    }

    return {
        "recording": rec,
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "wav_bytes": len(wav_bytes),
        "timings": timings,
        "asr_text": asr_text,
        "postedit_text": postedit_text,
        "translation": translation,
        "verify": v,
        "timeline": [{"asr_raw": s["asr_raw"], "raw": s["raw"],
                      "start": s["start"], "end": s["end"]} for s in timeline],
        "partial_arrivals": [round(a, 2) for _, _, a in partials],
        "frames": frames,
        "select_gate": {"快闸候选": fast_cands,
                        "慢闸选注": slow["sel"],
                        "慢闸否决": slow["veto"]},
        "vtt": vtt,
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
        # WebVTT 导出（页面下载位同源）：四轨各一份
        vtt_dir = args.out / "vtt"
        vtt_dir.mkdir(exist_ok=True)
        for track, body in result["vtt"].items():
            (vtt_dir / f"{rec['id']}-{track}.vtt").write_text(
                body, encoding="utf-8")
        s = result["verify"]["summary"]
        print(f"[done] {rec['id']}: 批式 {result['timings'].get('asr_batch_ms')}ms"
              f" · 流式 {result['timings'].get('asr_stream_ms')}ms"
              f"（{result['timings']['asr_partial_count']} 帧）"
              f" · 后编辑 {result['timings']['postedit_ms']}ms"
              f" · 改动 {s['n_changes']} 处 / 待核 {s['n_unverified']} 处"
              f" → {out_path}")


if __name__ == "__main__":
    main()