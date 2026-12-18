# 纠错回路演示（voice-demo，item 341）

用赵元任《国语入门》第 22 课「念书」录音，把语音纠错回路的全流程实演为
一张可见的演示页。设计依据与实测收据两份正典：

- 设计：`Research/2026-12-18-voice-correction-loop-design.md`（§2 检出、
  §3.1 在线纠正三层、§2.3 归因纪律、§9 双轨字幕）；
- 收据：`Research/2026-12-18-zhaoyuanren-asr-test.md`（ASR 原始转写、
  后编辑输出、误纠首例——后编辑将李白《静夜思》「疑是地上霜」修成崔颢
  「日暮乡关何处是」，主人耳听指正入册）。

## 管道图

```
录音（testdata 持久位，2026-12-18 自 /tmp 迁入）
  │  guoyu-lesson22-16k.wav     248s  念书课（默认演示件）
  │  dialects-16k.wav           248s  读 1-10 多方言
  │  yinsong-yiyinlu-1-16k.wav  835s  吟诵遗音录（chunk_s=8，控制 GPU0 占用）
  ▼
① 8403 批式转写  POST /api/transcribe {"audio_b64"}      → ASR 原文
② 8403 流式转写  POST /api/transcribe_stream（分块）      → 部分结果帧
   部分结果是累计文本非增量，前缀对齐取差量；帧到达时刻作
   近似时间轴（§2.1 段级置信度埋点上线前的代位口径）
③ 8100 后编辑    POST /v1/chat/completions
   model qwen4-35b-a3b · temperature 0 · max_tokens 1600 ·
   chat_template_kwargs.enable_thinking = false
   ——关思考是硬约定：否则推理吃满 token、正文为空（12-18 工程收据）
④ 回环核验（本地，pipeline.py）
   ASR 原文 vs 后编辑序列比对 → 改动区间登记
   改动区间过近音核验：两侧拼音音节序列（无声调）归一化编辑距离
   计为近音度 sim ∈ [0,1]；sim ≥ 0.70 标「近音核验通过」，
   否则标「待核」（edit.unverified，耳听抽查位）
   另与核定表（registry.json）比对：静夜思误纠案人工核定在案，
   页面并排给出误纠与正解
  ▼
产出 results/<录音>.json + WebVTT 双轨导出（文字轨 / 音标轨）
  ▼
8406 演示页（server.py，stdlib 零依赖）
   上：音频回放（三录音切换，时间轴点按跳播）
   中：双轨字幕（文字轨 / 音标轨切换；音标轨＝带调拼音，
       查不到读音标「待定音」，不静默吞——§9.2 成法）
   下：三段对照（ASR 原文 / 后编辑 / 核验状态；改动段高亮，
       待核段代位低置信标注）＋ 误纠案并排展示 ＋ 管道收据
```

## 核验规则（归因纪律的执行位，§2.3）

1. 低置信归因前先分「识别错」与「音量小被判错」——本管道以两轨并记
   代位：ASR 口径（改动区间 + 近音度）与耳听口径（核定表裁定）。
2. 后编辑输出不得直通：每个改动区间都要有近音依据，依据不足者标
   `edit.unverified` 待核，进耳听抽查位。静夜思误纠即首例——后编辑
   把「你日地上爽」（近音「疑是地上霜」）修成崔颢句，近音不成立，
   属语境脑补，核定表裁定后并排登出。
3. 近音度阈值 0.70 为初值，按实测分布校准（§2.1 同纪律：先记录，
   后定阈）。

## 跑法

前置（100）：8403 ASR、8100 引擎在跑；录音在
`/mnt/data/services/narrative-stack-voice/testdata/`；
`narrative-stack-voice/.venv` 已装 pypinyin（仅重跑端点需要，
页面展示读归档 JSON，零依赖）。

```bash
# 管道（三个录音全跑；结果登记进 results/）
cd /mnt/data/services/dual3090-stack
/mnt/data/services/narrative-stack-voice/.venv/bin/python voice-demo/pipeline.py
# 或只跑念书课： --only guoyu-lesson22

# 演示页常跑服务（一条命令起，8406 占用则打印占用方，顺延自定）
bash voice-demo/scripts/demo_start.sh    # 首次起服缺归档时自动补跑管道
bash voice-demo/scripts/demo_status.sh
bash voice-demo/scripts/demo_stop.sh
```

演示页：<http://192.168.1.100:8406>

端口与服务约定：8403/8404/8405 已占用（ASR/TTS/编排器），8300–8303
已占用（监控与 studio 页面组），本页取 8406；只调不重启，8403 的
GPU0 显存不另占。

## 页面读法

- 时间轴小格：绿＝核验通过或未改动，红＝改动段且待核；点格跳播。
- 字幕窗口：播放联动，当前段高亮；音标轨切轨不重算（两轨同源同轴）。
- 三段对照：段行底色区分改动/待核；ASR 侧删除线红标＝原文被改处，
  后编辑侧绿标＝改后处；「近音度」小字为核验依据。
- 误纠案卡片：左＝后编辑误纠（崔颢句），右＝核定正解（李白
  「疑是地上霜」），近音依据与裁定人如实体登。

## GitHub 对标参照（实装前查证，2026-12-18）

| 借鉴位 | 参照仓 | 借了什么 |
|---|---|---|
| 字幕双轨与时间轴渲染 | [Mozilla/vtt.js](https://github.com/Mozilla/vtt.js)、[sampotts/plyr](https://github.com/sampotts/plyr) | WebVTT 载体与多轨切换惯例：管道双轨导出 .vtt（文字轨/音标轨），页面按时间轴逐段高亮、可下载；双轨同源同轴，切轨不重算（设计 §9.1 定名） |
| 对齐/逐词高亮 | [SYSTRAN/faster-whisper](https://github.com/SYSTRAN/faster-whisper)、[m-bain/whisperX](https://github.com/m-bain/whisperX) | 词级时间戳可视化的惯例（WordSegment 的 start/end 逐段渲染）；8403 即 faster-whisper 底座，部分结果帧按其分段口径对齐成段 |
| 纠错对照展示 | [shibing624/pycorrector](https://github.com/shibing624/pycorrector)（`examples/macbert/gradio_demo.py`） | 原文→改文对照布局：单屏并排输入文本与纠错输出、示例件常驻；本页放大为三段（原文/后编辑/核验），并加改动区间行内标记 |

## 文件清单

```
voice-demo/
├── pipeline.py          管道：转写→后编辑→回环核验→产物登记
├── server.py            演示页服务（8406，stdlib 零依赖）
├── registry.json        核定表（12-18 入册：静夜思误纠案 + 近音更正三例）
├── pages/index.html     演示页
├── pages/assets/demo.css  页面样式（8301 studio 令牌体系子集）
├── results/             管道产物（JSON + WebVTT 双轨）
└── scripts/             demo_start / demo_stop / demo_status
```