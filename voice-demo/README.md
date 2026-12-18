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
   改动区间过近音核验：双口径取最大——① 音节集编辑距离（多音字
   任一读法近音即记近音）② 拼音串字级编辑距离（前后鼻音一类
   单字差一字不误判）；sim ≥ 0.70 标「近音核验通过」，
   否则标「待核」（edit.unverified，耳听抽查位）
   另与核定表（registry.json）比对：静夜思误纠案人工核定在案，
   页面并排给出误纠与正解
  ▼
产出 results/<录音>.json（帧数据层照契约 11.3 公共字段定稿，见下节）
+ WebVTT 双轨导出（文字轨 / 音标轨）
  ▼
8406 演示页（server.py，stdlib 零依赖）
   上：音频回放（三录音切换，时间轴点按跳播）
   中：双轨字幕（文字轨 / 音标轨切换；音标轨＝带调拼音，
       查不到读音标「待定音」，不静默吞——§9.2 成法）
   下：三段对照（ASR 原文 / 后编辑 / 核验状态；改动段高亮，
       待核段代位低置信标注）＋ 误纠案并排展示 ＋ 管道收据
```

## 帧数据结构（接口契约 11.3 定稿）

演示页虽是直调 8403/8100 的管道演示（生产惯例是只调 8405，demo 例外），
帧数据结构照设计正典 11.3 定稿，将来 8405 帧流就绪时页面零改接生产：

```jsonc
// results/<录音>.json 的 frames 字段：双轨帧，同源同轴（设计 9.1）
{"frames": {
  "src_text": [   // 文字轨
    {"track": "src_text", "seq": 1, "t_start": 12.3, "t_end": 15.0,
     "text": "疑是地上霜", "lang": "zh-CN", "verified": true}
  ],
  "annotation": [ // 音标轨：同帧同轴加 phon，切轨不重算
    {"track": "annotation", "seq": 1, "t_start": 12.3, "t_end": 15.0,
     "text": "疑是地上霜", "lang": "zh-CN", "verified": true,
     "phon": "疑:yí 是:shì 地:dì 上:shàng 霜:shuāng"}
  ]
}}
```

- 公共字段 `{track, seq, t_start, t_end, text, lang, phon?,
  verified?}` 照 11.3；音字对齐靠 t_start/t_end 与 seq；
- 后编辑段带 `verified` 标记：回环核验未过或核定在案而未修者为
  `false`（静夜思误纠即 `verified=false` 的展示件），消费端标
  `edit.unverified` 不直通；
- `phon` 记法：逐字「字:拼音」空格分隔（GB/T 16159 带调）；查不到
  读音标「字:待定音」，不静默吞；
- `session_scope` 属会话层字段（11.4），批式演示无会话，省略；
- 未对齐段（帧到达时刻盲区）不入帧；WebVTT 双份导出同源。

## 完整展示导览（能力 ↔ 正典章节）

demo 在念书课录音上实演设计正典的全部能力（主人 12-18 范围扩展指令）：

| 页面块 | 能力 | 正典章节 |
|---|---|---|
| 一、音频回放 | 三录音切换、时间轴点按跳播 | 数据层＝帧（11.3） |
| 二、四轨字幕 | 源文 / 译文（English）/ 音标（当代层）/ 历史层选注，同源同轴切轨不重算 | §9.1 双轨、§9.6 三 选注式实时、§10.2 四轨 |
| 三、会话级纠正 | 当场纠正登记（如「传 念 zhuàn」），音标轨即时生效；提炼队列只读展示 | §3.3 会话表、契约 11.4 |
| 四、回环核验 | 静夜思误纠案（崔颢案标误纠，正解「疑是地上霜」并排） | §2.3 归因纪律 |
| 五、三段对照 | ASR 原文 / 后编辑 / 核验状态，改动段高亮，待核代位低置信 | §2 检出、§3.1 后编辑 |
| 六、管道收据 | 各段耗时如实登记 | 工程收据成法 |

后编辑跳为同一跳双出（§10.1 单推理双消费者）：纠正后原文与英译一次
推理产出（严格 JSON 双出，解不开则全文作后编辑、译文空，不编造）。
选注双闸（§9.2.1）：快闸＝音系词表命中（phonology.json，广韵代表字
数据集），慢闸＝8100 的 LLM 选注（⟦annotate⟧ 流程的批式替身）；
合流＝快闸命中且慢闸未否决才下发 layer=historical 选注帧，两闸都
未命中则不选注；慢闸缺席不阻快闸。

## 接入点清单（原型先行：替身 / 真源一一对应，接口就绪时只换生产者）

页面、frames 数据结构、四轨字幕、纠正面板、三段对照全部按契约开发
到位；未就绪的生产者用契约形状的 fixture 顶上，绝不留空接口：

| 接入点 | demo 替身 | 真源（就绪后接入） |
|---|---|---|
| 8405 帧流（契约 11.2 唯一南向入口） | 演示页直调 8403/8100 的管道自产 frames（demo 例外，生产惯例只调 8405） | 8405 帧流；页面零改接（数据层同契约 11.3 字段） |
| 8403 段级置信度（契约 11.3 一期埋点） | 帧的 `confidence` 字段 fixture（按核验状态映射：直通 0.97 / 通过 0.92 / 待核 0.35） | 8403 partial 帧 confidence 字段 |
| 8403 ASR 供给方（演示期） | 8407 侧车（与 8403 同形同模型，钉 GPU1；演示期 8403 被 8100 的 21GB 池挤在 GPU0 余量不足重载失败，8403 不重启不挪位） | 8403 生产侧车（GPU0 显存宽裕后改回） |
| 338 快闸（LOP3 零显存选注门） | 音系词表命中近似（phonology.json 字面命中） | 338 阶段③ LOP3 分类器（快判定层第二对口落点） |
| 慢闸 LLM 选注（⟦annotate⟧ 标记） | 8100 一次性 JSON 选注判定（批式替身） | 8405 在 delta 流中拦截 ⟦annotate⟧ 标记请求 |
| 8404 多语音色（§10.5 件 1） | 译文轨纯文本；帧的 `audio` 字段 fixture（null） | 8404 lang/voice 参数（多语音色/同说话人跨语保音色） |
| 提级提炼（会话表 → 词典，§3.3） | 提炼队列只读展示（fixture 两条：读音类通例 / 专名类个例） | 离线提炼步骤（会话结束后进队列分诊） |
| 义群断句（§10.3） | 译文按句读切分后按段序均摊（义群边界近似） | 334 断句器的义群提交边界（提交概率 ≥0.8） |

替身与契约字段一一对应：将来接入时改的是生产侧（谁发帧），消费侧
（页面怎么读）不动——这是验收标准的一部分。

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
# 管道（三个录音全跑；结果登记进 results/）。演示期 ASR 走 8407 侧车
#（GPU1；GPU0 余量紧时 8403 重载失败，8403 不重启不挪位），宽裕后
# 改回 --asr http://127.0.0.1:8403。
cd /mnt/data/services/dual3090-stack
/mnt/data/services/narrative-stack-voice/.venv/bin/python \
  voice-demo/pipeline.py --asr http://127.0.0.1:8407
# 或只跑念书课： --only guoyu-lesson22

# 演示页常跑服务（一条命令起，8406 占用则打印占用方，顺延自定；
# VOICE_DEMO_ASR 缺省 8407 侧车）
bash voice-demo/scripts/demo_start.sh    # 首次起服缺归档时自动补跑管道
bash voice-demo/scripts/demo_status.sh
bash voice-demo/scripts/demo_stop.sh
```

演示页：<http://192.168.1.100:8406>

端口与服务约定：8403/8404/8405 已占用（ASR/TTS/编排器），8300–8303
已占用（监控与 studio 页面组），本页取 8406；只调不重启，8403 的
GPU0 显存不另占。

## 页面读法

- 时间轴小格：绿＝核验通过或未改动，红＝verified=false 的帧（待核
  或核定在案未修）；点格跳播。
- 字幕窗口：播放联动，当前段高亮；四轨切换不重算（同源同轴）；
  历史层选注帧展示反切、韵书来源、拟音各家（scheme 标签并存）、
  出处与双闸结论。
- 会话纠正：登记后音标轨即时生效（查表顺序 会话表→全局→默认）；
  覆盖处标「会话覆盖」徽标。
- 三段对照：段行底色区分改动/待核；ASR 侧删除线红标＝原文被改处，
  后编辑侧绿标＝改后处；「近音度」小字为核验依据；核定表在案段
  标「核定表在案」徽标。
- 误纠案卡片：左＝后编辑误纠（崔颢句），右＝核定正解（李白
  「疑是地上霜」），近音依据与裁定人如实体登。

## GitHub 对标参照（实装前查证，2026-12-18）

| 借鉴位 | 参照仓 | 借了什么 |
|---|---|---|
| 字幕双轨与时间轴渲染 | [Mozilla/vtt.js](https://github.com/Mozilla/vtt.js)、[sampotts/plyr](https://github.com/sampotts/plyr) | WebVTT 载体与多轨切换惯例：管道双轨导出 .vtt（文字轨/音标轨），页面按时间轴逐段高亮、可下载；双轨同源同轴，切轨不重算（设计 §9.1 定名） |
| 对齐/逐词高亮 | [SYSTRAN/faster-whisper](https://github.com/SYSTRAN/faster-whisper)、[m-bain/whisperX](https://github.com/m-bain/whisperX) | 词级时间戳可视化的惯例（WordSegment 的 start/end 逐段渲染）；8403 即 faster-whisper 底座，部分结果帧按其分段口径对齐成段 |
| 纠错对照展示 | [shibing624/pycorrector](https://github.com/shibing624/pycorrector)（`examples/macbert/gradio_demo.py`） | 原文→改文对照布局：单屏并排输入文本与纠错输出、示例件常驻；本页放大为三段（原文/后编辑/核验），并加改动区间行内标记 |
| 历史层选注数据 | [shikeda/sbgy-data-tools](https://github.com/shikeda/sbgy-data-tools)（SGY_fanqie.csv，广韵 3874 小韵代表字） | phonology.json 的反切、韵目、小韵号、声母清浊、等第数据源（2026-12-18 查证）；拟音为各家通说骨架参考位，待中华音系项目核定 |

## 文件清单

```
voice-demo/
├── pipeline.py          管道：双出后编辑→回环核验→选注双闸→帧产物登记
├── server.py            演示页服务（8406，stdlib 零依赖；含会话表 11.4 端点）
├── registry.json        核定表（12-18 入册：静夜思误纠案 + 近音更正三例）
├── phonology.json       小音系词表（历史层选注查表源，广韵代表字数据集）
├── pages/index.html     演示页（四轨字幕 + 会话纠正 + 三段对照）
├── pages/assets/demo.css  页面样式（8301 studio 令牌体系子集）
├── results/             管道产物（JSON + WebVTT 四轨）
└── scripts/             demo_start / demo_stop / demo_status
```