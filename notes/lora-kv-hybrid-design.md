> **正典已迁至 narrativeos/narrative-stack**（`notes/lora-kv-hybrid-design.md`，2026-12-14 迁入，正文未动，仅顶部多一行来源脚注）。本文件自此留档不再演进；后续修订以 narrative-stack 侧为准（那边已按 KnowledgeUnit 命名抽象化，见其 ADR 0002）。

# LoRA + KV 混合的课程内容服务：设计、评估与两平台测试计划（2026-12-14）

**要解决的问题**（主人 12-14 的目标陈述，本文的设计权重以此为准，高于任务书原文）：
用一套服务形态支撑大规模图书的课程内容，**取代 RAG 这种复杂外挂**，在四个硬指标上同时成立：

| # | 硬指标 | 判定口径（本文全部测量窗都对着它写门槛） |
|---|---|---|
| G1 | 高溯源引用 | 答案能指回书里原文，引用可 1:1 对账到**入库的块 ID**（不是文本片段的模糊匹配） |
| G2 | 大规模（几百本书）的效率 | 几百本书共存时，单请求的**成本**（prompt token 数 + 墙钟秒）不随库规模线性增长 |
| G3 | 跨书风格切换 | 同一门课/同一引擎能在不同图书的写法之间切换，切换有 measurable 的时延 |
| G4 | 不串味 | 书与书之间不互相污染：答 A 书的问题时不引入 B 书的措辞与事实 |

**两个设计侧重**（主人指定，写进正文）：

* **A. 每查询取块是主形态**：路由/索引挑出 2–4 个相关块，引擎换入这些块的 KV 原文，引用 1:1 落到块 ID。
  整书注入只是它的一个配置（块集合 = 全书），不是唯一形态。于是每查询 prompt 成本从 256k 量级降到 8–32k 量级——
  溯源（G1）和效率（G2）双赢，这才是"取代 RAG 外挂"的落点。
* **B. 不串味的机制保证**：请求把 **adapter 集合 + 块集合**一起钉死，路由器不许混入别的书的块。
  风格切换（G3）：书文本已在上下文里时，in-context 模仿本来就是零成本的——**LoRA 的必要性收缩到两处**：
  穷硬件部署（3090 这类 24 GB 卡，256k 装不下）和持久教学法（跨会话稳定的课程语气/知识）。

**LoRA + KV 是假设，不是结论。** §9 逐机制 × 逐目标打分，§10 枚举"扩展图书知识"的全部候选方法与取舍理由，
**§8 是资产分层原则**：贵资产放模型无关层，派生物（KV / LoRA）允许模型特定但**重建成本必须低**——
这一节决定了"哪些东西值得做成永久资产"，也决定了 §12 迁回清单里哪几条可以 lazy。

---

## 0. 结论摘要

| 问题 | 结论 | 依据 |
|---|---|---|
| 版本钉子 | **两平台都钉 vLLM 0.32.0**：100 用上游 `vllm-0.32.0-cp38-abi3-manylinux_2_28_x86_64.whl`（311 MiB）装进**新 venv**；120 保持 `0.32.0+rocm723` 固定轮子 + `r9700_vllm 0.3.8` 插件不动 | 100 现装的 0.28.0 注册表里**没有任何 qwen4 条目**（`registry.py` 只到 `Qwen3_5MoeForConditionalGeneration`），课程目标基座 Qwen4-35B-A3B 在 0.28 上跑不起来；0.32 两平台都在（120 轮子注册 `Qwen4ExpForConditionalGeneration`） |
| 为什么不留在 0.28 | 0.28 的 connector 面反而更全（16 个注册连接器），但模型面缺 Qwen4——**缺的是模型不是连接器**，所以升 0.32 而不是降 | §7.1 勘察 |
| 为什么不升 0.33/0.35 | 120 的约定是**固定轮子 0.32**；往 0.33/0.35 走要在 120 重做插件镜像与五处内核修复（`notes/vllm-0.32.md`），迁回成本不对称 | r9700-stack 只读参考 |
| KV connector | **自研 `BookKVConnector`（引擎内，`KVConnectorBase_V1`）**做块级 save/load + 内容寻址落 NVMe + 主机 RAM 热层；引擎原生 `OffloadingConnector`/`SimpleCPUOffloadConnector` 只当 RAM 层的参照实现；LMCache 作为**备选**层级管理器 | 两平台的 0.32 轮子 connector 模块目录同形（§7.2）；元数据（book_id / 块范围 / 引擎形状哈希 / adapter 集合哈希）本来就必须自己写，LMCache 的本地磁盘格式不与我们的索引共用 |
| LoRA 热挂 API | **两平台同形**：`POST /v1/load_lora_adapter` / `/v1/unload_lora_adapter`，env 闸 `VLLM_ALLOW_RUNTIME_LORA_UPDATING`，`--enable-lora/--max-loras/--max-lora-rank/--max-cpu-loras/--fully-sharded-loras` 五个旋钮 0.28/0.32 都在 | 100 的 0.28 venv 实测 `engine/arg_utils.py` 字段齐全、`entrypoints/serve/lora/api_router.py` 存在；120 侧 §2 已 6/6 热挂 ladder 落地 |
| 块尺寸 | **8064 token 而不是 8192**：vLLM 在混合注意力模型上把块大小推导成 "attention page ≥ mamba page"，120 实测 bf16 → 448 token/块、fp8 → 896 token/块；`8064 = 448×18 = 896×9` 对两种 KV dtype 都整除，`8192` 对 448 不整除 | 120 实测口径（`notes/context-256k.md`、`notes/kv-fp8-qsa.md`）；100 侧 W1 已测：8B 稠密引擎 block_size=16（`8064/16=504` 整除；448/16=28、896/16=56 同整除），35B 混合推导待 W4 | 
| 资产分层 | **规范层**（清洗后原文 / 8064 分块与块 ID / 路由索引）模型无关，换模型零成本存活；**派生层**（书 KV / 课程 LoRA）允许模型特定，重建成本 = 秒级 × 书数 + 851.5 s × 课程数；**配置层**（量化旋钮 / 256k 形状 / connector 配置）不产资产。**唯一阻塞重建上线的项是 4-bit 权重包** | §8 |
| 100 现在的显存 | 两张 3090 基本空着：GPU0 506 MiB used / 23,669 free，GPU1 采样 4 次在 16–9,344 MiB 之间波动（on-demand 服务 + ComfyUI 空闲看门狗）；**Haru 声明 `policy=always` / 43 GiB 跨两卡，但 `/api/status` 读 `installed=false, active=false`——现在没跑** | §7.1 勘察，四次采样 |
| 第一个测量窗 | **W1**（单卡 8B 引擎 + 8064-token 块的 dump/load 环），前置条件是 GPU1 空闲 ≥ 20 GiB 且 jev-train 夜间窗口 01:00–08:00 之外 | §11 |

---

## 1. 测量口径（写死，本文所有数字对着这一节读）

仓内惯例沿用 `tasks/plan.md`：数字从日志/命令读出来，不从散文引出来。

* **墙钟**：`date +%s.%N` 前后夹逼，差值即秒；TTFT 以服务端 `usage` 与客户端墙钟双记，取客户端。
* **显存**：`nvidia-smi --query-gpu=index,memory.used,memory.free,utilization.gpu --format=csv,noheader`；
  每次开卡前后各采一次，窗口收据两行都留。
* **KV 单价**：由 `config.json` 的层数/KV 头数/head_dim 算出来（§4.4），**不引别人笔记里的数**。
  120 的 10.0 KiB/token 与本文 §4.4 的 10,240 B/token 是同一算术，不是巧合。
* **块大小**：以引擎启动日志自己打印的 attention block size / `mamba_block_size` 为准，不从文档取。
* **UNMEASURED 的定义**：写进本文但**没在这两台上跑过命令**的数，一律标 `UNMEASURED`，并写明它属于哪个窗口。
  标了 UNMEASURED 的数不得进 `stack.toml`、不得进 `serve/native.sh` 的默认值——那是 120 侧的仓规，这边照搬。
* **占用现状快照时间**：2026-12-14 09:53–10:05 (+0800)，只读，未重启任何进程，未驱逐任何东西。

---

## 2. 已定架构（主人拍板，本文按这个写）

* **书级内容走 KV 存储**：书按块 prefill 一次，KV 块 dump 到本机 NVMe；换入分层 NVMe → 主机 RAM（热书层）→ 显存。
  目标换入秒级。
* **课程级 LoRA**：一门课一个 adapter（r=32 量级，73 MiB 权重、~1.25 GiB 设备/卡），钉在引擎槽位上。
  换 adapter 则书 KV 作废 → **一引擎一课程槽**，课程边界热挂切换。
* **跨书检索走 RAG 补充**（不是主形态）；学生个性化用多 adapter 叠加（punica）。

本文把这三条落成可执行的数据模型、加载路径与槽位模型（§4–§6），再验它跨不跨得了两个平台（§7）。

---

## 3. 100 的占用现状（勘察事实，只读）

`ssh jiulu@192.168.1.100`（dev Mac 的 `~/.ssh/id_ed25519` 能开，账号 `jiulu`，hostname `jiulu-GPU`）。

### 3.1 机器

| 项 | 读数 | 命令 |
|---|---|---|
| 内核 / 发行版 | Ubuntu 24.04，`6.17.0-40-generic` | `uname -a` |
| CPU | i9-13900K，`nproc` = 32，**单 NUMA 节点** | `lscpu` |
| 内存 | 125 GiB 总，`available` 113–117 GiB（四次采样），swap 7 GiB 已用 5–7 | `free -g` |
| 存储 | `nvme0n1` 7.3T → `/mnt/data`（48% 用，**3.7T 空闲**）；`nvme1n1` 937G → `/`（678G 空闲） | `lsblk`/`df -h` |
| 驱动 | `NVIDIA-SMI 615.71.09`，CUDA UMD 13.4；系统 `nvcc` 12.0 | `nvidia-smi`/`nvcc -V` |
| 卡 | 2× RTX 3090，各 24,576 MiB | `nvidia-smi` |

### 3.2 显存采样（四次，同一个上午）

| 时刻 | GPU0 used / free | GPU1 used / free | 备注 |
|---|---|---|---|
| 09:53:09 | 506 / 23,669 MiB | 9,344 / 14,834 MiB | 首采，GPU1 上有一批 ComfyUI 权重 |
| 09:55 左右 | 506 / 23,669 MiB | **16** / 24,560 MiB | 看门狗把它清到地板 |
| 10:0x | 506 / 23,669 MiB | 4,924 / 19,254 MiB | on-demand 服务回涨 |

**结论：GPU0 稳态只被 ComfyUI 的空闲占着 256 MiB + 桌面 185 MiB；GPU1 在 0–9.3 GiB 之间摆动。**
两卡合计有 20 GiB 以上的窗口是随时可开的，但**"随时"不等于"随时都够 20 GiB"**——测量窗的前置条件写进 §11。

### 3.3 在跑的东西（一个都没动）

| 进程 | 端口/卡 | 事实 |
|---|---|---|
| `stackctl.cli gate` (pid 2625829) | — | 4 天 10 小时，忙探针 10 s 轮询 |
| `stackctl.cli serve` (pid 3784704) | :8080 | 2 天 17 小时，监控页 + `/v1/jobs` 网关同端口 |
| ComfyUI (pid 3971773) | :8188，GPU0 | 16 小时，256 MiB 常驻（声明 18 GiB，`/api/status` 自报 `vram_warn: over-declared`） |
| `comfy_idle_watchdog.py` | GPU1，`--floor-mib 1500` | 9 天 20 小时，空闲即让出显存 |
| MinerU on-demand | GPU1，声明 10 GiB | `installed=true, active=true`，`min_free_gib=10` |
| postgres | 127.0.0.1:5432 | 本地，密码认证（`pgvector` 是否可用 **UNMEASURED**） |

**Haru**（`policy=always`，声明 43 GiB 跨 0,1 两卡）：`/api/status` 读 `installed=false, active=false`，
`uptime_seconds` 是服务条目自己的计数而不是进程时长——**这台机器现在没有 Haru 在跑**。
这是本次勘察最值钱的一条：任何"两卡都被占"的假设此刻都不成立，而 Haru 一旦被拉起来就是跨两卡 43 GiB，
测量窗必须把它当可驱逐对象写进前置条件（网关本来就干这个）。

**jev-train（教育线训练）**：`policy=on-demand`，`windows=["01:00-08:00"]`，`gpus="0,1"`，`vram_gib=12`。
白天这条轨道是纯预约；夜里它要卡。**所以测量窗一律排在 08:00 之后**（§11 的前置条件）。

### 3.4 vLLM 安装形态

| 位置 | 版本 | 事实 |
|---|---|---|
| `/mnt/data/services/narrative-operator-MinerU/.venv` | **vllm 0.28.0**，torch 2.13.0+cu130，triton 3.7.1，`compressed_tensors 0.17.0`，`flashinfer_python 0.6.16.post3`，Python 3.12.7 | 全机唯一的 vLLM，MinerU 解析服务在用 |
| `/mnt/data/services/dual3090-stack/.venv` | 无 vllm（只有 `stackctl 0.1.0` editable + pip 24.0） | 仓自己的 venv，零运行时依赖是设计目标（`pyproject.toml`） |
| PyPI 可达性 | 经 `192.168.1.200:16236` 代理，`https://pypi.org/pypi/vllm/json` → HTTP 200 | 0.3x 系列在 PyPI 上有 `0.30.0 / 0.31.0 / 0.32.0 / 0.33.0 / 0.34.0 / 0.35.0` |

**0.32.0 的依赖面与 100 现有栈高度重合**（`pypi.org/pypi/vllm/0.32.0/json` 的 `requires_dist`）：
`torch==2.13.0`（已有）、`torchvision==0.28.0`（已有）、`torchaudio==2.11.0`（已有）、
`compressed-tensors==0.17.0`（已有）、`triton` 系（已有 3.7.1）、`requires_python <3.15,>=3.11`（已有 3.12）。
**需要动的只有两项**：`flashinfer-python 0.6.16.post3 → 0.7.0.post1`、`transformers <5.20.0,>=5.16.1`。
所以 0.32 装进**新 venv**（不碰 MinerU 的 0.28）是低风险动作，见 W0。

---

## 4. 数据模型与管线

### 4.1 管线（书 → 可引用的块）

```
书 (epub/pdf/txt)
  └─ 清洗：MinerU 解析成 markdown（100 上已有 on-demand 服务，GPU1 / 10 GiB）
       └─ 切分：按章节边界 + 8064 token 上限成块；块边界优先落在段落边界
            └─ 元数据：book_id / chunk_index / 块覆盖的 token 区间 / 章节标题 / 原文字符偏移
                 └─ prefill：以"书前缀 + 块"为单位喂引擎（KV role = kv_both）
                      └─ dump：connector 把每个块的 KV 页写成内容寻址文件（NVMe）
                           └─ 索引：块 → 文件 digest + 倒排/向量索引（路由用）
```

**清洗与切分的现成件**：`/mnt/data/github/knlora-exp/build_corpus.py` 已经是"讲稿 → QA/摘要/改写语料"的
纯标准库实现（`cjk_len` 的中文 token 估算口径：中文 ~1 token/字，混排补 1.2 字/token）；
`courses.json` 是十门课的 `doc → 原料仓` 清单。本管线**复用它的 token 估算与 courses 清单**，
不新造一套语料约定。

### 4.2 分块尺寸：8064，不是 8192

任务书写的是"8k token 分块（对齐 vLLM block）"。落地时这条要收紧，原因是 120 侧已测的块大小推导：

* Qwen4-35B-A3B / Flash-Next 这类**混合注意力**模型（`full_attention_interval=4`，其余是 GDN 线性注意力层），
  vLLM 把 attention block size 推到 "attention page ≥ mamba page" 为止：
  120 实测 **bf16 KV → 448 token/块**，**fp8 KV → 896 token/块**（`notes/context-256k.md` 记 448/416，
  `notes/kv-fp8-qsa.md` 记 fp8 时 896），而且块大小还随并发变（NSEQ=4 时读到 416）。
* `8192 / 448 = 18.29`（不整除，尾块残缺）；`8192 / 896 = 9.14`（同样不整除）。
* **`8064 = 448 × 18 = 896 × 9`**：对 bf16 与 fp8 两种推导值都整除，且与 8k 只差 1.6%。

所以：**块 token 数默认 8064**，且**块元数据必须记引擎的 `block_size`**——换平台/换 KV dtype/换并发档
都可能改推导值，元数据里没有它，跨块的 prefix 组装就是静默错位。
100 侧的实际推导值 **W1 已测（8B）**：引擎逐层 KV 形状 `[1532, 8, 16, 256]`（LBNHC）→ block_size=16；
`8064 = 504×16` 整除，`448 = 28×16`、`896 = 56×16` 同样整除——120 的两个推导值在 3090 的块页推导上不冲突。
**35B 混合注意力的 448/896 推导在 100 上仍是 UNMEASURED**（8B 是全注意力稠密模型，推不出混合模型的页），归 W4。

### 4.3 KV 块格式（内容寻址）

一块 = 一个目录/一组文件，键是**块哈希**，不是 book_id：

```
<kvs>/blocks/<v>/<shape-hash>/<block-hash>/
    meta.json          # 见下
    attn-<layer-group>.bin   # 全注意力层的 K/V 页（布局 = 引擎自己的 paged 布局，按页原样拷）
    state-<layer>.bin        # 线性注意力（GDN）层的递归状态快照，见 §4.5
    index.json         # 页偏移、页大小、dtype、层组
```

`meta.json` 的字段（**换入时要全部核对，任一不符即拒**）：

| 字段 | 为什么必须有 |
|---|---|
| `book_id`, `chunk_index`, `token_span` | 溯源：引用 1:1 对账到块（G1） |
| `block_size` | §4.2；prefix 组装要求块尺寸一致 |
| `engine_shape_hash` | 模型 + 层数 + KV 头数 + head_dim + KV dtype + TP 度的哈希。**跨平台不等的正是这一项**（§7.4），所以两平台各存一份，不共享 |
| `adapter_set_hash` | 该块 prefill 时钉死的 adapter 集合（§6.3）。空集也有哈希——"没挂 adapter"是一种事实 |
| `kv_dtype`, `tp_degree`, `rank`, `world_size` | 页布局的可搬运性判据 |
| `vllm_version` | 0.28 与 0.32 的页布局若有差异，这一项负责让错位变成拒载而不是错算 |
| `char_span`, `section` | 溯源到原文字符偏移（G1 的"指回原文"） |
| `created_at`, `producer` | 审计链，沿用仓内 job 记录的习惯 |

**内容寻址的理由**：同一本书会被不同课程、不同 adapter 集合、不同 KV dtype 各 prefill 一次。
以 `shape-hash + block-hash` 为键，去重是免费的，"哪一份是哪一份"是元数据的事而不是目录结构的事。
120 侧已经有同形状的先行件：`serve/lib/lora-store.py` 对 **解包后的 (路径, 字节) 排序集合**取 sha256，
名字是指向 `$LORA_DIR/.store/<sha256>/` 的符号链接——**adapter 侧沿用这个约定，KV 侧照抄它的键法**。

### 4.4 单价算术（写死）

从 `config.json` 算，两平台同一个 checkpoint：

| 模型 | 层数 | 全注意力层 | KV 头 | head_dim | 单价 @fp8 | 单价 @bf16 |
|---|---|---|---|---|---|---|
| **Qwen4-35B-A3B**（课程目标基座） | 40 | **10**（`full_attention_interval=4`） | 2 | 256 | 10×2×256×2×1 = **10,240 B/token = 10.0 KiB** | **20,480 B/token = 20.0 KiB** |
| Qwen3-8B（100 上的参照件） | 36 | **36**（全注意力，稠密） | 8 | 128 | 73,728 B/token = 72.0 KiB | **147,456 B/token = 144.0 KiB** |

**这是本文最容易被忽略的一条平台差异**：课程目标模型是 10 层注意力的混合模型，**8 千 token 的块只有 8064 × 10,240 = 78.8 MiB（fp8）**；
而 8B 参照件是 36 层全注意力，同样的块是 8064 × 147,456 = **1.13 GiB**，14 倍。
主人给的"1GB 书 KV 实测 0.1–0.3 s"这个口径，量级上对的是 8B 参照件那一侧（1.13 GiB 从 NVMe 换入 @ ~4–5 GB/s ≈ 0.23 s），
**不是** 35B 那一侧。W1 用 8B 验换入延迟，W4 才在 35B 上验容量——两件事不要混在一个窗里。

### 4.5 混合注意力的那 30 层：块边界要存状态快照

GDN 线性注意力层的**状态是 per-sequence 而不是 per-token**（120 实测口径：36 层 × 458,752 B = **16.5 MB 一请求**，
`notes/context-256k.md`；Qwen4-35B-A3B 是 30 层线性层，同量级，**UNMEASURED**）。后果有两条，都必须写进设计：

1. 一个"书前缀"的线性层状态，是**位置相关**的递归量——恢复书中段的 prefix，必须连**该块边界处的状态快照**一起恢复。
   所以 `state-<layer>.bin` 是块格式的一部分，不是可选项。
2. 成本：每块边界 ~30 × 0.45 MB ≈ 13.5 MB 状态 vs 78.8 MiB 注意力 KV（fp8）→ **约 17% 的额外写盘与换入量**。
   这笔账要进 §11 的换入延迟门槛（不能只算注意力 KV）。

### 4.6 索引（路由用）

按查询取块（侧重 A）要求一个"问题 → 2–4 个块"的检索器。选型原则沿用本仓哲学（声明 + 准入 + 零依赖）：

* **主选：进程内倒排 + 向量两路粗排**，落在 `/mnt/data` 上的自持文件，**不引新服务**。
  倒排走中文分词后的 BM25 类打分；向量走已有的 embedding 侧件（100 上 MinerU/Haru 一线已有向量与检索件）。
* **粗排之上挂层级摘要树**（§10 的候选 3）：书 → 章 → 节的摘要树做一级过滤，几百本书时才不至于把倒排查成全库扫描。
* **postgres/pgvector 是备选**：机器上已有 5432，但认证与扩展可用性 **UNMEASURED**（`psql` 要密码）。
  不为了这个功能新起一个数据库服务。

---

## 5. 加载 / 换入路径

### 5.1 一次请求的时序（侧重 A 的主形态）

```
请求 {course, question}
  ├─ 1 路由：课程槽定位（§6）→ 该槽的 adapter 集合哈希 A*
  ├─ 2 检索：索引在 A* 允许的块集合内取 2–4 块 → 块 ID 列表 + 原文偏移
  ├─ 3 换入：BookKVConnector 按块哈希拉 KV
  │      显存热块 → 直接命中；否则 主机 RAM 热书层 → 否则 NVMe → 读进 RAM → 拷进显存页
  ├─ 4 prefix 组装：按 token_span 顺序把块的页挂进该请求的 block table
  │      （块尺寸/shape-hash/adapter 集合哈希任一不符 → 现场重 prefill 该块，并写回执）
  └─ 5 decode：prompt = 课程系统提示 + 组装出来的块原文 + 问题
         回执带 chunk_ids → 引用 1:1 对账（G1）
```

**成本账（G2 的核心）**：2–4 块 × 8064 token = 16–32k token 的 prompt，对 120 生产那种 256k 单请求是
**8–16 倍的成本下降**；而且长 prefill 在 120 上是**串行**的瓶颈
（`notes/context-256k.md`：8×30k 的到达曲线是等差数列，步长正好一次 30k prefill，池子只用 11.7%），
把 prompt 压到 8–32k 等于把那条串行队列的步长也压掉。**这是 KV 分块相对 RAG 的真正价值：不是省显存，是省 prefill 排队。**

### 5.2 驱逐 / LRU

* **显存层**：引擎自己的 block pool 管，我们不接管。我们接管的是它上面那两层。
* **主机 RAM 热书层**：按 `book_id` 聚合整本或整课常驻，**按空闲定容**（100 上 113–117 GiB available，
  扣掉 Haru 常驻与 ComfyUI 的 19 GB 内存缓存后，热书层预算 40–60 GiB，**UNMEASURED**，W1 顺带量）。
  规则：LRU + **课程亲和**（当前槽位的书的块优先保活，别的书的块先走）。
* **NVMe 层**：不驱逐，只回收孤儿（没有任何 book/课程引用它的 digest），沿用 `lora-store.py` 的
  "孤儿是可数的事实，不自动删"的处理。
* **驱逐的可观测性**：换入命中/未命中、每层停留时长、驱逐计数，进 `/api/status` 的 cards 视图（沿用 T3 的每卡登记簿）。

### 5.3 课程切换时 KV 池的处置

课程槽切换（§6）= adapter 集合变了 → **旧槽的块 KV 全部作废**（不同 adapter 集合的 prefill 结果不可混用）。处置：

1. 不删盘上的块——它们仍然属于那门课，下次回到该槽位直接换入；
2. 立刻从**显存与 RAM 热层**踢出（腾容量给新槽），只留 NVMe；
3. 切换时序里，`/v1/unload_lora_adapter` 与新 adapter 的 `load` 之间**不排请求**（网关排队，切换是原子的）；
4. 切换耗时进收据：`切换秒 = unload + load + 新槽首块换入`。120 侧同类量测：热挂亚秒级（0.055 s TTFT 均值）、
   冷 adapter 首命中 1046 ms vs 热 121 ms。

---

## 6. 课程 LoRA 槽位模型

### 6.1 槽位数 = 引擎数（一引擎一课程槽）

* 依据：换 adapter 则书 KV 作废（§5.3），所以一个引擎在同一时刻只服务一门课。
* 100 上的槽位数：**2**（两卡两引擎）——但实际能不能起两个引擎要看显存：35B 的 4-bit 路径要 TP2 吃两卡（§7.4），
  于是 35B 形态下**槽位数 = 1**。8B 形态下槽位数 = 2。这个数由 W4 的结论定，不预设。
* 120 侧：生产 TP4 256k 已把 4 张卡占满（`Available KV cache memory` 到 -1.08 GiB 的边缘），
  LoRA 臂只能靠**停机窗口**跑（实测 392 / 605 / 615 / 672 s 四次），所以 120 的槽位数在测量意义上是 1。

### 6.2 adapter 交付格式（沿用 120 的 store 约定）

* 磁盘形状：`adapter_config.json` + `adapter_model.safetensors`（PEFT 存盘），
  120 已判定 0.28 期训出的 adapter 在 0.32 期引擎上**直接可载**（格式是 PEFT 的，PEFT 的存盘格式是稳定的那部分）。
* 存储：**内容寻址**——`$LORA_DIR/.store/<sha256>/`，名字是指向它的符号链接；
  digest 对**解包后的 (路径, 字节) 排序集合**取，所以"同一个 adapter 打包两次"是同一个 digest。
* 校验先于加载：`tools/lora_check.py` 同形检查（rank ≤ `--max-lora-rank`、target modules 在被服务的模型里存在、
  `base_model_name_or_path` 对得上），**通过才 load**。100 侧要把这套端点移植过来（§7.4 适配层 8）。
* 状态分离：stored ≠ loaded。上传端点的 200/422/502 三态（存下了且加载 / 存下了但检查没过 / 存下了但引擎没吃）
  照抄 120 的语义，回执落 `~/logs/lora-uploads.jsonl` 同形审计链。

### 6.3 请求侧钉死（G4 的机制保证）

一个请求的"身份"由三件东西同时确定，缺一条就是串味的来源：

| 钉死项 | 落点 | 失守时的表现 |
|---|---|---|
| adapter 集合哈希 | 请求的 `model` 字段（课程槽）+ 引擎的 `--max-loras` 槽位 | 多 adapter 叠加时把别的课的措辞带进来 |
| 块集合哈希 | 路由结果的 `chunk_ids`，换入时逐块核对 `adapter_set_hash` | 混入别的书的块 |
| 路由边界 | 检索器**只在该槽允许的书集合内**搜；跨槽检索必须显式声明（= 有意的多书场景） | 检索把邻近课程的书捞进来 |

**负向门**（120 已验证的写法，照搬）：`{"model": "<base>:<adapter>"}` 必须 **404**——它证明 adapter 是被
scope 住的而不是全局生效。W2 的门槛里保留这条。

### 6.4 三轴槽位模型：「怎么教」的载体是人不是课（主人 12-14 修订）

adapter 不按课程定义，按**老师**定义——一师一个，全课程槽位复用。槽位模型改为三轴：

| 轴 | 载体 | 频率 | 上场条件 |
|---|---|---|---|
| 1. 书内容 | 块 KV（每查询路由，§5） | 查询事件 | 永远 |
| 2. 课程知识/课程规矩 | **课程 adapter**（一课一个） | 排课事件 | **只在穷硬件（3090 类知识兜底）+ 课程特有规矩时上场**；120 上 256k 装得下知识走 KV，槽位可以不带课程 adapter |
| 3. 老师人设/教学法 | **老师 adapter**（一师一个） | 人事事件（极低频） | 该老师带课时 |

**与 §9.3 的减分不冲突**：9.3 否掉的是「两本书 = 两个 what 塞进同一 adapter」；老师+课程是两个轴
（how vs what）——老师 adapter 不带知识、不污染溯源（它改的是语气与讲法，不是事实）。
**复用账**：老师 adapter 一人一个、全槽位复用，符合 §8 规范层复用取向；课程 adapter 只在穷硬件路径上产。
**代价**：每引擎 1→2 adapter（老师 + 课程），设备 ~2.5 GiB/卡可预算；但 per-adapter 的 cudagraph 税翻倍
（每尺寸 +2.3 GB 主机，120 侧口径）——**W2 门槛新增测量点：2 adapter 钉位的 graph/host 账单**。
**热挂节奏分离**：老师=人事事件、课程=排课事件、书=查询事件——三类事件各自低频，互不触发对方的重挂。

### 6.5 第四层：节课作用域（命名块集合，路由层，不拆 KV 不加 adapter）

「某一节课的内容限定」定法为**路由层的命名块集合**：`{lesson_id, book_id, chunk_range[], 补充块[], version}`。
纯元数据——建节课零 GPU 成本、秒级、可版本化；改课纲 = 改块区间，不动引擎不动 KV。
请求组装：基础模型 + 老师 adapter + [课程 adapter] + 节课作用域钉死的块集合 + 学生问题；路由层按作用域过滤取块。

**两个否决理由**（写死，不重开）：

1. **不按节课拆/切 KV**——块粒度（8064）为换入效率定，节课天然是连续块区间，区间过滤零成本；
   按课重切 = 重 dump + 缓存被课表绑死（改课纲就得重 prefill）。
2. **不用节课级 adapter**——课程数×节数爆炸、每改课纲重训 851 s、书文本进权重溯源打折；
   adapter 只留给低频稳定层（老师/课程，§6.4）。

**两个边界**：跨书节课 = 有意的块并集（课纲行为，非串味；串味防的是路由**意外**混块，§6.3）；
讲义等补充材料进补充块列表走同一 KV 通道。

### 6.6 课=游标：槽位模型的表述框架（主人 12-14 追加）

块库 = **不可变、内容寻址的存储**（§4.3 已定）；节课作用域、课程块集合、书选择集全是**路由层上的游标**
（区间 + 补充块 + 版本）——改课 = 建/改/删游标，零拷贝零 GPU；驱逐 = LRU 按**游标引用计数**（§5.2 的课程亲和
即游标引用的特例）；派生层（书 KV、adapter）遵守同一纪律：**重建不改库**。

**切换频率阶梯**（每层变更成本压到对应量级）：

| 层 | 对象 | 切换事件 | 变更成本 |
|---|---|---|---|
| 书内容 | 块 KV | 查询事件（高频） | 换入 0.15–0.27 s/块（W1 实测） |
| 节课 | 作用域游标 | 排课事件 | 改元数据，秒级，零 GPU |
| 课程 | 课程 adapter | 排课事件 | 热挂亚秒级（120 口径）/ 重训 851 s |
| 老师 | 老师 adapter | 人事事件（极低频） | 同上，但一师全槽位复用 |

---

## 7. 跨平台引擎方案

### 7.1 版本钉子：0.32.0，两平台

**决策依据（全部读命令得到，不是推断）**：

| 事实 | 证据 | 结论 |
|---|---|---|
| 100 的 0.28 注册表里**没有 qwen4** | `grep -rn "qwen4" .../vllm/model_executor/models/registry.py` 在 0.28 venv 里**零命中**；命中的是 `Qwen3NextForCausalLM / Qwen3MoeForCausalLM / Qwen3_5MoeForConditionalGeneration` | 0.28 服务不了课程目标基座 |
| 120 的 0.32 轮子**有** | 同一 grep 命中 `Qwen4ExpForCausalLM / Qwen4ExpForConditionalGeneration / Qwen4ExpMTP` → `vllm.models.qwen4_exp` | 0.32 是课程基座能跑的最低公共版本 |
| 0.32 在 PyPI 上有 CUDA wheel | `vllm-0.32.0-cp38-abi3-manylinux_2_28_x86_64.whl`，311 MiB | 100 装上游轮子，不用自 build |
| 0.32 的依赖与 100 现有栈重合 | torch/torchvision/torchaudio/compressed-tensors 版本**逐字相同**；只差 flashinfer 与 transformers 两项 | 新 venv 装 0.32 是低风险动作（W0） |
| 120 的 0.32 是**固定轮子** | `~/venv-r9700` = vllm 0.32.0+rocm723 + `r9700_vllm 0.3.8` editable 插件；升 0.33/0.35 要重做插件镜像与五处内核修复 | 不往 0.33/0.35 走，迁回成本对称 |

**钉子的写法**：`vllm==0.32.0`（CUDA 侧）与 `vllm 0.32.0+rocm723`（ROCm 侧，120 现成）为**同一个版本钉子**；
插件 `r9700_vllm 0.3.8` 只在 120 存在，是平台适配层的一部分而不是版本差异。
两平台的**版本能力探测**（W0）以同一份脚本跑，输出一份两行对照表进收据。

### 7.2 KV connector 选型

**0.28（100 现装）的注册表实测 16 个连接器**：
`DecodeBenchConnector, ExampleConnector, ExampleHiddenStatesConnector, FlexKVConnectorV1, HF3FSKVConnector,
LMCacheConnectorV1, LMCacheMPConnector, MoRIIOConnector, MooncakeConnector, MooncakeStoreConnector,
MultiConnector, NixlConnector, NixlPullConnector, NixlPushConnector, OffloadingConnector, SimpleCPUOffloadConnector`。

**120 的 0.32 轮子的 connector 模块目录**（`.../kv_connector/v1/`，只读 ls）：
`base.py, decode_bench_connector.py, example_*.py, flexkv_connector.py, hf3fs/, hisparse/, lmcache_connector.py,
lmcache_integration/, lmcache_mp_connector.py, metrics.py, mooncake/, moriio/, multi_connector.py, nixl/,
offloading/, offloading_connector.py, simple_cpu_offload_connector.py, ssm_conv_transfer_utils.py`
——**同形**，多出 `hisparse/`，少了两个 example 的差别。所以 connector 面不构成跨平台障碍。

**选型**：

| 方案 | 判定 | 理由 |
|---|---|---|
| **自研 `BookKVConnector`（主）** | **采用** | ① 元数据（book_id / 块范围 / shape-hash / adapter 集合哈希）本来就必须我们自己写；② 两平台都在 `KVConnectorBase_V1` 上，API 同形；③ 内容寻址 + 跨重启持久 + 与路由索引共用 digest，这三件 LMCache 的本地磁盘后端不给我们 |
| 引擎原生 `OffloadingConnector` / `SimpleCPUOffloadConnector` | **参照实现** | `--kv-offloading-backend native` + `--kv-offloading-size <GiB>` 是现成的 RAM 层；用它校对我们的 RAM 层数字（换入延迟的对照组） |
| LMCache（`kv_offloading_backend=lmcache` → `LMCacheMPConnector`） | **备选** | 层级管理成熟（CPU/磁盘/远端），但 100 上 `lmcache` 包**没装**（`ModuleNotFoundError` 实测），且它的块格式不与我们的索引共用；只有当自研 connector 的换入延迟打不过它时才引入 |
| FlexKV / Mooncake / Nixl | **不采用** | FlexKV 要 `git clone && bash build.sh`（CPU/SSD/远端多级，能力对口但引入外部构建）；Mooncake/Nixl 面向跨机 disaggregation，我们两平台各自是单机 |

**connector 的接线**（两平台同一套旋钮，值不同）：

```
--kv-transfer-config '{"kv_connector":"BookKVConnector","kv_role":"kv_both",
                      "kv_connector_extra_config":{"root":"/mnt/data/kvs","ram_gib":<N>}}'
# 对照组（RAM 层）：--kv-offloading-size <N> [--kv-offloading-backend native|lmcache]
```

### 7.3 LoRA 热挂 API：两平台同形（已验）

| 面 | 0.28（100 实测） | 0.32（120 实测） | 同形？ |
|---|---|---|---|
| 路由 | `entrypoints/serve/lora/api_router.py` 的 `/v1/load_lora_adapter`、`/v1/unload_lora_adapter` | 同一文件同一路由（env 闸在第 30 行） | **是** |
| env 闸 | `envs.py` 的 `VLLM_ALLOW_RUNTIME_LORA_UPDATING`（默认 0），**必须在 serve 子进程的环境里** | 同上，`serve/native.sh` 与 `serve/serve.sh` 自己 export | **是** |
| 旋钮 | `enable_lora / max_loras / max_lora_rank / max_cpu_loras / fully_sharded_loras / lora_dtype / lora_target_modules / specialize_active_lora` 全在 `EngineArgs` 字段里 | 同一组 + 120 的 `LORASHARD` 封装 | **是** |
| 请求约定 | `"model": "<lora_name>"` 应答；`"base:<name>"` **404** | 同（120 侧 `notes/lora-injection.md` §11 的 `scoped` 门逐 book 验过） | **是** |
| 成功响应 | 200 + **纯文本** body（不是 JSON） | 同 | **是** |
| 多 adapter 叠加 | `vllm.lora.punica_wrapper` 可 import（`PunicaWrapperBase` 等） | 同 | **是** |

**所以适配层不需要碰 LoRA API。** 要碰的是它的**交付通道**：120 有 `POST /api/lora/upload` + 内容寻址 store +
`tools/lora_check.py` 前置检查；100 现在没有（它只有 stackctl 的 `/v1/jobs` 网关）。移植清单见 §7.4-8。

### 7.4 横跨不了的部件：平台适配层清单

| # | 部件 | 120（ROCm / gfx1201） | 100（CUDA / 3090） | 适配动作 |
|---|---|---|---|---|
| 1 | 权重包与量化 | fp8 block-quant 组合目录（`quant_method=fp8`, `weight_block_size=[128,128]`, `modules_to_not_convert` 一长串），TP4 生产 7.85 GiB/rank | 只有 **bf16 原始包**：Qwen4-35B-A3B 105.84 GiB；`Qwen4-35B-A3B-uncensored` 11.6 GB / 36 张量（**待认领**）；Qwen3.5-35B-A3B 67 GiB | 100 要在 CUDA 侧产 4-bit 包（TP2）或从 120 移 fp8 包（31.4 GiB → TP2 每卡 15.7 GiB，也放得下）。**W4** |
| 2 | 模型注册名 | 发布的 config 写 `qwen4_moe / Qwen4MoeForConditionalGeneration`，靠 `tools/qwen4moe-shim.py` 组合目录改声明为 `Qwen4ExpForConditionalGeneration / qwen4_exp` | 0.32 上游是否自带 `qwen4_moe`：**UNMEASURED**（W0 读注册表即知） | 若 0.32 CUDA 也不认 `qwen4_moe`，100 侧照抄 shim（一个组合目录 + 一份 config 覆盖） |
| 3 | 量化内核 | libr9k：MXFP4 experts / Triton fp8 MoE 后端；`R9700Mxfp4Experts` 自定义类 | flashinfer 0.7.0.post1 + cutlass-dsl[cu13] | 无代码共享；只有**能力表**要各测各的（见 4） |
| 4 | LoRA × MoE 互斥 | 实测 fail-closed：`R9700Mxfp4Experts` 无 `LoRAExpertsMixin` → `ValueError: ... kernel does not support LoRA`；把 experts 退回 fp8 则 28.3 GiB/rank，**任何 TP 都不够**（KV 池 -1.08 GiB） | CUDA 侧走 `TritonExperts` 等价路径，**预期无此互斥**（**UNMEASURED**，W2 门） | 100 的 LoRA 成本可能比 120 低得多；这条差异是"先在 100 适配"的最大价值所在 |
| 5 | KV dtype 白名单 | AMD QSA 后端只白名单 `auto/bf16`，fp8 需 `R9K_QSA_KVF8` 补丁；模型 QAT 过 NVFP4 KV | 上游 `models/qwen4_exp/nvidia/qsa.py` **已读 fp8**（120 笔记明写"我们在填上游特性的 AMD 那一半"） | 100 上 fp8 KV 直接可用 → 单价减半、块 896 token；120 上要补丁 |
| 6 | 块大小推导 | 448（bf16）/ 416（NSEQ=4）/ 896（fp8），随并发变 | 同推导规则但参数不同：**UNMEASURED** | 块元数据带 `block_size`（§4.2）；跨平台**不共享 KV 块**，各存一份，`engine_shape_hash` 负责区分 |
| 7 | TP / 放置 | 4 卡 TP4 生产；`serve/native.sh` 的 TP/UTIL/CTX 旋钮；无 stackctl | 2 卡；`stackctl` 的 `gpus="auto"` 自动放置 + `CUDA_VISIBLE_DEVICES` 经 systemd drop-in 注入（T5 已落地） | 放置声明两平台各写各的；**准入语义**统一走 `min_free_gib` 单卡口径 |
| 8 | adapter 交付通道 | `POST /api/lora/upload`（门 :8080 → pages 侧车 :8181）+ `.store/<sha256>` + `tools/lora_check.py` + 上传台账 | 无 | 移植到 100：作为 stackctl 侧的一个端点或轻侧车，语义照抄 200/422/502/413/400 五态与台账 |
| 9 | 调度/槽位 | gateway 投作业 + 全天 on-demand 槽（生产停机窗口计时） | stackctl：`[service]` 声明 + 网关 + 预约窗口（`windows`） | 课程槽在 100 声明成 `policy=on-demand` + `vram_gib` 服务；在 120 声明成全天 on-demand 槽（§2 的槽形） |

### 7.5 两平台差异表（一行一条，供迁回时逐条核）

| 维度 | 100（dual3090 / CUDA） | 120（r9700-stack / ROCm gfx1201） | 迁回时怎么处理 |
|---|---|---|---|
| vLLM | 0.32.0 上游 wheel（新 venv） | 0.32.0+rocm723 固定轮子 + r9700_vllm 0.3.8 | 同版本钉子，插件只在 120 |
| 卡 | 2 × 24 GB | 4 × 31.86 GiB | 槽位数不同（§6.1） |
| 权重 | 4-bit（W4 产）或 bf16 原始 105.84 GiB | fp8 block-quant，7.85 GiB/rank | 各自一份，`engine_shape_hash` 隔离 |
| KV 单价（35B） | 10.0 KiB/token（fp8 可用） | 10.0 KiB/token（需补丁） | 数值相同，可用性不同 |
| 块大小 | 待测（推导规则同） | 448 / 416 / 896 实测 | 元数据带 `block_size`，KV 不跨平台搬 |
| 停机成本 | 无（两卡常空，Haru 可驱逐） | 每窗 392–672 s 停生产 | 100 先测，把参数试错成本留在便宜的一侧 |
| 门/网关 | stackctl serve :8080 | gateway :8080（生产）+ engine :8180 | 端点语义统一，实现各写 |

---

## 8. 资产分层与模型迁移（规范层 / 派生层 / 配置层）

**原则（主人 12-14 追加）**：针对 Qwen4-35B-A3B 定制一套优化**可接受**，但能做成模型无关更好——
一次产出的 LoRA 与 KV 在模型不发生较大改变时可复用。**要权衡，不是一刀切**：
**贵资产放模型无关层，派生物允许模型特定，但重建成本必须低。**

"重建成本低"的判据写死成一句话：**派生物的完全重建成本 < 用户可感的一次课程切换延迟**，就不必做成模型无关。
按这条判据，书 KV 满足（秒级），课程 LoRA 处在边界（15 分钟级），4-bit 权重包不满足（要产包 + 质量窗）。

### 8.1 三层资产

| 层 | 内容 | 绑什么 | 换模型 / 换平台时 |
|---|---|---|---|
| **规范层**（模型无关，永久资产） | 清洗后的书原文（MinerU markdown + 字符偏移）、**8064-token 分块与块 ID**、块覆盖的 token 区间与章节归属、路由索引（倒排 + 向量）、层级摘要树 | 只绑 tokenizer 与清洗管线；**不含任何模型/平台信息** | **零成本存活** |
| **派生层**（模型特定，按需重建） | 书 KV 块、课程 LoRA adapter | 见 §8.2 逐项 | 按重建成本表重建（§8.3） |
| **配置层**（平台特定，不产资产） | 量化旋钮、TP / UTIL / CTX / CGSIZES 形状、connector 配置、KV dtype、槽位数、放置声明 | 绑平台的内核能力与卡数 | **重写不丢东西**（它本来就不是资产） |

**规范层里唯一允许出现模型信息的地方**是派生层块元数据里的 `engine_shape_hash` **输入清单**
（记在 `meta.json`，不记在块内容里）。理由：规范层一旦混进模型信息，"换模型"就升级成"重写规范"，
而现在没有已知的场景需要重写规范（§8.4 最后一行就是这条判据）。

### 8.2 两个派生物各自绑什么

**书 KV——形状绑定最强的一项。** 字节布局绑：层数、KV 头数、head_dim、块大小、KV dtype、TP 度，
以及这个 checkpoint 特有的 **QSA + GDN 混合**结构（40 层里 10 层全注意力 + 30 层线性注意力状态快照，§4.5）。
**它是本文里模型特殊性最强的派生物**——也正因此它**不做模型无关**，改做"重建便宜"（§8.6）。

**课程 LoRA——格式模型无关，内容模型特定。** `adapter_config.json` + `adapter_model.safetensors`
的 A/B 矩阵格式在结构上是模型无关的（PEFT 存盘格式，120 已判定 0.28 期产物在 0.32 期引擎直接可载）；
绑的是**内容**：target 模块名与形状必须存在于底座。所以"换模型"对它意味着重训，不意味着换格式。

### 8.3 迁移成本表

| 资产 | 层 | 重建路径 | 成本（口径） | 阻塞上线？ |
|---|---|---|---|---|
| 书原文 / 分块 / 块 ID / 索引 / 摘要树 | 规范 | 不需要重建 | **0** | — |
| 书 KV 块 | 派生 | 从规范层文本 **re-prefill** | **10 万 token 的书 7–8 s**（120 侧 prefill 口径）；**100 侧 W1 实测：单 8064 块冷 prefill 2.6 s**，全书 10 万 token ≈ 12 块 ≈ 32 s 串行（3090 慢于 120 的 7–8 s 口径，比例同硬件）；单块 8064 token 是它的 1/12 | 否——**热书预算内即时重建** |
| 课程 LoRA adapter | 派生 | 重训 | **851.5 s / 课**（train_meta 72 步 × 4 epochs，单卡 15 分钟级，教育线实测口径） | 否，但排课要算进预算 |
| 4-bit / 量化权重包 | 配置 + 派生 | 平台侧量化产包 | **UNMEASURED**（W4 先产一次才有数） | **是**——引擎起不来就没服务 |
| 路由索引 | 规范（但绑分词） | 重建倒排 / 向量 | 百本级分钟量，**UNMEASURED** | 否 |

**读法**：换模型这条路上真正贵的只有 4-bit 权重包（要产 + 要质量窗），而它属于配置层的一次性成本，
不是每本书都要付的。**KV 与 LoRA 的合计重建成本是"秒级 × 书数 + 15 分钟 × 课程数"**，这就是
"派生物允许模型特定"的代价上限。

### 8.4 模型 / 平台迁移矩阵

| 变化 | 规范层 | 书 KV | 课程 LoRA | 动作 | 合计成本 |
|---|---|---|---|---|---|
| 同模型、**换平台**（3090 ↔ R9700） | 存活 | 按 `engine_shape_hash` **各存一份，不通用** | 存活（PEFT 格式跨 0.28/0.32 已验） | 两平台各 re-prefill 一次 | 秒级/书 + 4-bit 包各产一次 |
| 同模型、换 KV dtype / 块大小 / TP 度 | 存活 | 全部作废（键含 dtype 与形状） | 存活 | re-prefill | 秒级/书 |
| 同模型、**量化改版**（bf16 → 4-bit） | 存活 | 作废（`engine_shape_hash` 变） | 存活 | 产包 + re-prefill + 一次质量窗 | 包成本 + 秒级/书 + W4 型窗口一次 |
| **同族小改版**（continued pretraining，同架构） | 存活 | 作废 | **可能热启动**（**UNMEASURED 机会**：架构不变、底座权重小改） | 先试热启动，失败则重训 | 上界 851.5 s/课 |
| 换底座（8B → 35B 这类层数/头数变化） | 存活 | 作废 | 重训（target 模块形状对不上） | 全流程 | 851.5 s/课 + 秒级/书 |
| 换 tokenizer / 清洗大改 | **要动规范层** | 作废 | 重训 | 重新切块 + 重建索引 | **目前没有已知场景**——这条是"规范层不混模型信息"这个设计的验收线 |

**平台维度的同一条原则**：不追求跨平台共享 KV（`engine_shape_hash` 天生不同：dtype、块大小、头配置任一不一致就不通用），
追求**文本 + 索引跨平台、KV 按平台按需重建**。120 的 448/416/896 块大小实测值与 100 的待测值不必相等——
它们只是两份派生物，键不同而已。

### 8.5 Qwen4 专属优化落在哪一层

| 优化 | 落点 | 为什么不污染规范层 |
|---|---|---|
| 量化旋钮（120 的 `R9K_FP8_MOE_TO_MXFP4` 一类、100 的 4-bit 路径） | 配置层 | 它是平台内核能力的函数，换卡就变 |
| 256k 形状（MAXLEN / NSEQ / CGSIZES / UTIL） | 配置层 | 它是显存与并发的函数；120 侧改一次要重开一次停机窗 |
| connector 配置（`kv_connector` / `kv_role` / `ram_gib`） | 配置层 | 它是两平台资源形状各自的参数 |
| KV dtype 白名单（120 需 `R9K_QSA_KVF8`，100 上游已读 fp8） | 配置层 + 派生层 | 白名单是平台的，块内容是派生的 |
| 块 token 区间 / 字符偏移 | **规范层** | 溯源与计费单位，模型无关——**这是唯一该进规范层的模型无关坐标** |

### 8.6 权衡：为什么 KV 不做成模型无关

试过的方向是"统一表示落盘、换入时转 dtype"：代价是每块换入多一次格式转换、外加一份统一表示的存储，
而收益只在"跨模型共享 KV"这一条上。但 KV 的**键**本来就绑层数/头数/块大小，统一 dtype 并不能让它跨模型——
**买了转换成本，没买到共享**。

所以结论是：**KV 不做模型无关，做"重建便宜"就够了**——10 万 token 的书 7–8 s，在热书预算（§5.2 的 RAM 层）
之内可以即时重建；而规范层（文本 + 块 + 索引）已经是模型无关的，**换模型时贵的东西一个都没丢**。

---

## 9. 按四个硬目标的评估（机制 × 目标）

打分记号：**++** 强加分 / **+** 加分 / **0** 中性 / **−** 减分 / **−−** 强减分。每格给一句理由。

### 9.1 KV 分块存储（书级 KV 落 NVMe，按块换入）

| 目标 | 分 | 理由 |
|---|---|---|
| G1 溯源 | **++** | 块的 `char_span` + 块哈希就是引用单位；引用能对账到**入库的那一份字节**，而不是"检索到了某段文本" |
| G2 规模效率 | **++** | 库规模只影响索引与 NVMe 容量，不影响每请求 prompt 长度；换入是秒级 IO 而不是秒级 prefill |
| G3 风格切换 | **0** | 切风格要换的是块集合与 adapter 集合，KV 机制本身不区分；但**它让切换变便宜**（换入块而不是重灌 256k） |
| G4 不串味 | **+** | 块自带 `adapter_set_hash`，混书在换入时就被拒；但前提是路由不越界（见 9.4） |
| 代价 | — | 混合模型的状态快照（§4.5）+17% 写盘；跨平台 KV 不共享（§7.4-6）→ 存储双份 |

### 9.2 课程 LoRA（一门课一个 adapter，钉槽）

| 目标 | 分 | 理由 |
|---|---|---|
| G1 溯源 | **0** | LoRA 是参数化的知识，指不回原文；溯源全靠 9.1 |
| G2 规模效率 | **+** | 教学法持久化在 73 MiB 权重里，**不占上下文 token**；r=32 设备占用 ~1.25 GiB/卡可预算 |
| G3 风格切换 | **+** | 槽位切换是亚秒级热挂（120 实测 0.055 s TTFT 均值） |
| G4 不串味 | **+** | adapter 集合哈希进门 + `--max-loras` 槽位上限，越界是 fail-closed 而不是静默混入 |
| 代价 | — | 一引擎一课程槽 → 槽位数受引擎数限制；换槽则 KV 作废（§5.3）；120 上 LoRA 与 MXFP4 experts 互斥（§7.4-4） |

### 9.3 多 adapter 叠加（punica）

| 目标 | 分 | 理由 |
|---|---|---|
| G1 溯源 | **−** | 多书语气混在一个响应里，"这句话来自哪本书"失去单一答案 |
| G2 规模效率 | **0** | 叠加不增加 token 成本，但增加调度约束（每步最多 `max_loras` 个不同 adapter） |
| G3 风格切换 | **++** | **唯一能"换风格不换书"的机制**：书文本已在上下文里，再叠一个风格 adapter 即可 |
| G4 不串味 | **−** | 叠加即有意混合；串味从缺陷变成特性——所以叠加必须**显式声明**，不能是默认 |
| 结论 | — | 学生个性化用；课程主形态**默认关闭**，只在显式声明的多书请求里开 |

### 9.4 路由 / 索引取块（每查询 2–4 块）

| 目标 | 分 | 理由 |
|---|---|---|
| G1 溯源 | **++** | 路由结果就是 `chunk_ids`，回执直接落成引用；这是 G1 的**实现路径**而不只是加分项 |
| G2 规模效率 | **++** | prompt 从 256k 降到 16–32k；长 prefill 串行队列的步长同比例下降（§5.1 的账） |
| G3 风格切换 | **+** | 换书 = 换块集合，路由层就能做，不必动引擎 |
| G4 不串味 | **++** | 检索器**只在该槽允许的书集合内**搜；不越界就没有串味的输入 |
| 代价 | — | 路由错块 = 溯源错（召回率是 G1 的天花板）；索引是新的有状态组件，要进备份与审计 |

### 9.5 综合

**留下的组合是 9.1 + 9.2 + 9.4**：KV 分块负责溯源与容量，课程 LoRA 负责持久教学法，路由取块负责成本与
"引用落到块"的闭环。**9.3 是显式开关**，只在学生个性化与"换风格不换书"里开。

---

## 10. 扩展图书知识的候选方法与取舍

| # | 方法 | 对 G1/G2/G3/G4 | 判定 | 理由 |
|---|---|---|---|---|
| 1 | **RAG 外挂**（切片 → 向量检索 → 重排 → 塞进 prompt） | G1 + / G2 − / G3 0 / G4 0 | **降为补充**，不作主形态 | 它给的是**文本片段**，不是可执行的 KV 原文：命中之后仍要 prefill 那段文本，prompt 成本没省；引用对账要另做一套"片段 → 原文"映射。留它做**跨书检索**（问"哪几本书讲过 X"这种没有单一槽位答案的问题） |
| 2 | **全书注入**（整本书进上下文） | G1 ++ / G2 −− / G3 0 / G4 + | **保留为一个配置**（块集合 = 全书） | 侧重 A 说的就是这条：它不是唯一形态，是主形态的一个特例。256k 的成本只在"整书通读型问题"上才划得来；24 GB 卡上 256k 还装不下（§6.1） |
| 3 | **层级摘要树**（书 → 章 → 节摘要，摘要做粗排，原文按需取） | G1 0 / G2 ++ / G3 0 / G4 0 | **采用为路由的一级过滤** | 几百本书时倒排会查成全库扫描；摘要树把候选压到章节级。**它不替代取块**——摘要进上下文会毁掉 G1（引用到摘要就不是原文了） |
| 4 | **全书 LoRA 训练**（把书训进参数） | G1 −− / G2 + / G3 ++ / G4 + | **收缩到两处**（穷硬件 + 持久教学法） | 侧重 B 的原话：书文本在上下文里时 in-context 模仿零成本。全书训练买不到溯源，且每次改版要重训 |
| 5 | **长上下文单引擎 + 每请求重灌 256k** | G1 + / G2 −− / G3 0 / G4 0 | **否** | 120 实测：长 prefill 串行，8×30k 的总墙钟等于 8 次 prefill 之和；池子只用 11.7% 却排队。**成本在 prefill 而不在显存** |
| 6 | **微调基座**（把课程知识训进底座） | G1 − / G2 0 / G3 + / G4 + | **否** | 贵、不可回滚、多课程要在多底座之间做笛卡尔积；adapter 是同一底座的正交叠加 |
| 7 | **每查询取块（KV 复用）+ 课程 LoRA 槽 + 摘要树粗排** | G1 ++ / G2 ++ / G3 + / G4 ++ | **采用（本文的方案）** | 四个目标同时成立的最小机制集；每个部件都能单独测量、单独回滚 |

**为什么留下的方案最优**（一句话版）：候选 1–6 各自都只买得到 2–3 个目标，且都在 G2（规模成本）或 G1（溯源闭环）
上留一个洞；**留下的组合把"引用单位"和"计费单位"对齐成同一个东西——块**，这是其余候选做不到的结构性质。

---

## 11. 100 的测试计划（按价值排序）

**统一前置**（每个占卡的窗都要过，缺一不投）：

* **显存**：目标卡 `memory.free ≥ 20 GiB`（W1/W2 单卡）或两卡各 ≥ 20 GiB（W4 TP2）。
  采样命令与 §1 写死的那条相同，窗口收据两行都留。
* **不驱逐训练**：`jev-train` 的夜间预约窗是 **01:00–08:00**（`stack.toml` 的 `windows`）。
  **测量窗一律排在 08:00 之后**；夜里只做 W0 这类不占卡的活。
* **Haru 可驱逐**：`policy=always`、43 GiB 跨两卡。它现在没跑（§3.3），但拉起后是测量窗最大的对手——
  前置条件写成"网关已把 Haru 标为可驱逐/已驱逐"，而不是"祈祷它不在"。
* **ComfyUI 不驱逐**：GPU0 上 256 MiB 常驻 + 19 GB 内存缓存，`coexists_with = haru`。它不抢我们的卡，留着。
* **MinerU / mineru-popo 让位**：声明在 GPU1、`min_free_gib=10`。W1/W2 若排 GPU1，前置条件加一条"MinerU 已卸"。
* **每个窗一份收据**：`notes/` 或 `bench/results` 同形目录，含显存两行采样、引擎启动日志的关键行、
  门槛判定表、以及 `UNMEASURED` 的更新。

| 窗 | 名字 | 买什么 | 占卡 | 门槛数字 | 前置 |
|---|---|---|---|---|---|
| **W0** | 0.32 落位与能力探测 | 版本钉子成立与否；connector 面；模型注册名要不要 shim | **零**（pip 装包不占卡） | ① `vllm 0.32.0` 在新 venv 装成功且 `import vllm` 通过；② `KVConnectorFactory` 注册表 **⊇ 0.28 的那 16 个名字**；③ `BookKVConnector` 可 import 并实例化（CPU-only，不需卡）；④ 注册表里 `qwen4_moe`/`Qwen4MoeForConditionalGeneration` 有无 → 决定要不要 shim；⑤ 两平台能力对照表写进收据 | 代理 `192.168.1.200:16236` 可用（已验）；`/mnt/data` ≥ 20 GiB 空闲（已验 3.7T） |
| **W1** | 块 dump / 换入环 | 换入延迟、KV 单价、块大小推导、状态快照成本 | 单卡 ~20 GiB | ① 8064-token 块 prefill + dump：写盘 ≤ 3 s（NVMe ≥ 400 MB/s 实测）；② 换入（NVMe→RAM→显存）**≤ 0.3 s/块**（主人给的 0.1–0.3 s 口径），且**含 §4.5 的状态快照**一起算；③ 换入后 TTFT ≤ 0.3 s，对冷 prefill 的 7–8 s 级基线；④ 引擎自报的 attention block size / `mamba_block_size` 记进收据（**这一条是 8064 这个数的裁判**）；⑤ 8B 单价实测 ≈ 144 KiB/token、35B ≈ 10–20 KiB/token（与 §4.4 算术对照，偏差 > 5% 要写原因） | GPU1 空闲 ≥ 20 GiB；08:00 后；MinerU 已卸；8B 引擎用 `knlora-exp/base-qwen3-8b`（5 个 shard 已验完好） |
| **W2** | 课程 LoRA 钉位 + 不串味基线 | 槽位模型、adapter 交付通道、G4 的基线数 | 单卡 ~20 GiB | 1 热挂 `POST /v1/load_lora_adapter` → **200 纯文本**;2 `{"model":"base:<adapter>"}` → **404**(负向门);3 r=32 adapter 设备占用 ≤ 1.35 GiB/卡(120 的 1.25 GiB 口径 ±8%);4 **串味率 ≤ 5%**:两本书各 25 题混答,判分器双轨(规则 + LLM),跨书污染答案占比;5 **溯源命中率 ≥ 95%**:引用块 ID 与 gold 块一致;⑥ **每查询成本**：token 与秒两条都记（对照 W3）；⑦ **2-adapter 钉位的 graph/host 账单**（三轴模型 §6.4 的代价项：老师+课程双 adapter 的 per-adapter cudagraph 税是否同形 120 的 +2290 MB/尺寸） | W1 已过（块格式与换入可用）；100 侧 adapter 上传端点已移植（§7.4-8）；CUDA 侧 LoRA×MoE 不互斥（**UNMEASURED**，本窗判） |
| **W3** | 按查询取块端到端 | 侧重 A 的主形态是否成立；G2 的成本数 | 单卡 ~20 GiB | ① **每查询 prompt token ≤ 32k，p50 ≤ 16k**；② TTFT ≤ 1.5 s；③ 端到端 p50 ≤ 3 s；④ **溯源命中率 ≥ 95%**（路由挑块正确率是天花板，这条同时是路由器的门槛）；⑤ **串味率 ≤ 5%**；⑥ 路由越界率 = 0（检索只在槽内书集合） | W2 已过；索引与摘要树粗排已建（§4.6） |
| **W4** | 4-bit 路径质量（35B 在 2×24 上） | 课程目标基座在 100 上能不能跑、掉不掉分 | 两卡各 ≥ 20 GiB（TP2） | ① 4-bit 包生产成功且引擎起得来（**UNMEASURED**，先过这步）；② 题集准确率 ≥ 95% 基线带（120 的 GSM8K 95.0–96.0 带做参照）；③ 4-bit 相对 bf16 掉分 ≤ 2 个百分点；④ KV 池 ≥ 400k token/卡；⑤ 块大小推导值与 8064 的关系写清（fp8 KV 下若推成 896 仍可整除） | Haru 已驱逐；W1 的块格式结论可用；4-bit 包（W4 自己产，或从 120 移 fp8 包 31.4 GiB） |
| **W5** | 迁回前的跨平台等价性 | 两平台的块/元数据是否可各自成立 | 只读比对 + 120 的停机窗 | ① 同一本书两平台的 `engine_shape_hash` 不同但 `block-hash` 的**内容定义**一致（元数据字段齐）；② 120 侧 `BlockKVConnector` 跑通同一套元数据；③ 迁移清单（§12）逐条勾掉 | W1–W4 的收据齐；120 侧停机窗预算 392–672 s/次 |

**每窗都要补的三项门槛数字**（主人 12-14 指定）：**溯源命中率**（W2/W3）、**串味率**（W2/W3）、
**每查询成本 token + 秒**（W2 建立基线，W3 是主形态的验收）。三项都进收据的判定表，不进散文。

### 11.1 W1 收据（2026-12-14 实测，100 侧 GPU0，8B bf16 单卡）

原料：`bench/results/w1-2026-12-14/receipt-raw.md`（显存采样、引擎关键行、BOOKKV_* 测量行、meta 样例）；
脚本：`bench/w1-2026-12-14/`（`bookkv_connector.py` / `serve_w1.sh` / `bench_w1.py` / `bench_w1_correctness.py`）。
环境：vLLM 0.32.0 新 venv（`.venv-vllm032`，与 MinerU 0.28 并存）、Qwen3-8B bf16、`--max-num-batched-tokens 8192`
（8064 块单口进 prefill，避开 chunked prefill 只存首段的坑）、KV 池 20,672 token。

**判定表**：

| 门 | 门槛 | 实测 | 判定 |
|---|---|---|---|
| ① 换入 | ≤ 0.3 s/块 | NVMe 首换 0.269 s（4.4 GB/s 有效）；RAM 热层 0.147 s | **过**（首次贴线，热层有余量） |
| ② 写盘 | ≤ 3 s | 0.48–0.54 s / 1.13 GiB 块（≈2.2–2.4 GB/s） | **过** |
| ③ 换入后 TTFT | ≤ 0.3 s | 首次 NVMe 换入 0.329 s；RAM 热层 0.043 s | **首换 9% 超线（热书层命中即过）；冷书首问要按 0.33 s 预算** |
| ④ 块大小 | 引擎自报 | 逐层 KV 形状 `[1532, 8, 16, 256]` → **block_size=16**；`8064/16=504` 整除 | **过**（35B 混合推导 448/896 仍归 W4） |
| ⑤ KV 单价 | 144 KiB/token (bf16) | dump 字节/token = 1,189,085,184/8064 = **147,456 B = 144.0 KiB** 精确 | **过**（与 §4.4 算术零偏差） |

**附加测量**：

* **正确性**：冷 prefill 与换入后生成 16 token 逐 token 相同（save→load 往返无损）——CORRECTNESS PASS。
* **页粒度部分换入（存储粒度与溯源粒度解耦的裁决）**：同一目标区间 (a) 整块 8064 GPU 拷贝 0.0347 s；
  (b) 448-token 页分片 0.00018 s，每 8064 等效 0.0033 s——**拷贝成本线性、分片成立**。结论：块库仍按 8064 管，
  换入可按页（448/896 粒度）取，解耦可行；瓶颈在 H2D/NVMe 读不在索引。
* **主机 RAM 热书层预算**（UNMEASURED 转实测）：机器 125 GiB 总 / 109 GiB available（引擎在跑时）；
  连接器 `ram_gib=8` 实测可用。扣除 Haru 43 GiB 与 ComfyUI 19 GB 后 40–60 GiB 预算带成立。
* **W0 同窗交付**：`.venv-vllm032` 装 vllm 0.32.0 成功，torch 2.13.0 / torchvision 0.28.0 / compressed-tensors 0.17.0
  与 0.28 栈逐字相同，flashinfer 0.7.0.post1 / transformers 5.19.0 补齐；connector 注册表 17 ⊇ 0.28 的 16 个；
  注册表有 `Qwen4ExpForCausalLM / Qwen4ExpForConditionalGeneration / Qwen4ExpMTP`（模型类型 `qwen4_exp`），
  **没有 `qwen4_moe`/`Qwen4Moe*`** → 100 侧 35B 要照抄 120 的 shim（§7.4-2 定案）；`/v1/models` 路由与
  LoRA 八旋钮 + 热挂两路由全在。BookKVConnector 挂 `KVConnectorBase_V1` 在 0.32 上**最小跑通**（7 个抽象方法
  全实现、支持 HMA 声明、经 `kv_connector_module_path` 外部模块注册不动包体）。
* **未做（记阻塞/归属）**：cudagraph_specialize_lora 的 2-adapter 主机账单未测（并入 W2，§11 W2 行已加测量点）；
  35B 的 30 层线性状态快照仍 UNMEASURED（8B 全注意力无线性层，W1 测不到，归 W4）。

---

## 12. 迁回 r9700-stack 的清单

120 侧是 `~/r9700-stack`（`master`，无 stackctl），迁回时逐条做：

1. **`serve/native.sh` 增 KV 旋钮**：`KVROOT` / `KV_RAM_GIB` / `KV_CONNECTOR`，翻成
   `--kv-transfer-config '{"kv_connector":"BookKVConnector",...}'`；
   与 `--kv-offloading-size` 的对照组一起进 `OPERATOR_KNOBS`，让 `tools/recipe-check.py` 能比对
   （沿用 `LORA`/`LORA_MODULES`/`LORAS`/`LORARANK`/`LORACPU` 的做法：环境决定走哪条代码路径）。
2. **`BlockKVConnector` 落进 120 的树**：与 `r9700_vllm` 插件同一 wheel 或作为 `serve/lib/` 的一个模块；
   两平台共用同一份 Python 源，只有 `engine_shape_hash` 的输入不同。
3. **`tools/qwen4moe-shim.py` 的块元数据接线**：shim 目录的 `config.json` 覆盖是 `engine_shape_hash` 的输入之一，
   迁回时这一项必须进哈希，否则 shim 变更不会让旧块失效。
4. **LoRA 交付通道**：`POST /api/lora/upload` + `.store/<sha256>` + `tools/lora_check.py` 已在 120；
   100 侧移植来的实现要**与它同形**（同一组状态码、同一份台账字段），迁回时不重写。
5. **槽位声明**：120 没有 stackctl → 课程槽按 `notes/lora-injection.md` §2 的槽形登记成**全天 on-demand 槽**
   （网关投作业、空闲即驱逐、drain 自恢复），停机计时从 `bash stop.sh --engine --yes` 起、到 `/health` 200 止。
6. **量化 × LoRA 互斥的处置**：120 上 `R9700Mxfp4Experts` 缺 `LoRAExpertsMixin` 是 fail-closed 的硬事实。
   迁回时两条路：给 libr9k 的 grouped GEMM 补 mixin 的 `set_lora_context`/`apply_w13_lora`/`apply_w2_lora`
   （120 笔记里点名的下一步），或者课程槽走 `R9K_FP8_MOE_TO_MXFP4=0` 的 fp8 experts——
   但后者实测 28.3 GiB/rank、KV 池 -1.08 GiB，**任何 TP 都不够**。所以 mixin 是唯一活路，写进清单。
7. **块存储路径与备份**：`/mnt/data/kvs`（100）→ 120 的对应路径；孤儿回收规则一致；
   两平台各存一份，不跨机同步（§7.4-6 的 `engine_shape_hash` 隔离）。
8. **收据与审计**：`notes/` 里留下两平台的同一张判定表（W5 的产物），
   以及 `bench/results` 同形的窗口目录——仓规是"数字对着日志读"，迁回后这条不变。

---

## 13. UNMEASURED 汇总（本文里标了但没测的）

| 项 | 属于哪个窗 | 为什么还没测 |
|---|---|---|
| 100 侧 attention block size / `mamba_block_size` 推导值 | ~~W1~~ **已测** | 8B 稠密引擎 block_size=16（W1 收据 §11.1）；**35B 混合注意力的 448/896 推导仍 UNMEASURED，归 W4** |
| 0.32 CUDA 注册表是否认 `qwen4_moe` | ~~W0~~ **已测** | 不认：只有 `Qwen4Exp*` 三条目 → 100 侧 35B 照抄 120 的 shim（§7.4-2） |
| CUDA 侧 LoRA × MoE 是否互斥 | W2 | 要先有 0.32 引擎 + adapter 通道 |
| 4-bit 35B 包能否在 2×24 上起来、掉几分 | W4 | 要先产包 |
| Qwen4-35B-A3B 的 30 层线性状态快照实际字节数 | W4 | 8B 全注意力无线性层，W1 测不到；35B 引擎（W4）才有这个数 |
| 主机 RAM 热书层预算（40–60 GiB 的估计） | ~~W1~~ **已测** | 109 GiB available 实测成立（§11.1）；`ram_gib=8` 连接器热层实跑可用 |
| `pgvector` 可用性 | 不排窗（§4.6 用不上） | `psql` 要密码，未认证 |
| `Qwen4-35B-A3B-uncensored`（11.6 GB / 36 张量）是什么 | 不排窗 | 勘察时只量到尺寸与 dtype 分布 |
| 路由召回率（溯源命中率的天花板） | W3 | 索引还没建 |
| 4-bit 权重包的重建成本（§8.3 表里唯一的"阻塞上线"项） | W4 | 100 侧还没产过 CUDA 侧的 4-bit 包 |
| 同族小改版的 LoRA 热启动（§8.4 第四行） | 不排窗（有课要改版时才验） | 教育线还没做过同架构的 continued pretraining |
| 路由索引重建成本（百本级分钟量是估计） | 不排窗 | 索引还没建 |
| 100 侧 10 万 token 的 re-prefill 秒数（7–8 s 是 120 的口径） | ~~W1~~ **已测** | 单 8064 块 2.6 s，全书 10 万 token ≈ 32 s 串行（§8.3/§11.1；3090 慢于 120 是硬件比例，非管线差异） |