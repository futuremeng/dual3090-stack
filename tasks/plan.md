# 实施计划：GPU 数 × 服务数 双向扩展（1→8 卡 / 服务增长）

> **状态（2026-12-09）**：Phase 1–3 完成（12 项中 10 项落地，172 例全绿，8 卡安装演练通过）。
> Phase 4（T11/T12）按用户决定暂缓——触发条件：≥4 卡、双路 CPU、或 NVLink 配对放置需求。
> 期间新增（计划外，均已完成）：T4a 预约式留卡（windows + vram_gib 纯预约）、
> 多实例模板（{instance}/{port}）、job 记录审计链（placement/instance）。

## 概览

`stackctl` 目前的假设是"卡数少、服务数少、放置手写"。本计划把它推广到两个维度：

1. **卡数 1→8**：准入语义修正、自动放置、拓扑感知；
2. **服务增长**：缺省兜底、每卡登记簿、多实例、按卡并发、配置分片、显存记账校准。

设计哲学不变：**声明 + 准入 + 可审计**，不引入调度器服务。放置判决走 `/v1/plan`
协商接口，结果写进 job 记录，和现有"先问再投"的路子一致。

## 现状盘点（代码事实）

- `serve.py:115` `_free_mib` 对多卡声明**求和**判定——碎片化误准入的来源。
- `serve.py:149` served 服务未声明 `gpus` 时**完全绕过**显存准入。
- `units.py` 不读 `gpus`——`CUDA_VISIBLE_DEVICES` 全靠 `start_cmd` 手写。
- `gateway.py:202` 只有 `max_parallel`（单实例并发），无实例概念。
- `config.py` 无 include/分片机制；`_make_room` 驱逐只看同卡交集，无全局容量视图。
- `_free_mib_per_gpu` 逐卡量显存已存在——放置的数据源现成。

## 关键决策

- `min_free_gib` 收紧为**单卡**语义；求和语义显式声明 `min_free_gib_total`（可切分模型）。
  向后兼容：只声明单卡 `gpus` 时两种语义等价。
- 放置用 `gpus = "auto"`（或 `"auto:pair"`），判决进 `/v1/plan`：`admit: auto:<n>`，
  不隐藏任何调度行为。
- 注入 `CUDA_VISIBLE_DEVICES` 走 systemd drop-in（`render_dropin` 已存在）；用户
  `start_cmd` 里显式 export 天然覆盖注入层。
- 实例扩展：`instances = N`，端口/实例号经模板 `{port}`/`{instance}` 注入，
  每实例独立放置、独立健康检查，网关按实例记 running。
- 4 卡以上才做拓扑：`[cpu.groups]` 按拓扑组定义 slice；配对放置读 `nvidia-smi topo -m`。
- **8 卡决策点**：跨机器即停——换 Ray/SLURM，不在本项目内解多机。

## 开源先例映射（借鉴，不引入依赖）

结论：没有项目能整体替换 stackctl（"gate 忙探针 + systemd 原生 + 零依赖 + TOML
声明"是空白）。机制按任务拆解借鉴；**GPUStack 是唯一考虑整体采用的**——若推理
服务将来全部收敛到 vLLM/SGLang 系，那一块交给它，stackctl 退守 gate/CPU/nightly。

| 先例 | 借什么 | 落到哪个任务 |
|---|---|---|
| **HAMi**（project-hami，原 k8s-vGPU-scheduler，Apache-2.0） | 显存切片记账：`gpumem` 语义、按卡配额、碎片处理 | T1 双语义准入、T3 每卡登记簿 |
| **GPUStack**（gpustack，Apache-2.0，6k+★）/ **Xinference** | "模型声明显存需求 → 调度器放置"的成熟先例；评分函数（剩余显存最大化 + 碎片惩罚） | T4 `gpus = "auto"` 放置判决 |
| **Ollama** | `OLLAMA_KEEP_ALIVE` 空闲卸载状态机：loaded → 计时 → 卸载 → 请求触发重载 | T4/T7 冷启动路径的语义校对 |
| **Parallax**（GradientHQ，1.4k★） | 主模型常驻 + 备胎顶班的驱逐/恢复；显存释放异步的等待+重试处理（`_make_room` 10 秒节流的成熟版本） | T3 登记簿、T7 实例分发 |
| **NCCL 拓扑探测**（`nccl-topoDetect`） | 比裸读 `nvidia-smi topo -m` 稳的 NVLink 配对判定 | T12 `auto:pair` |
| **Nomad** | score-based 放置、periodic batch 对应 nightly 窗口——机制参考，不引入（HCL + docker 依赖） | 总体哲学参照 |

候选整体方案备忘：GPUStack（推理）、Nomad（轻量 k8s 替代）、Ray（Python actor 化后）。

## 8 种卡数情况 × 服务增长矩阵

| 卡数 | 服务场景 | 核心问题 | 依赖任务 |
|---|---|---|---|
| 1 卡 | 少量服务 | 未声明 `gpus` 的服务绕过准入 | T2 |
| 1 卡 | 服务增多 | 单卡挤满：驱逐 + 躺平是唯一共存手段；实例共享单卡需按卡并发准入 | T6, T8 |
| 2 卡 | 2 服务都不在线 | 求和语义误判；自动放置价值最大 | T1, T4, T5 |
| 3 卡 | 非对称占用 | 常驻占 1 卡后剩 2；装箱须处理奇数 | T3, T4 |
| 4 卡 | 服务增长 | NUMA/PCIe 分组；TP 切分走 (0,1)(2,3) 配对 | T4, T5, T8, T11 |
| 5 卡 | 增长 | 驱逐只看同卡交集，缺全局容量视图 | T3, T4, T6/T7 |
| 6 卡 | 增长 | 预约窗口 × 放置：窗口服务冷启动占卡，auto 服务要绕开 | T4, T7, T8 |
| 7 卡 | 增长 | 两作业进同卡显存互踩；显存记账静态失准 | T8, T10 |
| 8 卡 | 增长 | 双路 slice 分组；配对放置；配置分片防单体膨胀；**跨机 → Ray/SLURM** | T6–T12 |

## 任务列表

### Phase 1：准入与记账地基

- [ ] T1 双语义显存准入（M）：`min_free_gib` 单卡语义 + 新增 `min_free_gib_total` 求和语义
- [ ] T2 缺省 `gpus` 兜底（S）：未声明时默认全部可测卡，不再绕过准入
- [ ] T3 每卡登记簿（M）：per-card 占用/预留视图，喂给 `_make_room`、`/v1/plan` 与放置

**Checkpoint 1**：2 卡机上 `stackctl check` 与 `/v1/plan` 呈现每卡视图；全部既有测试绿。

### Phase 2：自动放置与落地

- [ ] T4 `gpus = "auto"` 放置判决（M）：挑空闲最多的卡，判决进 `/v1/plan`
- [ ] T5 `CUDA_VISIBLE_DEVICES` 注入（M）：静态 `gpus` 与 auto 结果都经 drop-in / 冷启动 env 落地

**Checkpoint 2**：2 卡 × 2 服务、都不在线、各自 auto、互不驱逐、显存记账隔离——端到端。

### Phase 3：服务扩展

- [ ] T6 实例配置与单元渲染（M）：`instances = N`，`{port}`/`{instance}` 模板
- [ ] T7 网关多实例分发（M）：按实例记 running、轮转分发、每实例健康检查
- [ ] T8 按卡并发准入（M）：同卡第二个作业先校验剩余显存 ≥ `vram_gib` 分摊
- [ ] T9 配置分片 include（M）：`[include]` 目录，新服务不改主配置
- [ ] T10 `vram_gib` 实测校准（S）：monitor 已采 per-service 显存，校准声明值并告警

**Checkpoint 3**：8 卡假想配置（`--prefix /tmp` 演练）：4 服务 × 2 实例放置无冲突。

### Phase 4：拓扑（4 卡以上才需要）

- [ ] T11 CPU slice 拓扑分组（M）：`cpu = "group:<名>"` + `[cpu.groups]` 定义
- [ ] T12 配对感知放置（M）：`gpus = "auto:pair"`，读 `nvidia-smi topo -m`

**Checkpoint 4**：`python3 -m unittest discover -s tests` 全绿；8 卡拓扑安装演练通过。

## 风险

| 风险 | 影响 | 缓解 |
|---|---|---|
| 借鉴对象（HAMi/GPUStack 等）语义与本机 systemd 模型错位 | 中 | 只借机制不引代码：先例的行为写进验收标准，实现保持 stdlib + systemd |
| T1 改 `min_free_gib` 语义，haru/strata 行为漂移 | 高 | 单卡 `gpus` 时两语义等价，向后兼容；测试覆盖两种写法 |
| auto 放置与静态 `gpus` 混用记账冲突 | 中 | 登记簿（T3）单一事实源；判决写进 job 记录可审计 |
| 多实例端口模板与用户已有 unit 冲突 | 中 | 实例 unit 由渲染器命名（`stack-<name>-<i>.service`），不接管已有 unit |
| 拓扑自动检测在不同主板不可靠 | 低 | 检测仅作建议，`[cpu.groups]` 允许手写覆盖 |

## 开放问题

- `min_free_gib` 单卡化后，示例配置 `examples/dual3090.toml` 里 strata 的 `min_free_gib = 5` 是否要显式改成 total 写法？
- 实例扩展是否需要 `max_parallel` 也按实例声明，还是 `instances × max_parallel` 全局即可？
- 配置分片后 `stackctl install` 的原子性：半套配置更新失败如何回滚？