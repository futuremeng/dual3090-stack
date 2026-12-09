# 任务清单：GPU × 服务双向扩展

规划详见 `tasks/plan.md`。任务按 Phase 顺序执行，Checkpoint 处停下验证。

## Phase 1：准入与记账地基

- [x] T1 双语义显存准入 — `min_free_gib` 单卡语义；新增 `min_free_gib_total` 求和
  - 先例：HAMi 的 `gpumem` 按卡配额与碎片处理（只借语义，不引代码）
  - 验收：✅ 单卡声明两语义等价；多卡时 `min_free_gib` 查任一卡、`_total` 查总和；`_admit`/`_outlook`/restore/self-heal 四处走同一把尺子（`_fits`/`_admission_need_mib`/`_way_back_short`）
  - 实现注记：`vram_gib` 回退路径保留自己的更严规则——跨卡模型的**每张卡**都要有份额（`any(free < share)` 即短），与 serve 尺子的“任一卡”不同；`test_makes_room_before_healing` 抱住了这条差异
- [x] T2 缺省 `gpus` 兜底 — served 服务未声明 `gpus` 时默认全部可测卡
  - 验收：✅ `_effective_gpus` 兜底进全部准入路径（`_admit`/`_outlook`/`_way_back_short`/restore/self-heal）；monitor 快照镜像兜底（`gpus_defaulted`）使驱逐能看到它；`check` 显示 `[gpus: all cards by default]`；4 例新测试。注记：非 served 服务保持原样——无声明即无准入
  - 文件：`stackctl/config.py`, `stackctl/serve.py`, `tests/test_config.py`
  - 依赖：T1
- [x] T3 每卡登记簿 — per-card 占用/预留单一事实源，喂给驱逐、plan 与放置
  - 先例：HAMi 记账 + Parallax 的异步释放等待/重试
  - 验收：✅ `card_view()` 单一事实源（状态优先级 working > evicted > busy > down > idle）；`_make_room`/`_outlook` 改读 `_co_tenants`；`/v1/plan` 携 `cards`、`/api/status` 携 `cards` 数组；4 例新测试。注记：登记簿以 cfg 为真相源，不再读快照镜像的 gpus（`TestPlan` 夹具因此补齐 cfg 声明）
  - 文件：`stackctl/serve.py`, `tests/test_serve.py`
  - 依赖：T1

## Checkpoint 1（T1–T3 后）
- [x] `python3 -m unittest discover -s tests` 全绿（149 例）
- [x] 2 卡配置 `stackctl check -c examples/dual3090.toml` 输出每卡声明视图（gpus / 兜底标记）
- [x] 实机演练：`serve` 前台起 + `curl /v1/plan?service=comfyui` 携 `cards`（macOS 无 nvidia-smi 时 free_mib 为 null，符合预期）
- [ ] 与用户确认后再进 Phase 2

## Phase 2：自动放置与落地

- [x] T4 `gpus = "auto"` 放置判决 — 挑空闲最多的卡，判决进 `/v1/plan`（`admit: auto:<n>`）
  - 先例：GPUStack/Xinference 评分函数（剩余显存最大化 + 碎片惩罚）；Ollama 卸载状态机校对冷启动语义
  - 验收：✅ 两卡一满一空选空卡；`placement` 进 `/v1/plan`、`gpus` 进 job 记录与 `summary()["jobs"]`；驱逐跟随选中卡；预约扣减后排名
  - 实现注记：`_admit` 成功时 auto 服务返回 `[gpu]` 列表，gateway 盖章到 `job.placement`——判决即记录
  - 附带 T4a 预约式留卡（用户提问触发）：`windows + vram_gib + gpus` 且无 start_cmd 的 nightly 是纯预约；`_reservations` 按卡扣减放置余量，登记簿标 `reserved`，驱逐跳过，跑起来不双计；放宽 nightly 无启动命令的校验
- [x] T5 `CUDA_VISIBLE_DEVICES` 注入 — 静态 `gpus` 与 auto 结果都落地到环境
  - 验收：✅ 静态 `gpus` 注入 unit 与既有 unit 的 drop-in；auto 冷启动经 `job.placement` 以 env 注入 `start_cmd`；用户 shell 内显式 export 天然覆盖
  - 实现注记：3 例 units 测试 + 2 例 gateway 盖章测试

## Checkpoint 2（T4–T5 后）
- [x] 163 例全绿
- [x] 演练：两 auto 服务 + 纯预约 nightly 配置过 `check`（显示 `[gpus: auto]`）；`serve` 前台起 + `/v1/plan` 返回 `placement`/`cards`；`/api/status` 的 cards 显示 `reserved` 状态

## Phase 3：服务扩展

- [x] T6 实例配置与单元渲染 — `instances = N`，`{port}`/`{instance}` 模板
  - 验收：✅ `instances = 2` 渲染 `stack-<name>-0/1`，`{port}`/`{instance}` 模板进 start_cmd/stop_cmd/on_busy/on_idle/unit/dispatch；N ≥ 1、`{port}` 缺 port_base、端口越界都报错；单实例恒等（不克隆）
  - 实现注记：`expand_service` 产出克隆（共享服务名 → 一个队列喂多实例）；`clone` 标记区分渲染单元与接管单元
- [x] T7 网关多实例分发 — 按实例记 running、轮转、每实例健康检查
  - 先例：Parallax 驱逐/恢复 + Ollama 请求触发重载
  - 验收：✅ `max_parallel = 1, instances = 2` 两作业并发、`job.instance` 记 0/1；每实例上限独立；单实例 `instance` 恒为 None；完成检测按实例过滤
  - 文件：`stackctl/gateway.py`, `tests/test_gateway.py`
  - 依赖：T6
- [x] T8 按卡并发准入 — 同卡第二个作业先校验剩余显存 ≥ `vram_gib` 分摊
  - 验收：✅ 有作业在飞时，同卡下一作业须见 `vram_gib` 按卡份额空闲；不足则排队，`/v1/plan` 报 `waits:<自己>`；无在飞作业时不多要
  - 实现注记：`_needs_own_room`/`_own_room_mib` 在 `_admit`/`_outlook` 与声明尺子取 max——模型异步加载期间测量看不见第一份占用
  - 文件：`stackctl/serve.py`, `tests/test_serve.py`
  - 依赖：T3
- [x] T9 配置分片 include — `[include]` 目录，新服务不改主配置
  - 验收：✅ `[include] dir` 分片同等校验（`check` 实演练通过）；同名冲突与缺失目录都报错
  - 文件：`stackctl/config.py`, `tests/test_config.py`
  - 依赖：无
- [x] T10 `vram_gib` 实测校准 — 用 monitor 采集值校准声明，偏差告警
  - 验收：✅ `vram_warning` 阈值（>1.5x 低报 / <0.5x 高报）；status 快照带 `vram_warn`，卡片显示 ⚠ 行；`check` 机器可测时活体告警；5 例阈值测试
  - 文件：`stackctl/serve.py`, `stackctl/monitor.py`
  - 依赖：T1

## Checkpoint 3（T6–T10 后）
- [x] 172 例全绿
- [x] 8 卡假想配置 `install --prefix /tmp` 演练：4 服务 × 2 实例单元正确渲染（`worker --port 8189 --worker 1`）、`train:reserved` 占卡 4/5
- [x] 分片演练：`[include]` 目录 + 多实例分片过 `check`
- [x] 与用户确认：Phase 4 暂缓——触发条件：≥4 卡、双路 CPU 或 NVLink 配对需求出现

## Phase 4：拓扑（暂缓 — 触发：≥4 卡 / 双路 / NVLink 配对）

- [ ] T11 CPU slice 拓扑分组 — `cpu = "group:<名>"` + `[cpu.groups]`
  - 验收：分组 slice 渲染为独立 slice 单元；未分组的 `latency`/`batch` 行为不变
  - 文件：`stackctl/config.py`, `stackctl/units.py`, `tests/test_probe_units.py`
  - 依赖：T5
- [ ] T12 配对感知放置 — `gpus = "auto:pair"` 读 `nvidia-smi topo -m`
  - 先例：NCCL `nccl-topoDetect` 的配对判定，比裸读 topo 稳
  - 验收：NVLink 机器上 pair 放置只落在检测出的配对内；无 topo 信息时退化为普通 auto 并提示
  - 文件：`stackctl/serve.py`, `stackctl/monitor.py`, `tests/test_serve.py`
  - 依赖：T4

## Checkpoint 4（T9–T12 后）
- [ ] 全部测试绿
- [ ] 8 卡拓扑安装演练通过
- [ ] 更新 `README-zh.md` / `README.md` 配置参考