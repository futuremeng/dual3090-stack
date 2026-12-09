# dual3090-stack（中文说明）

**只做调度，不做集成。**

一台机器、两张 GPU、一颗大小核 CPU——架子上却排着越来越多的模型服务：
必须在 133 ms 内应答的全双工语音模型、等 30 秒也无所谓的生图服务、文档解析、
视频生成、夜间训练。它们不应该为显存、核心、内存互相打架。

`stackctl` 就是这台机器的调度器。它不集成任何东西：每个模型服务只是一份 TOML
声明——怎么启动、属于哪个 CPU 层、怎么判断它正忙。gate 守护进程读这些声明，
决定谁在什么时候跑。

- **零依赖**：Python ≥ 3.11 标准库 + systemd。没有队列服务器、没有数据库。
- **可审计**：它管理的一切都是 `/etc` 下普通的 systemd 单元、slice 和 sysctl 文件。删文件即卸载。
- **可移植**：示例配置对应 2× RTX 3090 + i9-13900K，但代码不认识 Haru、ComfyUI，也不认识 3090。

## 策略模型

有一个服务是**主机（primary）**：永远在线、延迟敏感。它的*忙探针*决定其他所有人的时运：

| 策略 | 何时运行 | 典型租客 |
|---|---|---|
| `always` | 永远；为 gate 提供忙信号 | llama.cpp 上的 Haru-122B |
| `shared` | 永远运行，但 gate 状态切换时触发 `on_busy`/`on_idle` 钩子 | ComfyUI（通话开始即 `/free` 释放显存） |
| `idle` | 仅当 gate 连续空闲 N 分钟 | H3 视频 worker、MinerU 批量解析 |
| `nightly` | 只在自己的 `HH:MM-HH:MM` 窗口内，无视 gate | jev 训练、SUPIR、语料任务 |
| `on-demand` | gate 从不碰（仍可拿到 CPU 钉核） | Strata、OpenMAIC |

gate 在任何探针报警的瞬间转为**忙**，只有在所有探针连续安静
`idle_after_minutes` 之后才转回**空闲**。探针失败按忙算：拿不准时，保护主机。

CPU 分层做剩下的事：延迟敏感服务钉在 `stack-latency.slice` 的 P-core 上，
突发负载全部进 `stack-batch.slice` 的 E-core。实时模型的解码线程从此永远不会
和训练任务共享物理核。

## 快速开始

```bash
git clone https://github.com/futuremeng/dual3090-stack && cd dual3090-stack
cp examples/dual3090.toml stack.toml     # 改：你的服务、你的核心
stackctl check -c stack.toml             # 校验并列出声明内容
stackctl render -c stack.toml            # 预览将要安装的单元
stackctl install -c stack.toml           # 单元 + sysctl + daemon-reload + 启动 gate
stackctl status -c stack.toml            # gate 状态、单元状态、显存占用
```

`stackctl gate -c stack.toml` 前台跑守护进程用于调试；
`stackctl install --prefix /tmp` 可以完整演练一遍而不动 systemd。

## 真实部署

[`examples/dual3090.toml`](examples/dual3090.toml) 就是本项目出生的那台机器的配置：
2× RTX 3090、i9-13900K、128 GB 内存，跑着——

- **Haru-122B**（llama.cpp）作为永远在线的主机——忙 = 端口上有已建立的 WebSocket；
- **ComfyUI** 作为 shared 租客——`on_busy` 调 `/free`，通话一开始生图模型就让出显存；
- **MiniMax-H3 视频**（ncnn/Vulkan）与 **MinerU-Popo** 解析只在空闲窗口跑；
- **jev GEC/LLM 训练**走夜间窗口；
- **Strata** 与 **OpenMAIC** 是 on-demand，只领取 CPU 钉核。

把它当作写自己配置的参照：每一行都是普通声明，没有任何特殊代码。

## 配置参考

顶层表：`[stack] name`、`[cpu] latency_cpus/batch_cpus`（slice 用的 CPU 列表）、
`## 配置分片与显存校准

服务多起来之后，加一个服务不该改主配置：

```toml
[include]
dir = "services.d"      # 相对主配置；每个 *.toml 只放 [[service]] 块
```

分片走同一套校验，同名冲突报错而不是静默覆盖。`vram_gib` 是声明，现实会漂移——
monitor 卡片和 `stackctl check`（机器可测时）在实测偏离声明 1.5 倍以上时给警告：
低报会让准入放进来放不下的作业，高报让容量空转。

[tune] swappiness`、`[gate] poll_seconds / idle_after_minutes / state_file`。
然后是 `[[service]]` 条目：

```toml
[[service]]
name = "example"
policy = "idle"                 # always | shared | idle | nightly | on-demand
cpu = "batch"                   # latency | batch | 不写则不钉核
start_cmd = "serve-example"     # gate 据此渲染单元并启停
stop_cmd = "systemctl stop stack-example"   # 可选覆盖
unit = "existing.service"       # 或接管已有的 systemd 单元
on_busy = "cmd"                 # gate 状态切换钩子（shared）
on_idle = "cmd"
windows = ["01:00-08:00"]       # 仅 nightly；支持跨午夜区间
gpus = "0,1"                   # 或 [0, 1]；省略 = 全部卡（served 服务）；"auto" = 逐作业自动放置
instances = 2                   # 可选：多实例——渲染 stack-<name>-0/1 两份单元
port_base = 8188                 # 端口模板基数：{port} = port_base + 实例号

# 多实例：{instance} / {port} 两个模板可写进 start_cmd、stop_cmd、on_busy、
# on_idle、unit 和 dispatch 的各地址/命令。一个队列喂所有实例，按实例分摊
# 分发（每实例上限仍是 max_parallel），job 记录带 instance 字段可审计。
vram_gib = 12                    # 可选：声明工作显存足迹；与 windows 共存即成预约（见下）

# 预约式留卡：临时训练任务想在固定窗口留出一块显存，写一份声明即可——
# 窗口开着而服务躺着时，按卡从放置余量里扣掉 vram_gib 的份额；真跑起来
# 则不会双计（实测占用已在量里），也永远不会被驱逐当成租户清掉。
[[service]]
name = "train-reserve"
policy = "nightly"
windows = ["22:00-06:00"]          # 每日循环；带日期则只订那一晚：
# windows = ["2026-12-10 22:00-06:00"]  # 只在这一晚开窗，跨午夜按次日收口
gpus = "1"
vram_gib = 12                      # 无需 start_cmd：纯预约；写上则同时真跑

[service.busy_probe]            # 可选；只在 always/shared 服务上
kind = "command"                # command | http | port
cmd = "ss -tnH state established '( sport = :8998 )' | wc -l"
busy_when = "stdout-gt:0"       # exit0 | exit-nonzero | match | stdout-gt:N
                                # http: status | match   port:（能连上=忙）
```

## 接入你自己的服务

1. 给它一个启动命令（或已有的 systemd 单元）和一个 CPU 层。
2. 选策略：它是等主机让位（`idle`）、带钩子共存（`shared`）、按时间表跑（`nightly`），还是自生自灭（`on-demand`）？
3. 如果它运行期间应该挡住批量工作，加一个 `busy_probe`。

不用改代码，不用写插件。这就是全部 API。

## 看板

`stackctl monitor -c stack.toml` 提供一个监控页：gate 横幅（忙/闲、现在谁在忙）、
按策略分列的服务卡片、显存/内存/swap/负载仪表。单个静态 HTML 文件、零依赖，
每 5 秒轮询 `/api/status`。

想让它常驻，交给安装器管理：

```toml
[monitor]
enabled = true
host = "0.0.0.0"   # 或 127.0.0.1 走隧道
port = 8080
```

`stackctl install` 会随之添加 `stack-monitor.service`。

## 统一出口：作业网关

`stackctl serve` = 监控页 **加上** 同一端口的作业网关。把一个服务声明为可调用，
它就成为一个接口：

```toml
[service.metrics]                    # 可选：卡片上的实时数字
url = "http://127.0.0.1:8188/queue"
queue_path = "queue_pending"         # 列表 → 取长度
label = "queued"

[service.relations]                  # 人工书写的并存说明，卡片上展示
coexists_with = "haru"
note = "模型常驻 128 GB 内存；通话开始 /free 让出显存即可并存"

[service.serve]
when = "any"           # "any" = 随时可派；"idle" = 等 gate 说闲了才派
avg_job_seconds = 60   # ETA 种子值；完成后按实测 EWMA 修正
max_parallel = 1
min_free_gib = 16       # 可选：显存准入——分发前要求单卡有这么多空闲显存（任一声明卡满足即可）；
                        # 可切分模型改用 min_free_gib_total（跨声明卡求和）；两者可并存，
                        # 都须满足。不足时，同卡上
                        # 空闲的租户先被卸载（on_busy → stop_cmd → 停 unit），
                        # 所有队列排空后自动恢复
idle_unload_seconds = 60 # 可选：备用定位——队列静默这么久后，服务自己停下
                        # 把卡让出来；下一个作业进来时再冷启动自举
# 常驻租户（policy = "always" / "shared"）还会自愈：部署重启会丢掉驱逐记账，
# 躺倒的 Haru 是伤口，tick 循环负责把它合上

[service.dispatch]
kind = "http"                     # 或 "command" 跑 shell 作业
url = "http://127.0.0.1:8188/prompt"   # http：payload 直接 POST 到这
id_field = "prompt_id"                # 返回体里远端作业 id 的字段
done_url = "http://127.0.0.1:8188/history/{id}"
done_match = "\"status_str\": \"success\""
fail_match = "error"
# 冷启动（可选）：unit 不在运行就先跑 start_cmd，然后轮询 ready_url
# 直到应答才真正分发；超过 ready_timeout 秒还没起来则作业失败并给出原因
start_cmd = "systemctl --user start stack-comfyui"
ready_url = "http://127.0.0.1:8188/system_stats"
# 可选：响应体里必须包含的片段才算真正就绪（如模型加载完成的标志）
ready_match = '"loaded": true'
ready_timeout = 600
# kind = "command" 时：payload 从 stdin 进入，exit 0 即成功： 时：payload 从 stdin 进入，exit 0 即成功：
# kind = "command" / cmd = "./run-worker.sh"
```

然后一切走同一个端口——排队、位次、预计时间全在里面：

```bash
curl -X POST http://主机:8080/v1/jobs -d '{"service": "comfyui", "payload": {"prompt": {...}}}'
# {"job_id": "f2095...", "state": "queued", "position": 0, "eta_seconds": 0.0, ...}

curl http://主机:8080/v1/jobs/f2095c5dbfa7   # queued|running|done|failed；running 时 eta 倒数
curl -X DELETE http://主机:8080/v1/jobs/f2095c5dbfa7  # 还在排队时可取消
curl http://主机:8080/v1/plan?service=comfyui # 先协商：admit | behind | next
```

服务之间不再盲抢占，而是协商。投作业前先 `GET /v1/plan` 问一句：`admit` 是 `now`、
`evicts:<名字>`（驱逐空闲租户）、`waits:<名字>`（有租户真在干活）还是
`deferred:<服务>`（对方的预约窗口开着且手上有活）；`behind` 报累计还欠多少个
请求，`eta_seconds` 报预计等待，`next` 直接告诉你该续发下一个还是按住。`POST /v1/jobs`
的 202 响应会折进同一份判决。

窗口来自配置——`[service.serve] window = "01:00-08:00"`——只在自己队列非空时
拦外人；可以跨午夜。

逐服务 FIFO 分发；`when = "idle"` 的服务安静地等 gate 转闲。每个完成的作业都会用实测耗时
修正它的 ETA 估计。作业只存内存——重启即清空。

```toml
[serve]
enabled = true
host = "0.0.0.0"
port = 8080
tick_seconds = 2.0
```

`stackctl install` 会添加 `stack-serve.service`；`[serve]` 开启时它接管端口，
取代单独的 `stack-monitor.service`。

## 测试

```bash
python3 -m unittest discover -s tests
```

## 许可

MIT——见 [LICENSE](LICENSE)。English: [README.md](README.md).