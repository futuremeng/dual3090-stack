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
`[tune] swappiness`、`[gate] poll_seconds / idle_after_minutes / state_file`。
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

## 测试

```bash
python3 -m unittest discover -s tests
```

## 许可

MIT——见 [LICENSE](LICENSE)。English: [README.md](README.md).