# dual3090-stack

**Scheduling, not integration.**

One box, two GPUs, a hybrid-core CPU — and a growing shelf of model services: a
full-duplex speech model that must answer within 133 ms, an image generator that
does not mind waiting 30 seconds, document parsers, video generation, nightly
trainings. None of them should fight the others for VRAM, cores, or RAM.

`stackctl` is a small scheduler for exactly that box. It integrates nothing:
every model service is a declaration in a TOML file — how to start it, which
CPU tier it belongs to, and how to tell whether it is busy. The gate daemon
reads those declarations and decides who runs when.

- **Zero dependencies.** Python ≥ 3.11 stdlib (`tomllib`, `urllib`, `subprocess`) plus systemd. No agent, no queue server, no database.
- **Auditable.** Everything it manages is a plain systemd unit, slice, or sysctl file in `/etc`. Delete the files, it's gone.
- **Portable.** The example config is for 2× RTX 3090 + i9-13900K, but the code knows nothing about Haru, ComfyUI, or 3090s.

## The model

One service is the **primary**: always on, latency-critical (a realtime speech
model, say). Its *busy probe* gates everyone else:

| Policy | Runs when | Typical tenant |
|---|---|---|
| `always` | always; feeds the gate | Haru-122B on llama.cpp |
| `shared` | always, but fires `on_busy`/`on_idle` hooks on gate transitions | ComfyUI (`/free` releases VRAM when a call starts) |
| `idle` | only while the gate has been idle for N minutes | H3 video worker, MinerU batch parsing |
| `nightly` | inside its own `HH:MM-HH:MM` windows, ignoring the gate | jev trainings, SUPIR, corpus jobs |
| `on-demand` | never touched by the gate (you may still get CPU pinning) | Strata, OpenMAIC |

The gate turns **busy** the instant any probe fires and **idle** only after
every probe has been quiet for `idle_after_minutes` straight. A probe that
fails counts as busy: when in doubt, protect the primary.

CPU tiers do the rest: latency-critical services are pinned to P-cores in a
`stack-latency.slice`; everything bursty lands on E-cores in
`stack-batch.slice`. A latency-critical model's decode threads then never
share a physical core with a training run.

## Quick start

```bash
git clone https://github.com/futuremeng/dual3090-stack && cd dual3090-stack
cp examples/dual3090.toml stack.toml     # edit: your services, your cores
stackctl check -c stack.toml             # validate and list what it declares
stackctl render -c stack.toml            # show the units it would install
stackctl install -c stack.toml           # units + sysctl + daemon-reload + start gate
stackctl status -c stack.toml            # gate state, unit states, GPU memory
```

`stackctl gate -c stack.toml` runs the daemon in the foreground for debugging;
`stackctl install --prefix /tmp` rehearses everything without touching systemd.

## A real deployment

[`examples/dual3090.toml`](examples/dual3090.toml) is the configuration of the
box this project was born on: 2× RTX 3090, i9-13900K, 128 GB RAM, running

- **Haru-122B** (llama.cpp) as the always-on primary — busy = an open WebSocket on its port;
- **ComfyUI** as a shared tenant — `on_busy` calls `/free` so image models leave VRAM the moment a call starts;
- **MiniMax-H3 video** (ncnn/Vulkan) and **MinerU-Popo** parsing as idle-only tenants;
- **jev GEC/LLM trainings** as nightly jobs;
- **Strata** and **OpenMAIC** as on-demand services that only receive CPU pinning.

Read it as the reference for writing your own; every line is ordinary config,
none of it special-cased.

## Configuration reference

Top-level tables: `[stack] name`, `[cpu] latency_cpus/batch_cpus` (CPU lists for
the slices), `[tune] swappiness`, `[gate] poll_seconds / idle_after_minutes /
state_file`. Then `[[service]]` entries:

```toml
[[service]]
name = "example"
policy = "idle"                 # always | shared | idle | nightly | on-demand
cpu = "batch"                   # latency | batch | omit to leave unpinned
start_cmd = "serve-example"     # gate starts/stops a unit rendered from this
stop_cmd = "systemctl stop stack-example"   # optional override
unit = "existing.service"       # or manage a unit you already have
on_busy = "cmd"                 # hooks fired on gate transitions (shared)
on_idle = "cmd"
windows = ["01:00-08:00"]       # nightly only; midnight-crossing ranges work

[service.busy_probe]            # optional; only on always/shared services
kind = "command"                # command | http | port
cmd = "ss -tnH state established '( sport = :8998 )' | wc -l"
busy_when = "stdout-gt:0"       # exit0 | exit-nonzero | match | stdout-gt:N
                                # http: status | match   port: (open = busy)
```

## Adding your own service

1. Give it a start command (or an existing systemd unit) and a CPU tier.
2. Pick a policy: does it wait for the primary (`idle`), share with hooks
   (`shared`), follow a schedule (`nightly`), or fend for itself (`on-demand`)?
3. If something should block batch work while it runs, add a `busy_probe`.

No code changes. No plugins. That's the whole API.

## Monitor

`stackctl monitor -c stack.toml` serves a dashboard: a gate banner (busy /
idle / who is busy right now), service cards grouped by policy column, and
GPU / RAM / swap / load meters. One static HTML file, zero dependencies,
polling `/api/status` every 5 s.

To keep it up all the time, let the installer own it:

```toml
[monitor]
enabled = true
host = "0.0.0.0"   # or 127.0.0.1 behind a tunnel
port = 8080
```

`stackctl install` then adds a `stack-monitor.service` alongside the gate.

## Tests

```bash
python3 -m unittest discover -s tests
```

## License

MIT — see [LICENSE](LICENSE). 中文说明见 [README-zh.md](README-zh.md).