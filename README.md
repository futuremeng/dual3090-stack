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
the slices), `## Fragments and calibration

As the stack grows, adding a service should not mean editing the monolith:

```toml
[include]
dir = "services.d"      # relative to the main config; each *.toml holds [[service]] blocks
```

Fragments validate identically; a name collision is an error, not a shadow.
`vram_gib` is a declaration and reality drifts — the monitor card and
`stackctl check` (when the machine is measurable) warn once measured usage
has drifted more than 1.5x from declared: under-declaration admits jobs that
don't fit; over-declaration leaves capacity idle.

[tune] swappiness`, `[gate] poll_seconds / idle_after_minutes /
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
gpus = "0,1"                    # or [0, 1]; omitted = every card (served services);
instances = 2                    # optional: multi-instance — renders stack-<name>-0/1
port_base = 8188                 # port template base: {port} = port_base + instance

# Multi-instance: the {instance} / {port} templates may appear in start_cmd,
# stop_cmd, on_busy, on_idle, unit, and every dispatch address/command. One
# queue feeds all instances; dispatch balances per instance (the cap stays
# max_parallel per clone); the job record carries instance for audit.
                               # "auto" = per-job placement onto the roomiest card
vram_gib = 12                   # optional: declared working footprint; with windows it
                                # becomes a reservation (see below)

# Reservation by declaration: a temporary training run that wants VRAM held
# aside in a window writes one block — while the window is open and the
# service lies down, that share is deducted from placement headroom per card;
# once it actually runs there is no double-count (the measurement already has
# it), and eviction never treats the paper reservation as a tenant.
[[service]]
name = "train-reserve"
policy = "nightly"
windows = ["22:00-06:00"]          # daily recursion; a date prefix reserves
                                  # exactly one night:
                                  # windows = ["2026-12-10 22:00-06:00"]
gpus = "1"
vram_gib = 12                     # no start_cmd needed: pure reservation;
                                  # with one, it also really runs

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

## Unified endpoint: the gateway

`stackctl serve` is the monitor **plus** a job gateway on one port. Declare a
service as callable and it becomes an endpoint:

```toml
[service.metrics]                    # optional live number on the card
url = "http://127.0.0.1:8188/queue"
queue_path = "queue_pending"         # list length = depth
label = "queued"

[service.relations]                  # documented coexistence, shown on the card
coexists_with = "haru"
note = "models stay in 128 GB RAM; /free yields VRAM when a call starts"

[service.serve]
when = "any"           # "any" = always dispatchable; "idle" = only when the gate says idle
avg_job_seconds = 60   # seed for the ETA; refined by measurement (EWMA)
max_parallel = 1
min_free_gib = 16       # optional: VRAM admission — free VRAM needed on ONE card
                        # (any declared card may satisfy it) before a job
                        # dispatches; a splittable model declares
                        # min_free_gib_total instead (sum across its cards);
                        # both may be declared — then both must hold.
                        # When short, idle co-tenants on the same GPUs
                        # are evicted (on_busy → stop_cmd → stop unit) and restored
                        # automatically once every queue drains
idle_unload_seconds = 60 # optional: backup duty — once the queues have been quiet
                        # this long the service stops itself and hands the card
                        # back; it cold-starts again on the next job
# Residents (policy = "always" / "shared") also self-heal: a deploy restart
# forgets eviction bookkeeping, and a down Haru is a wound the tick loop closes.

[service.dispatch]
kind = "http"                     # or "command" for shell jobs
cmd = ""                          # command: payload arrives on stdin, exit 0 = success
url = "http://127.0.0.1:8188/prompt"   # http: payload is POSTed here
id_field = "prompt_id"                # field holding the remote job id
done_url = "http://127.0.0.1:8188/history/{id}"
done_match = "\"status_str\": \"success\""
fail_match = "error"
# cold start (optional): if the unit is not active, run start_cmd, then poll
# ready_url until it answers before dispatching. A job whose service never
# comes up within ready_timeout seconds fails with a clear reason.
start_cmd = "systemctl --user start stack-comfyui"
ready_url = "http://127.0.0.1:8188/system_stats"
# optional: require a substring in the body before considering it ready
ready_match = '"loaded": true'
ready_timeout = 600
```

Then everything goes through one port — queue, position, and ETA included:

```bash
curl -X POST http://HOST:8080/v1/jobs -d '{"service": "comfyui", "payload": {"prompt": {...}}}'
# {"job_id": "f2095...", "state": "queued", "position": 0, "eta_seconds": 0.0, ...}

curl http://HOST:8080/v1/jobs/f2095c5dbfa7     # state: queued|running|done|failed
                                               # eta_seconds counts down for running jobs
curl -X DELETE http://HOST:8080/v1/jobs/f2095c5dbfa7   # cancel while queued
curl http://HOST:8080/v1/plan?service=comfyui # negotiate first: admit | behind | next
```

Services negotiate instead of preempting blindly. A `GET /v1/plan` answers
before you owe the box a job: `admit` is `now`, `evicts:<names>`, `waits:<name>`
(a tenant genuinely working), or `deferred:<service>` (its reservation window
is open and has work); `behind` counts the requests still owed, `eta_seconds`
the projected wait, and `next` tells you whether to send the following one or
hold. A `POST /v1/jobs` folds the same verdict into its 202.

The window comes from config — `[service.serve] window = "01:00-08:00"` —
and only defers strangers while its own queue is non-empty; may or may not
cross midnight.

Per-service queues dispatch FIFO; an `idle` service simply waits for a quiet
gate. Every finished job updates the ETA estimate from its measured runtime.
Jobs live in memory only — a restart empties the queues.

```toml
[serve]
enabled = true
host = "0.0.0.0"
port = 8080
tick_seconds = 2.0
```

`stackctl install` adds a `stack-serve.service`; when `[serve]` is enabled it
supersedes the standalone `stack-monitor.service` on the port.

## Tests

```bash
python3 -m unittest discover -s tests
```

## License

MIT — see [LICENSE](LICENSE). 中文说明见 [README-zh.md](README-zh.md).