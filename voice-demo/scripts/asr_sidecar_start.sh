#!/usr/bin/env bash
# 演示期 ASR 侧车（8407）：与 8403 同形同模型（narrative-stack-voice 的
# voice/provider_server.py），钉 GPU1——演示期 8403 被 8100 的 21GB 池
# 挤在 GPU0 余量不足（591 MiB），重载失败；8403 不重启不挪位，演示
# 管道走本侧车（README 接入点清单登记：真源＝8403）。
# 用法：bash voice-demo/scripts/asr_sidecar_start.sh
#   （环境覆盖：GPU=… 卡号；PORT=… 端口）
set -euo pipefail
REPO=${REPO:-/mnt/data/services/narrative-stack-voice}
GPU=${GPU:-1}
PORT=${PORT:-8407}
PIDFILE=${PIDFILE:-/tmp/voice-demo-asr-sidecar.pid}
LOG=${LOG:-$REPO/logs-asr-demo.log}

if [ -f "$PIDFILE" ] && kill -0 "$(cat "$PIDFILE")" 2>/dev/null; then
  echo "ASR 侧车已在跑 pid=$(cat "$PIDFILE") 端口=$PORT"
  exit 0
fi
cd "$REPO"
CUDA_VISIBLE_DEVICES="$GPU" setsid nohup .venv/bin/python \
  voice/provider_server.py --kind asr --port "$PORT" \
  >> "$LOG" 2>&1 < /dev/null &
echo $! > "$PIDFILE"
sleep 2
if kill -0 "$(cat "$PIDFILE")" 2>/dev/null; then
  echo "ASR 侧车起服 pid=$(cat "$PIDFILE") 端口=$PORT 卡=$GPU"
  echo "  首问装载约 20s（on-demand 语义同 8403）；日志：$LOG"
else
  echo "起服失败，看日志：$LOG" >&2
  exit 1
fi