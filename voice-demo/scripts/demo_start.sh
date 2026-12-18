#!/usr/bin/env bash
# 纠错回路演示页服务（8406）：静态页 + 结果/录音服务 + 按需重跑管道。
# 零依赖（stdlib only），仓内检出即可跑——不挑 venv。
# 管道脚本 pipeline.py 需 pypinyin（仅重跑端点用到）；页面展示读归档
# 结果 JSON，不需要 pypinyin。
# 用法：bash voice-demo/scripts/demo_start.sh
#   （环境覆盖：PORT=… 端口；DATA=… 录音持久位）
set -euo pipefail
cd "$(dirname "$0")/.."

PORT=${PORT:-8406}
PIDFILE=${PIDFILE:-.voice-demo/demo.pid}
LOG=${LOG:-.voice-demo/demo.log}
mkdir -p "$(dirname "$PIDFILE")"

if [ -f "$PIDFILE" ] && kill -0 "$(cat "$PIDFILE")" 2>/dev/null; then
  echo "voice-demo 已在跑 pid=$(cat "$PIDFILE") 端口=$PORT"
  exit 0
fi

# 端口占用检查：8406 在用时按任务约定顺延（打印占用者，由操作者定夺）
if ss -ltn 2>/dev/null | grep -q ":$PORT "; then
  echo "端口 $PORT 已被占用——顺延或先停占用方：" >&2
  ss -ltnp 2>/dev/null | grep ":$PORT " >&2 || true
  exit 1
fi

# 归档结果缺件时先补跑（首次起服即完整演示态）
if [ ! -f results/guoyu-lesson22.json ]; then
  echo "归档结果缺件——先跑管道（念书课件，约 3–5 分钟）…"
  PORT="$PORT" PYTHONPATH=. python3 pipeline.py --only guoyu-lesson22
fi

PYTHON=${PYTHON:-python3}
DATA=${DATA:-/mnt/data/services/narrative-stack-voice/testdata}
# 演示期 ASR 位：缺省 8403 生产侧车。若 8403 被挤在 GPU0 重载失败，
# 起 8407 侧车（asr_sidecar_start.sh，钉 GPU1）并设
# VOICE_DEMO_ASR=http://127.0.0.1:8407（README 接入点清单）。
VOICE_DEMO_ASR=${VOICE_DEMO_ASR:-http://127.0.0.1:8403}
nohup env VOICE_DEMO_DATA="$DATA" VOICE_DEMO_ASR="$VOICE_DEMO_ASR" \
  "$PYTHON" server.py --port "$PORT" \
  >> "$LOG" 2>&1 &
echo $! > "$PIDFILE"
sleep 0.5
if kill -0 "$(cat "$PIDFILE")" 2>/dev/null; then
  echo "voice-demo 起服 pid=$(cat "$PIDFILE") 端口=$PORT"
  echo "  演示页：http://192.168.1.100:$PORT"
  echo "  日志：  $LOG"
else
  echo "起服失败，看日志：$LOG" >&2
  tail -5 "$LOG" >&2 || true
  rm -f "$PIDFILE"
  exit 1
fi