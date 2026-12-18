#!/usr/bin/env bash
# 纠错回路演示页服务停服：读 pidfile，TERM 一发，等退（8301 studio 同惯例）。
set -euo pipefail
cd "$(dirname "$0")/.."

PIDFILE=${PIDFILE:-.voice-demo/demo.pid}
if [ ! -f "$PIDFILE" ]; then
  echo "无 pidfile（$PIDFILE）——没在跑或从别处起的"
  exit 0
fi
PID=$(cat "$PIDFILE")
if kill -0 "$PID" 2>/dev/null; then
  kill "$PID"
  for i in $(seq 20); do kill -0 "$PID" 2>/dev/null || break; sleep 0.2; done
  kill -0 "$PID" 2>/dev/null && kill -9 "$PID" || true
  echo "voice-demo 停服 pid=$PID"
else
  echo "pidfile 里的 pid=$PID 已不在"
fi
rm -f "$PIDFILE"