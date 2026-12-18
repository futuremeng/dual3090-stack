#!/usr/bin/env bash
# 纠错回路演示页服务状态：pidfile 在否、端口在听否、归档结果在否。
set -euo pipefail
cd "$(dirname "$0")/.."

PIDFILE=${PIDFILE:-.voice-demo/demo.pid}
PORT=${PORT:-8406}

if [ -f "$PIDFILE" ] && kill -0 "$(cat "$PIDFILE")" 2>/dev/null; then
  echo "服务：在跑 pid=$(cat "$PIDFILE")"
else
  echo "服务：未跑（无有效 pidfile）"
fi
ss -ltn 2>/dev/null | grep ":$PORT " && echo "端口：$PORT 在听" \
  || echo "端口：$PORT 未在听"
for f in results/*.json; do
  [ -e "$f" ] || { echo "归档：无"; continue; }
  echo "归档：$f（$(python3 -c "import json,sys; r=json.load(open('$f')); print(r.get('generated_at','?'))" 2>/dev/null || echo 读取失败)）"
done