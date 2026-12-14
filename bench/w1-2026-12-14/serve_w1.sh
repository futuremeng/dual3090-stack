#!/bin/bash
# W1 引擎：8B bf16 单卡（GPU0），BookKVConnector 挂 KVConnectorBase_V1
# 用法: ./serve_w1.sh  → 日志 /tmp/w1_engine.log
set -u
cd /mnt/data/services/dual3090-stack
# nvcc 用系统 13.0（torch 2.13 的编译版本），ninja 在 venv 里；
# venv 自带 nvcc 是 13.5，flashinfer JIT 会报 CTK 头不兼容
export CUDA_HOME=/usr/local/cuda
export PATH="/usr/local/cuda/bin:/mnt/data/services/dual3090-stack/.venv-vllm032/bin:$PATH"
export CUDA_VISIBLE_DEVICES=0
export PYTHONPATH=/mnt/data/services/dual3090-stack/bench/w1-2026-12-14
export VLLM_ALLOW_RUNTIME_LORA_UPDATING=1
export VLLM_LOGGING_LEVEL=INFO
LOG=/tmp/w1_engine.log
echo "[$(date '+%F %T')] serve start" >> "$LOG"
exec .venv-vllm032/bin/vllm serve /mnt/data/github/knlora-exp/base-qwen3-8b \
  --served-model-name base \
  --port 8123 \
  --gpu-memory-utilization 0.85 \
  --max-model-len 16384 \
  --enable-prefix-caching \
  --max-num-batched-tokens 8192 \
  --kv-transfer-config '{"kv_connector":"BookKVConnector","kv_role":"kv_both",
    "kv_connector_module_path":"bookkv_connector",
    "kv_connector_extra_config":{"root":"/mnt/data/kvs","ram_gib":8}}'