#!/usr/bin/env python3
"""W1 正确性 + 页粒度对照。

1) 冷 prefill 与换入后生成必须同 token（save→load 往返无损）：
   新 seed 冷生成 16 token → 3 块垃圾驱逐 → 同 prompt 换入生成 16 token，对账。
2) 页粒度对照：同一目标区间 (a) 整块 8064 换入 (b) 448-token 页分片换入，
   各记换入耗时（GPU 拷贝路径与连接器一致：逐 token 索引对）。
"""
import json
import time
import urllib.request

HOST = "http://127.0.0.1:8123"
BLOCK = 8064
PAGE = 448  # 120 侧 bf16 推导块（35B 混合注意力）；8B 上= 28 个引擎页


def post(path, payload=None):
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(
        HOST + path, data=data,
        headers={"Content-Type": "application/json"},
        method="GET" if data is None else "POST",
    )
    return urllib.request.urlopen(req, timeout=600)


def make_prompt(seed, n):
    base = list(range(1000, 3000))
    return [(base[(i * 7 + seed * 13) % len(base)] + i) % 150000 for i in range(n)][:n]


def gen(prompt_ids, n_tok):
    payload = {"model": "base", "prompt": prompt_ids, "max_tokens": n_tok, "temperature": 0}
    with post("/v1/completions", payload) as r:
        out = json.loads(r.read())
    return [c["token_id"] for c in out["choices"][0]["logprobs"]["tokens"] if False] or \
           out["choices"][0].get("prompt_logprobs") and None or out["choices"][0]["text"]


def gen_ids(prompt_ids, n_tok):
    payload = {"model": "base", "prompt": prompt_ids, "max_tokens": n_tok, "temperature": 0,
               "logprobs": 1}
    t0 = time.perf_counter()
    with post("/v1/completions", payload) as r:
        out = json.loads(r.read())
    dt = time.perf_counter() - t0
    toks = out["choices"][0]["logprobs"]["tokens"]
    return toks, dt


def main():
    seed = int(time.time()) % 100000
    target = make_prompt(seed, BLOCK)
    toks_cold, dt_cold = gen_ids(target, 16)
    print(f"COLD tokens={toks_cold} wall={dt_cold:.4f}")
    for s in (seed + 1, seed + 2, seed + 3):
        gen_ids(make_prompt(s, BLOCK), 1)  # 驱逐
    time.sleep(2)
    toks_warm, dt_warm = gen_ids(target, 16)
    print(f"WARM tokens={toks_warm} wall={dt_warm:.4f}")
    print(f"CORRECTNESS {'PASS' if toks_cold == toks_warm else 'FAIL'}")

    # 页粒度对照：直接量 GPU 拷贝路径（连接器同款逐 token 索引对）
    import torch
    dev = "cuda:0"
    nb, H, bs, C = 1532, 8, 16, 256
    dst = torch.zeros(nb, H, bs, C, dtype=torch.bfloat16, device=dev)
    src_full = torch.randn(BLOCK, H, C, dtype=torch.bfloat16, device=dev)
    for label, n_tok in (("full-8064", BLOCK), ("page-448", PAGE)):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        slot = torch.arange(0, n_tok, device=dev)
        dst[slot // bs, :, slot % bs] = src_full[:n_tok]
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        print(f"PAGE_SWAP {label} tokens={n_tok} gpu_copy_seconds={dt:.5f} "
              f"per_8064_equiv={dt * BLOCK / n_tok:.5f}")
    print("DONE")


if __name__ == "__main__":
    main()