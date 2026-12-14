#!/usr/bin/env python3
"""W1 测量：8064-token 块 prefill→dump→驱逐→换入环 + 页粒度对照。

三门槛（设计文档 §11 W1）：
  ① 换入 ≤ 0.3 s/块   ② 写盘 ≤ 3 s   ③ 换入后 TTFT ≤ 0.3 s
另：引擎日志块大小（8064 裁判）、KV 单价对照 §4.4、页粒度部分换入对照。
所有数字打 stdout 行，抄进收据。
"""
import json
import time
import urllib.request

HOST = "http://127.0.0.1:8123"
BLOCK = 8064


def post(path, payload=None):
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(
        HOST + path,
        data=data,
        headers={"Content-Type": "application/json"},
        method="GET" if data is None else "POST",
    )
    return urllib.request.urlopen(req, timeout=600)


def make_prompt(seed: int, n_tokens: int) -> list[int]:
    """确定性 prompt：重复词表 + seed 偏移，token 数精确 n_tokens。"""
    base = list(range(1000, 1000 + 2000))  # 确定性 token 段
    out = [(base[(i * 7 + seed * 13) % len(base)] + i) % 150000 for i in range(n_tokens)]
    return out[:n_tokens]


def completion(prompt_ids, max_tokens=1, stream=False):
    payload = {
        "model": "base",
        "prompt": prompt_ids,
        "max_tokens": max_tokens,
        "temperature": 0,
        "stream": stream,
    }
    t0 = time.perf_counter()
    r = post("/v1/completions", payload)
    if stream:
        first_tok = None
        for line in r:
            if line.startswith(b"data: ") and b'"choices"' in line:
                first_tok = time.perf_counter() - t0
                break
        r.read()
        return {"ttft": first_tok, "total": time.perf_counter() - t0}
    r.read()
    return {"ttft": None, "total": time.perf_counter() - t0}


def main():
    n = BLOCK
    # 前置：/v1/models（收据行）
    with post("/v1/models") as r:
        models = json.loads(r.read())
    print("MODELS", [m["id"] for m in models.get("data", [])])

    # 每次运行用新 seed：冷 prefill 不被引擎 prefix cache 污染
    run_seed = int(time.time()) % 100000
    target = make_prompt(run_seed, n)
    print(f"RUN_SEED {run_seed} tokens={n}")
    print("STEP cold-prefill")
    cold = completion(target, stream=True)
    print(f"COLD_TTFT {cold['ttft']:.4f} cold_total {cold['total']:.4f}")

    # 等 dump 落盘
    print("STEP wait-for-dump")
    time.sleep(3)

    # 驱逐：3 个不同的 8064 块把目标挤出引擎 KV 池（21360 token 池，
    # 目标 504 块 + 2 块垃圾 = 1512 块 > 1335 块容量）
    for seed in (run_seed + 1, run_seed + 2, run_seed + 3):
        junk = make_prompt(seed, n)
        t = completion(junk, stream=True)
        print(f"JUNK seed={seed} cold_ttft={t['ttft']:.4f} total={t['total']:.4f}")
    time.sleep(2)

    print("STEP reload (换入环：盘/RAM → 显存，首次为 NVMe 读)")
    warm = completion(target, stream=True)
    print(f"WARM_TTFT {warm['ttft']:.4f} warm_total {warm['total']:.4f}")

    print("STEP repeat (RAM 热层命中)")
    warm2 = completion(target, stream=True)
    print(f"WARM2_TTFT {warm2['ttft']:.4f} warm2_total {warm2['total']:.4f}")

    print("DONE")


if __name__ == "__main__":
    main()