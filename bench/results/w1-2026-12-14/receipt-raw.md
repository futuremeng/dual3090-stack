# W1 收据原料（生成于 2026-12-14 12:41:00 +0800）

## 显存采样（窗口后）
0, 21816 MiB, 2359 MiB, 3 %
1, 9344 MiB, 14834 MiB, 0 %

## 主机内存（W1 顺带量：热书层预算参照）
               total        used        free      shared  buff/cache   available
Mem:             125          15          59           0          52         110

## 引擎关键行
(APIServer pid=1717230) INFO 12-14 12:36:33 [api_utils.py:286] non-default args: {'model_tag': '/mnt/data/github/knlora-exp/base-qwen3-8b', 'port': 8123, 'model': '/mnt/data/github/knlora-exp/base-qwen3-8b', 'max_model_len': 16384, 'served_model_name': ['base'], 'gpu_memory_utilization': 0.85, 'enable_prefix_caching': True, 'max_num_batched_tokens': 8192, 'kv_transfer_config': KVTransferConfig(kv_connector='BookKVConnector', engine_id='dada4942-a71e-43ad-a846-84a7712901e0', kv_buffer_device='cuda', kv_role='kv_both', kv_port=14579, kv_connector_extra_config={'root': '/mnt/data/kvs', 'ram_gib': 8}, kv_connector_module_path='bookkv_connector', enable_permute_local_kv=False, kv_load_failure_policy='fail')}
(APIServer pid=1717230) INFO 12-14 12:36:33 [scheduler.py:307] Chunked prefill is enabled with max_num_batched_tokens=8192.
(EngineCore pid=1717651) INFO 12-14 12:37:06 [gpu_worker.py:759] Available KV cache memory: 3.37 GiB
(EngineCore pid=1717651) INFO 12-14 12:37:06 [kv_cache_utils.py:2327] GPU KV cache size: 24,512 tokens, Maximum concurrency for 16,384 tokens per request: 1.50x
(EngineCore pid=1717651) INFO 12-14 12:37:06 [factory.py:62] Creating v1 connector with name: BookKVConnector and engine_id: dada4942-a71e-43ad-a846-84a7712901e0
(EngineCore pid=1717651) INFO 12-14 12:37:15 [core.py:395] init engine (profile, create kv cache, warmup model) took 19.16 s (compilation: 0.48 s)
(EngineCore pid=1717651) INFO 12-14 12:37:15 [factory.py:62] Creating v1 connector with name: BookKVConnector and engine_id: dada4942-a71e-43ad-a846-84a7712901e0

## 连接器测量行（BOOKKV_*）
(EngineCore pid=1717651) INFO 12-14 12:39:09 [bookkv_connector.py:193] BOOKKV_META store req=cmpl-935471b block=5505b0f58c04 tokens=8064
(EngineCore pid=1717651) INFO 12-14 12:39:12 [bookkv_connector.py:369] BOOKKV_DUMP bytes=1189085184 dump_seconds=0.4767
(EngineCore pid=1717651) INFO 12-14 12:39:15 [bookkv_connector.py:193] BOOKKV_META store req=cmpl-8629a55 block=c308cffc3e66 tokens=8064
(EngineCore pid=1717651) INFO 12-14 12:39:18 [bookkv_connector.py:369] BOOKKV_DUMP bytes=1189085184 dump_seconds=0.4864
(EngineCore pid=1717651) INFO 12-14 12:39:18 [bookkv_connector.py:193] BOOKKV_META store req=cmpl-b763e25 block=dcd713034d7d tokens=8064
(EngineCore pid=1717651) INFO 12-14 12:39:20 [bookkv_connector.py:369] BOOKKV_DUMP bytes=1189085184 dump_seconds=0.4793
(EngineCore pid=1717651) INFO 12-14 12:39:20 [bookkv_connector.py:193] BOOKKV_META store req=cmpl-8cae814 block=20641a7a7cc3 tokens=8064
(EngineCore pid=1717651) INFO 12-14 12:39:23 [bookkv_connector.py:369] BOOKKV_DUMP bytes=1189085184 dump_seconds=0.5381
(EngineCore pid=1717651) INFO 12-14 12:39:25 [bookkv_connector.py:154] BOOKKV_META load req=cmpl-9051147 span=8048 segs=1
(EngineCore pid=1717651) INFO 12-14 12:39:25 [bookkv_connector.py:280] BOOKKV_SHAPE kv_layer(save)=(1532, 8, 16, 256) layer.kv_cache(load)=(1532, 8, 16, 256)
(EngineCore pid=1717651) INFO 12-14 12:39:25 [bookkv_connector.py:295] BOOKKV_LOAD req=[1] tokens=8048 bytes=1186725888 seconds=0.2694
(EngineCore pid=1717651) INFO 12-14 12:40:06 [bookkv_connector.py:193] BOOKKV_META store req=cmpl-9da48b8 block=c4c5cfe527a9 tokens=8064
(EngineCore pid=1717651) INFO 12-14 12:40:09 [bookkv_connector.py:369] BOOKKV_DUMP bytes=1189085184 dump_seconds=0.5401
(EngineCore pid=1717651) INFO 12-14 12:40:09 [bookkv_connector.py:193] BOOKKV_META store req=cmpl-95f42ac block=3a677742fcaa tokens=8064
(EngineCore pid=1717651) INFO 12-14 12:40:12 [bookkv_connector.py:369] BOOKKV_DUMP bytes=1189085184 dump_seconds=0.4903
(EngineCore pid=1717651) INFO 12-14 12:40:12 [bookkv_connector.py:193] BOOKKV_META store req=cmpl-b85a2cd block=6dd4596801c5 tokens=8064
(EngineCore pid=1717651) INFO 12-14 12:40:14 [bookkv_connector.py:369] BOOKKV_DUMP bytes=1189085184 dump_seconds=0.5027
(EngineCore pid=1717651) INFO 12-14 12:40:14 [bookkv_connector.py:193] BOOKKV_META store req=cmpl-a549f5f block=f1986ea9dbcc tokens=8064
(EngineCore pid=1717651) INFO 12-14 12:40:18 [bookkv_connector.py:369] BOOKKV_DUMP bytes=1189085184 dump_seconds=1.1287
(EngineCore pid=1717651) INFO 12-14 12:40:20 [bookkv_connector.py:154] BOOKKV_META load req=cmpl-8a4ed4e span=8048 segs=1
(EngineCore pid=1717651) INFO 12-14 12:40:20 [bookkv_connector.py:295] BOOKKV_LOAD req=[522] tokens=8048 bytes=1186725888 seconds=0.1468

## 块目录与 meta 样例
14G	/mnt/data/kvs
{
 "book_id": "w1-bench-book",
 "chunk_index": 0,
 "token_span": [
  0,
  8064
 ],
 "block_size": 16,
 "book_block_tokens": 8064,
 "engine_shape_hash": "514193842d66967ccf56ff5bfafa973e981e1f7bc4e314254ea82adb382ad483",
 "adapter_set_hash": null,
 "kv_dtype": "torch.bfloat16",
 "tp_degree": 1,
 "vllm_version": "0.32.0",
 "created_at": "2026-12-14T12:35:27+0800",
 "producer": "BookKVConnector(W1 skeleton)"
}