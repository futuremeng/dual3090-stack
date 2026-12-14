# BookKVConnector — 最小骨架（W1 测量窗用，2026-12-14）
# 设计文档 notes/lora-kv-hybrid-design.md §4.3/§7.2 的第一次落地：
#   块级 save/load + 内容寻址落 NVMe + 主机 RAM 热层（LRU）。
# 挂在 KVConnectorBase_V1 上（0.32 两平台同形 API），经 kv_connector_module_path
# 外部模块路径注册，不动 vllm 包体。
# 测量点：BOOKKV_DUMP / BOOKKV_LOAD 两行日志 = 写盘与换入的墙钟。
import hashlib
import json
import os
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import torch

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.forward_context import ForwardContext
    from vllm.v1.core.kv_cache_manager import KVCacheBlocks
    from vllm.v1.kv_cache_interface import KVCacheConfig
    from vllm.v1.request import Request
    from vllm.v1.core.sched.output import SchedulerOutput

from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorBase_V1,
    KVConnectorMetadata,
    KVConnectorRole,
    SupportsHMA,
)
from vllm.logger import init_logger

# 挂在 vllm 日志树下，否则 INFO 行被引擎日志配置过滤
logger = init_logger("vllm.distributed.kv_transfer.bookkv_connector")

try:
    import safetensors.torch as st
except ImportError:  # safetensors 随 torch 栈总在
    st = None  # type: ignore


def _sha256(*parts: Any) -> str:
    h = hashlib.sha256()
    for p in parts:
        h.update(repr(p).encode())
        h.update(b"\x1f")
    return h.hexdigest()


@dataclass
class BookReqMeta:
    token_ids: list[int]
    block_ids: list[int]
    block_size: int
    is_store: bool
    book_block_hash: str | None  # store 时的块键
    span_start: int  # 该请求在书里的 token 起点（store 路径）


@dataclass
class BookKVConnectorMetadata(KVConnectorMetadata):
    requests: list[BookReqMeta] = field(default_factory=list)


class BookKVConnector(KVConnectorBase_V1, SupportsHMA):
    """块级 KV 存取：8064-token 书块 → 内容寻址文件（NVMe）+ RAM 热层。"""

    BOOK_BLOCK_TOKENS = 8064  # 设计文档 §4.2：对 448/896/16 都整除

    def __init__(
        self,
        vllm_config: "VllmConfig",
        role: KVConnectorRole,
        kv_cache_config: "KVCacheConfig",
    ):
        super().__init__(
            vllm_config=vllm_config,
            role=role,
            kv_cache_config=kv_cache_config,
        )
        self._block_size = vllm_config.cache_config.block_size
        self._root = self._kv_transfer_config.get_from_extra_config(
            "root", "/mnt/data/kvs"
        )
        self._ram_gib = float(
            self._kv_transfer_config.get_from_extra_config("ram_gib", 8)
        )
        # 引擎形状哈希（§4.3 meta 字段）
        mc = vllm_config.model_config
        self._shape_hash = _sha256(
            getattr(mc, "model", None),
            getattr(mc, "dtype", None),
            vllm_config.cache_config.block_size,
            getattr(kv_cache_config, "num_blocks", None),
            __import__("vllm").__version__,
        )
        # 调度器侧状态
        self._requests_need_load: dict[str, "Request"] = {}
        self._saved_hashes: set[str] = set()  # 本进程已落盘的块键（去重免费）
        # worker 侧状态
        self._ram_lru: "OrderedDict[str, dict[str, torch.Tensor]]" = OrderedDict()
        self._ram_bytes = 0
        # 测量
        self._dump_seconds = 0.0
        self._dump_bytes = 0
        self._load_seconds = 0.0
        self._load_bytes = 0
        self._pending_meta: dict[str, dict] = {}

    # ---- 路径 ----
    def _block_dir(self, block_hash: str) -> str:
        return os.path.join(self._root, "blocks", self._shape_hash, block_hash)

    def _book_block_hash(self, token_ids: list[int], span_start: int) -> str:
        # 内容寻址：8064 token 原文 + 书内 token 起点
        return _sha256(tuple(token_ids[: self.BOOK_BLOCK_TOKENS]), span_start)

    # ---- 命中分段（调度器与 worker 同一套规则）----
    def _match_segments(
        self, token_ids: list[int], limit: int
    ) -> list[tuple[str, int, int]]:
        """连续命中的书块分段 [(block_hash, token_start, token_len), ...]。

        尾段允许部分命中（骨架期从简：只允许最后一个在盘上的块截短）。
        """
        segs: list[tuple[str, int, int]] = []
        i = 0
        while i * self.BOOK_BLOCK_TOKENS < limit:
            start = i * self.BOOK_BLOCK_TOKENS
            end = min(start + self.BOOK_BLOCK_TOKENS, limit)
            bh = self._book_block_hash(token_ids, start)
            if not os.path.isdir(self._block_dir(bh)):
                break
            segs.append((bh, start, end - start))
            i += 1
        return segs

    # ---- 调度器侧 ----
    def get_num_new_matched_tokens(
        self, request: "Request", num_computed_tokens: int
    ) -> tuple[int | None, bool]:
        token_ids = request.prompt_token_ids or []
        if not token_ids:
            return 0, False
        # 与块边界对齐的可查前缀（沿用 ExampleConnector 的 -1 约定）
        checkable = (len(token_ids) - 1) // self._block_size * self._block_size
        if checkable <= num_computed_tokens:
            return 0, False
        segs = self._match_segments(token_ids, checkable)
        span = segs[-1][1] + segs[-1][2] if segs else 0
        if span <= num_computed_tokens:
            return 0, False
        self._requests_need_load[request.request_id] = request
        logger.info(
            "BOOKKV_META load req=%s span=%d segs=%d",
            request.request_id[:12],
            span,
            len(segs),
        )
        return span - num_computed_tokens, False

    def update_state_after_alloc(
        self, request: "Request", blocks: "KVCacheBlocks", num_external_tokens: int
    ) -> None:
        if num_external_tokens > 0:
            self._requests_need_load[request.request_id] = request

    def build_connector_meta(
        self, scheduler_output: "SchedulerOutput"
    ) -> KVConnectorMetadata:
        meta = BookKVConnectorMetadata()
        for new_req in scheduler_output.scheduled_new_reqs:
            token_ids = list(new_req.prompt_token_ids or [])
            block_ids = list(new_req.block_ids[0])
            if new_req.req_id in self._requests_need_load:
                self._requests_need_load.pop(new_req.req_id, None)
                meta.requests.append(
                    BookReqMeta(
                        token_ids=token_ids,
                        block_ids=block_ids,
                        block_size=self._block_size,
                        is_store=False,
                        book_block_hash=None,
                        span_start=0,
                    )
                )
            elif len(token_ids) >= self._block_size:
                # 冷块 → 存。整块对齐部分进库；去重键命中则跳过。
                bh = self._book_block_hash(token_ids, 0)
                if bh in self._saved_hashes or os.path.isdir(self._block_dir(bh)):
                    continue
                self._saved_hashes.add(bh)
                logger.info(
                    "BOOKKV_META store req=%s block=%s tokens=%d",
                    new_req.req_id[:12],
                    bh[:12],
                    len(token_ids),
                )
                meta.requests.append(
                    BookReqMeta(
                        token_ids=token_ids,
                        block_ids=block_ids,
                        block_size=self._block_size,
                        is_store=True,
                        book_block_hash=bh,
                        span_start=0,
                    )
                )
        return meta

    def request_finished(
        self, request: "Request", block_ids: list[list[int]]
    ) -> tuple[bool, dict[str, Any] | None]:
        self._requests_need_load.pop(request.request_id, None)
        return False, None

    def request_finished_all_groups(
        self, request: "Request", block_ids: tuple[list[int], ...]
    ) -> tuple[bool, dict[str, Any] | None]:
        self._requests_need_load.pop(request.request_id, None)
        return False, None

    # ---- worker 侧 ----
    def _ram_put(self, bh: str, layers: dict[str, torch.Tensor]) -> None:
        nbytes = sum(t.numel() * t.element_size() for t in layers.values())
        self._ram_lru[bh] = layers
        self._ram_lru.move_to_end(bh)
        self._ram_bytes += nbytes
        budget = self._ram_gib * (1 << 30)
        while self._ram_bytes > budget and len(self._ram_lru) > 1:
            _, evicted = self._ram_lru.popitem(last=False)
            self._ram_bytes -= sum(
                t.numel() * t.element_size() for t in evicted.values()
            )

    def _ram_get(self, bh: str) -> dict[str, torch.Tensor] | None:
        layers = self._ram_lru.get(bh)
        if layers is not None:
            self._ram_lru.move_to_end(bh)
        return layers

    def _disk_get(self, bh: str, layer_names: list[str]) -> dict[str, torch.Tensor]:
        d = self._block_dir(bh)
        out = {}
        for name in layer_names:
            out[name] = st.load_file(os.path.join(d, f"attn-{name}.safetensors"))["kv"]
        return out

    def start_load_kv(self, forward_context: "ForwardContext", **kwargs: Any) -> None:
        metadata: BookKVConnectorMetadata = self._get_connector_metadata()
        attn_metadata = forward_context.attn_metadata
        if attn_metadata is None:
            return
        for req in metadata.requests:
            if req.is_store:
                continue
            t0 = time.perf_counter()
            # 分段规则与调度器侧同一套（尾段截短）
            checkable = (len(req.token_ids) - 1) // self._block_size * self._block_size
            segs = self._match_segments(req.token_ids, checkable)
            total_bytes = 0
            loaded_tokens = 0
            for bh, start_tok, seg_len in segs:
                layers = self._ram_get(bh)
                if layers is None:
                    layers = {}
                    for name, layer in forward_context.no_compile_layers.items():
                        if getattr(layer, "kv_cache", None) is None:
                            continue
                        layers[name] = self._disk_get(bh, [name])[name]
                    self._ram_put(bh, layers)
                for name, kv_block in layers.items():
                    layer = forward_context.no_compile_layers.get(name)
                    if layer is None or getattr(layer, "kv_cache", None) is None:
                        continue
                    dst = layer.kv_cache
                    src = kv_block[start_tok : start_tok + seg_len]  # [n_tok,2,H,D]
                    src = src.to(dst.device, non_blocking=True)
                    if not hasattr(self, "_shape_logged"):
                        logger.info(
                            "BOOKKV_SHAPE kv_layer(save)=%s layer.kv_cache(load)=%s",
                            getattr(self, "_save_shape", None),
                            tuple(dst.shape),
                        )
                        self._shape_logged = True
                    # 逐 token 索引对（与 ExampleConnector 同构，不假设维序）：
                    # dst[slot//bs, :, slot%bs] 视图 = [n_tok, 2, H, D]
                    slot = torch.arange(start_tok, start_tok + seg_len, device=dst.device)
                    dst[slot // self._block_size, :, slot % self._block_size] = src
                    total_bytes += src.numel() * src.element_size()
                loaded_tokens += seg_len
            dt = time.perf_counter() - t0
            self._load_seconds += dt
            self._load_bytes += total_bytes
            logger.info(
                "BOOKKV_LOAD req=%s tokens=%d bytes=%d seconds=%.4f",
                req.block_ids[:1],
                loaded_tokens,
                total_bytes,
                dt,
            )

    def wait_for_layer_load(self, layer_name: str) -> None:
        return

    def save_kv_layer(
        self,
        layer_name: str,
        kv_layer: torch.Tensor,
        attn_metadata: Any,
        **kwargs: Any,
    ) -> None:
        metadata: BookKVConnectorMetadata = self._get_connector_metadata()
        stores = [r for r in metadata.requests if r.is_store and r.book_block_hash]
        if not stores:
            return
        req = stores[0]
        bh = req.book_block_hash
        block_idxs = torch.tensor(req.block_ids, dtype=torch.long)
        offsets = torch.arange(self._block_size)
        slot_mapping = (
            offsets.reshape(1, -1) + block_idxs.reshape(-1, 1) * self._block_size
        ).flatten()
        n_tok = min(len(req.token_ids), len(slot_mapping))
        slot_mapping = slot_mapping[: n_tok // self._block_size * self._block_size]
        block_idxs = slot_mapping // self._block_size
        offs = slot_mapping % self._block_size
        if not hasattr(self, "_save_shape"):
            self._save_shape = tuple(kv_layer.shape)
        kv = kv_layer[block_idxs, :, offs]  # [n_tok, 2, H, D]
        t0 = time.perf_counter()
        kv_cpu = kv.detach().cpu()
        d = self._block_dir(bh)
        os.makedirs(d, exist_ok=True)
        st.save_file({"kv": kv_cpu}, os.path.join(d, f"attn-{layer_name}.safetensors"))
        self._pending_meta[bh] = {"req": req, "dtype": str(kv_layer.dtype), "n_tok": n_tok}
        self._dump_bytes += kv.numel() * kv.element_size()
        self._dump_seconds += time.perf_counter() - t0

    def _write_meta(self, bh: str, meta_in: dict) -> None:
        req: "BookReqMeta" = meta_in["req"]
        n_tok = meta_in["n_tok"]
        meta = {
            "book_id": "w1-bench-book",
            "chunk_index": 0,
            "token_span": [0, n_tok],
            "block_size": self._block_size,
            "book_block_tokens": self.BOOK_BLOCK_TOKENS,
            "engine_shape_hash": self._shape_hash,
            "adapter_set_hash": None,
            "kv_dtype": meta_in["dtype"],
            "tp_degree": 1,
            "vllm_version": __import__("vllm").__version__,
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "producer": "BookKVConnector(W1 skeleton)",
        }
        d = self._block_dir(bh)
        with open(os.path.join(d, "meta.json"), "w") as f:
            json.dump(meta, f, ensure_ascii=False, indent=1)

    def wait_for_save(self) -> None:
        for bh, payload in self._pending_meta.items():
            try:
                self._write_meta(bh, payload)
            except Exception as e:  # 骨架期：meta 写失败不拦块
                logger.warning("BOOKKV meta write failed for %s: %s", bh[:12], e)
        self._pending_meta.clear()
        if self._dump_seconds > 0 or self._dump_bytes > 0:
            logger.info(
                "BOOKKV_DUMP bytes=%d dump_seconds=%.4f",
                self._dump_bytes,
                self._dump_seconds,
            )
            self._dump_seconds = 0.0
            self._dump_bytes = 0

    def shutdown(self) -> None:
        self._ram_lru.clear()