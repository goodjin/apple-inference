"""Q8_0 类型卡（D02）真模型抽查（D02_RUN_REAL 门控）。

只对 Qwen4-35B-A3B 主模型任取一个 Q8_0 张量，解码其首块，并与「按块布局独立
手算」的期望值逐元素比对（容差 1e-6），验证 gguf/types 的 Q8_0 解码在真实文件
字节上正确。缺模型文件即跳过（不联网、不装、不加载权重、不做推理）。
"""
from __future__ import annotations

import os
import struct
from pathlib import Path

import pytest

from gguf.types import (
    Q8_0_BLOCK_ELEMS,
    Q8_0_BLOCK_SIZE,
    dequantize_row_q8_0,
)

pytestmark = pytest.mark.skipif(
    not os.environ.get("D02_RUN_REAL"), reason="设 D02_RUN_REAL=1 且模型就位才跑 Q8_0 真模型抽查"
)

MODEL_DIR = Path("/Users/good/local-ai/models/qwen4-35b-a3b-gguf")
MAIN_SHARDS = [
    "Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf",
    "Qwen4-35B-A3B-Q4_K_M-00002-of-00003.gguf",
    "Qwen4-35B-A3B-Q4_K_M-00003-of-00003.gguf",
]
# mmproj sidecar 是纯 Q8_0 量化，授权抽查优先用它（只读 mmap 首块 ≤34 字节）。
MMProj = "mmproj-Qwen4-35B-A3B-Q8_0.gguf"

TOL = 1e-6


def _require(paths):
    missing = [str(p) for p in paths if not p.exists()]
    if missing:
        pytest.skip(f"真模型缺文件，跳过：{missing}")


def _hand_decode_first_block(raw: bytes):
    """按 Q8_0 块布局独立手算首块 32 个元素：d=fp16(前2字节)，v=qs[j]*d。"""
    d = struct.unpack_from("<e", raw, 0)[0]
    qs = list(struct.unpack_from("<32b", raw, 2))  # 32 个 int8
    return [q * d for q in qs]


def _pick_first_q8_0(view):
    for t in view.tensors:
        if t.type == "Q8_0" and t.numel >= Q8_0_BLOCK_ELEMS:
            return t
    return None


def test_real_first_q8_0_tensor_first_block():
    from gguf.view import _parse, TensorReader

    # 优先 mmproj Q8_0（授权抽查目标）；缺则回退主模型三分片里的 Q8_0 张量。
    mmproj_path = MODEL_DIR / MMProj
    if mmproj_path.exists():
        view = _parse(mmproj_path)
        src = MMProj
    else:
        _require([MODEL_DIR / s for s in MAIN_SHARDS])
        view = None
        src = None
        for shard in MAIN_SHARDS:
            v = _parse(MODEL_DIR / shard)
            t = _pick_first_q8_0(v)
            if t is not None:
                view, src = v, shard
                break
            v.close()
        if view is None:
            pytest.skip("主模型三分片中未找到 Q8_0 张量（结构可能已变）")

    try:
        t = _pick_first_q8_0(view)
        if t is None:
            pytest.skip(f"{src} 中未找到 Q8_0 张量（结构可能已变）")
        assert t.type_id == 8
        tr = TensorReader(view)
        raw = tr.read_block(t, 0, Q8_0_BLOCK_SIZE)  # 首块 34 字节
        assert len(raw) == Q8_0_BLOCK_SIZE
        decoded = dequantize_row_q8_0(raw, Q8_0_BLOCK_ELEMS)
        expected = _hand_decode_first_block(raw)
        assert len(decoded) == Q8_0_BLOCK_ELEMS
        for i, (got, want) in enumerate(zip(decoded, expected)):
            assert abs(got - want) <= TOL, (src, t.name, i, got, want)
    finally:
        view.close()


def shard_name(t):
    return t.shard or "?"
