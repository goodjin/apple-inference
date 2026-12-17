"""真模型只读解析冒烟（卡 D01）。

只对 Qwen4-35B-A3B 主模型三分片 + mtp sidecar 各做一次只读解析，验证
gguf/ 在真实文件上工作：张量总数、类型数、层数、偏移零溢出。
缺任一文件即跳过（不联网、不装、不加载权重）。同时把两模型的结构
清单（层数 / 张量数 / 量化类型分布 / KV 摘要）落到 .runs/D01/ 供 D02/D04。
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from gguf import build_sharded_view

pytestmark = pytest.mark.skipif(
    not os.environ.get("D01_RUN_REAL"), reason="设 D01_RUN_REAL=1 且模型就位才跑真模型冒烟"
)

MODEL_DIR = Path("/Users/good/local-ai/models/qwen4-35b-a3b-gguf")
MAIN_SHARDS = [
    "Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf",
    "Qwen4-35B-A3B-Q4_K_M-00002-of-00003.gguf",
    "Qwen4-35B-A3B-Q4_K_M-00003-of-00003.gguf",
]
MTP = "mtp-Qwen4-35B-A3B-Q4_0.gguf"

_RUN_DIR = Path(__file__).resolve().parents[2] / ".runs" / "D01"
_RUN_DIR.mkdir(parents=True, exist_ok=True)


def _require(paths):
    missing = [str(p) for p in paths if not p.exists()]
    if missing:
        pytest.skip(f"真模型缺文件，跳过：{missing}")


def _describe(sv, label):
    return {
        "label": label,
        "n_shards": sv.n_shards,
        "tensor_count": len(sv.tensors),
        "type_count": len(sv.type_counts()),
        "quant_types": sv.type_counts(),
        "layer_ids": sv.layer_ids(),
        "layer_count": len(sv.layer_ids()),
        "kv_summary": sv.kv_summary(),
    }


def test_real_main_three_shards():
    _require([MODEL_DIR / s for s in MAIN_SHARDS])
    sv = build_sharded_view([MODEL_DIR / s for s in MAIN_SHARDS], label="main")
    try:
        d = _describe(sv, "main")
        assert d["tensor_count"] == 882, d["tensor_count"]
        assert d["layer_count"] == 40
        assert d["type_count"] == 5
        assert sv.type_counts() == {"F32": 324, "Q4_K": 120, "IQ4_NL": 1, "Q8_0": 304, "BF16": 133}
        # 三分片零偏移溢出（B02 证据 0 越界）
        assert all(v.overflow == [] for v in sv.views)
        # 主模型无 MTP 张量（MTP 在 sidecar）
        assert all("mtp" not in t.name.lower() and "nextn" not in t.name.lower()
                   for t in sv.tensors)
    finally:
        sv.close()


def test_real_mtp_sidecar():
    _require([MODEL_DIR / MTP])
    sv = build_sharded_view([MODEL_DIR / MTP], label="mtp")
    try:
        d = _describe(sv, "mtp")
        assert d["tensor_count"] == 32, d["tensor_count"]
        assert d["type_count"] == 4
        assert sv.type_counts() == {"Q4_0": 10, "Q8_0": 9, "F32": 11, "BF16": 2}
        assert all(v.overflow == [] for v in sv.views)
    finally:
        sv.close()


def test_write_structure_inventory():
    """把两模型结构清单写进 .runs/D01/（供 D02 拆类型卡、D04 用）。"""
    _require([MODEL_DIR / s for s in MAIN_SHARDS] + [MODEL_DIR / MTP])
    main = build_sharded_view([MODEL_DIR / s for s in MAIN_SHARDS], label="main")
    mtp = build_sharded_view([MODEL_DIR / MTP], label="mtp")
    try:
        inventory = {
            "main": _describe(main, "main"),
            "mtp": _describe(mtp, "mtp"),
            "source": "gguf/ 只读视图，基线 commit 80bfcfb",
        }
    finally:
        main.close()
        mtp.close()
    out = _RUN_DIR / "d01_structure_inventory.json"
    out.write_text(json.dumps(inventory, ensure_ascii=False, indent=2))
    assert out.exists()
