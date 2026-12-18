"""ModelSpec 真模型绑定冒烟（卡 D04）。

对 Qwen4-35B-A3B 主模型三分片 + mtp sidecar 各做一次只读 spec 绑定，
验证：层数（主 40 / mtp 1）、张量覆盖（主 882 / mtp 32，逐张量绑定不重不漏）、
必需张量集与维度顺序在真实文件上工作。

缺任一文件即跳过（不联网、不装、不加载权重）。同时把 spec 绑定结论落到
.runs/D04/ 供复查看。
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from gguf import build_model_spec, build_mtp_spec

pytestmark = pytest.mark.skipif(
    not os.environ.get("D04_RUN_REAL"), reason="设 D04_RUN_REAL=1 且模型就位才跑真模型 spec 绑定"
)

MODEL_DIR = Path("/Users/good/local-ai/models/qwen4-35b-a3b-gguf")
MAIN_SHARDS = [
    "Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf",
    "Qwen4-35B-A3B-Q4_K_M-00002-of-00003.gguf",
    "Qwen4-35B-A3B-Q4_K_M-00003-of-00003.gguf",
]
MTP = "mtp-Qwen4-35B-A3B-Q4_0.gguf"

_RUN_DIR = Path(__file__).resolve().parents[2] / ".runs" / "D04"
_RUN_DIR.mkdir(parents=True, exist_ok=True)


def _require(paths):
    missing = [str(p) for p in paths if not p.exists()]
    if missing:
        pytest.skip(f"真模型缺文件，跳过：{missing}")


def _spec_summary(spec, label, view=None):
    summary = {
        "label": spec.label,
        "layer_count": spec.layer_count,
        "bound_count": spec.bound_count,
        "unbound": spec.unbound,
        "global_tensor_count": len(spec.global_slots),
        "layer_kinds": {str(ls.layer): str(ls.kind) for ls in spec.layers},
        # 每层槽位数（可核对张量覆盖）
        "layer_slot_counts": {str(ls.layer): len(ls.slots) for ls in spec.layers},
    }
    if view is None:
        return summary

    # HC 维度交叉校验结论：hc 数 / low_rank 直接读模型头 KV（第一分片），
    # hc_fused / hc_dim / n_embd 从绑定张量的 dims 独立读出——期望值由测试
    # 手算（hc_dim = hc数×n_embd；hc_fused = low_rank + hc数），不走 spec
    # 内部推导。
    views = getattr(view, "views", None)
    kv0 = (views[0].kv if views else getattr(view, "kv", {})) or {}

    def _kv_int(key):
        v = kv0.get(key)
        try:
            return int(v) if v is not None else None
        except (TypeError, ValueError):
            return None

    def _bound_dim(suffix, dim_index):
        for name, entry in spec.bindings.items():
            if name.endswith(suffix):
                return int(entry.dims[dim_index])
        return None

    kv_count = _kv_int("qwen4exp.hyper_connection.count")
    kv_low_rank = _kv_int("qwen4exp.hyper_connection.low_rank")
    n_embd = _bound_dim("token_embd.weight", 0)
    hc_dim = _bound_dim("hc_attn_norm.weight", 0)
    hc_fused = _bound_dim("hc_attn_down_inject.weight", 1)
    summary["hyper_connection"] = {
        "kv_keys": ["qwen4exp.hyper_connection.count",
                    "qwen4exp.hyper_connection.low_rank"],
        "kv_count": kv_count,
        "kv_low_rank": kv_low_rank,
        "hc_fused": hc_fused,
        "hc_dim": hc_dim,
        "n_embd": n_embd,
        "expect_hc_dim": (kv_count * n_embd
                          if kv_count is not None and n_embd is not None else None),
        "expect_hc_fused": (kv_low_rank + kv_count
                            if kv_low_rank is not None and kv_count is not None
                            else None),
        "hc_dim_ok": (hc_dim == kv_count * n_embd
                      if None not in (hc_dim, kv_count, n_embd) else None),
        "hc_fused_ok": (hc_fused == kv_low_rank + kv_count
                        if None not in (hc_fused, kv_low_rank, kv_count) else None),
    }
    return summary


def test_real_main_spec_binding():
    """主模型 40 层 spec 全量绑定：882 张量逐张量绑死，无遗漏无多余。"""
    _require([MODEL_DIR / s for s in MAIN_SHARDS])
    from gguf import build_sharded_view
    sv = build_sharded_view([MODEL_DIR / s for s in MAIN_SHARDS], label="main")
    try:
        spec = build_model_spec(sv, label="main", expect_layer_count=40)
        # 张量覆盖：882 张量全部绑定（不重不漏）
        assert spec.bound_count == 882, spec.bound_count
        assert spec.unbound == [], spec.unbound[:5]
        # 层数 40，层型分布与 D01 一致：
        #   SSM 29 层（0,2,4,5,6,8,9,10,12,13,14,16,17,18,20,21,22,24,25,26,
        #             28,29,30,32,33,34,36,37,38）
        #   PLE 1 层（1）
        #   ATTENTION 10 层（3,7,11,15,19,23,27,31,35,39）
        from gguf import LayerKind
        kinds = [ls.kind for ls in spec.layers]
        assert kinds.count(LayerKind.SSM) == 29
        assert kinds.count(LayerKind.PLE) == 1
        assert kinds.count(LayerKind.ATTENTION) == 10
        assert spec.layers[1].kind == LayerKind.PLE
        # 全局张量 6 张全绑上
        assert len(spec.global_slots) == 6
    finally:
        sv.close()


def test_real_mtp_spec_binding():
    """MTP sidecar（blk.40.nextn.*）spec 绑定：32 张量全量覆盖。"""
    _require([MODEL_DIR / MTP])
    from gguf import build_sharded_view
    sv = build_sharded_view([MODEL_DIR / MTP], label="mtp")
    try:
        spec = build_mtp_spec(sv, label="mtp")
        # 32 张量全部绑定（30 层张量 + output/token_embd 2 全局）
        assert spec.bound_count == 32, spec.bound_count
        assert spec.unbound == [], spec.unbound[:5]
        assert spec.layers[0].layer == 40
        # nextn 张量都绑上了
        assert "blk.40.nextn.eh_proj.weight" in spec.bindings
        assert "blk.40.nextn.hc_head_norm.weight" in spec.bindings
    finally:
        sv.close()


def test_write_spec_binding_report():
    """把两模型 spec 绑定结论写进 .runs/D04/（供复查看 / D05 用）。"""
    _require([MODEL_DIR / s for s in MAIN_SHARDS] + [MODEL_DIR / MTP])
    from gguf import build_sharded_view
    main = build_sharded_view([MODEL_DIR / s for s in MAIN_SHARDS], label="main")
    mtp = build_sharded_view([MODEL_DIR / MTP], label="mtp")
    try:
        ms = build_model_spec(main, label="main", expect_layer_count=40)
        ps = build_mtp_spec(mtp, label="mtp")
        report = {
            "main": _spec_summary(ms, "main", view=main),
            "mtp": _spec_summary(ps, "mtp", view=mtp),
            "source": "gguf/ 只读视图 + ModelSpec 绑定，基线 commit a3ff405",
        }
    finally:
        main.close()
        mtp.close()
    out = _RUN_DIR / "d04_spec_binding.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2))
    assert out.exists()
    assert report["main"]["bound_count"] == 882
    assert report["mtp"]["bound_count"] == 32
    # HC 交叉校验结论（真模型实测：KV count=4、low_rank=256；手算期望
    # hc_dim = 4×2048 = 8192、hc_fused = 256+4 = 260）
    hc = report["main"]["hyper_connection"]
    assert hc["kv_count"] == 4 and hc["kv_low_rank"] == 256, hc
    assert hc["n_embd"] == 2048 and hc["hc_dim"] == 8192, hc
    assert hc["hc_fused"] == 260, hc
    assert hc["expect_hc_dim"] == 8192 and hc["expect_hc_fused"] == 260, hc
    assert hc["hc_dim_ok"] is True and hc["hc_fused_ok"] is True, hc


# ---------------------------------------------------------------------------
# qwen3 真小模型（D-qwen3-spec.01）：MNN-Pocket-0.3B-Instruct-Q4_1.gguf
# 310 张量 = 28 层 × 11 槽位 + 2 全局（token_embd / output_norm）；
# 没有 output.weight（qwen3 可选全局缺省，不报错不绑定）。
# ---------------------------------------------------------------------------

Q3_SMALL = Path(
    "/Users/good/local-ai/models/mnn-pocket-0.3b-gguf/"
    "MNN-Pocket-0.3B-Instruct-Q4_1.gguf"
)


def test_real_qwen3_small_spec_binding():
    """小模型（general.architecture=qwen3）spec 全量绑定：310 张量不重不漏。"""
    _require([Q3_SMALL])
    from gguf import build_sharded_view, LayerKind

    sv = build_sharded_view([Q3_SMALL], label="qwen3-small")
    try:
        spec = build_model_spec(sv, label="qwen3-small", expect_layer_count=28)
        # 覆盖：310 张量全部绑定（28×11 层内 + 2 全局），unbound 空
        assert spec.bound_count == 310, spec.bound_count
        assert spec.unbound == [], spec.unbound[:5]
        # 层型：28 层全是 ATTENTION（稠密布局，无 SSM/PLE）
        kinds = [ls.kind for ls in spec.layers]
        assert kinds.count(LayerKind.ATTENTION) == 28
        assert all(len(ls.slots) == 11 for ls in spec.layers)
        # 全局：必需 2 张绑上；可选 output.weight 文件里没有，不绑定不报错
        assert len(spec.global_slots) == 2
        assert "token_embd.weight" in spec.bindings
        assert "output_norm.weight" in spec.bindings
        assert "output.weight" not in spec.bindings
        assert "blk.27.ffn_down.weight" in spec.bindings
        # 维度 env 交叉校验：期望值按模型头 KV 手算（n_embd=896、
        # n_ff=2560、n_kv_heads×key_length=2×64=128），与绑定张量
        # dims 独立核对，不走 spec 内部推导
        assert list(spec.bindings["token_embd.weight"].dims) == [896, 65536]
        assert list(spec.bindings["blk.0.attn_k.weight"].dims) == [896, 128]
        assert list(spec.bindings["blk.0.attn_q_norm.weight"].dims) == [64]
        assert list(spec.bindings["blk.0.attn_output.weight"].dims) == [896, 896]
        assert list(spec.bindings["blk.0.ffn_gate.weight"].dims) == [896, 2560]
        assert list(spec.bindings["blk.0.ffn_down.weight"].dims) == [2560, 896]
    finally:
        sv.close()
