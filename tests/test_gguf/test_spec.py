"""ModelSpec 绑定单测（卡 D04），用合成 GGUF 小模型。

覆盖 D04 专属验收：
- 正常绑定：SSM / PLE / ATTENTION 三种层型 + 全局张量，逐张量不重不漏。
- 缺一层必需张量：``SpecMissingTensorError``，报错指明层号 + 张量名。
- 误转置（维度顺序不符）：``SpecShapeError``，执行前报错（不静默装错）。

不依赖真实模型、不联网、可复现；用 D01 的 ``gguf_synth.build_gguf`` 造小模型。
"""
from __future__ import annotations

import pytest

from gguf import (
    build_model_spec,
    build_mtp_spec,
    bind_layer,
    SpecError,
    SpecMissingTensorError,
    SpecShapeError,
    SpecExtraTensorError,
    LayerKind,
)
from gguf.spec import _build_dim_env
from gguf.view import TensorEntry

from .gguf_synth import build_gguf


# ---------------------------------------------------------------------------
# 合成小模型尺寸（用整数维度，避开 248320 这种大数）
# ---------------------------------------------------------------------------
N_EMBD = 16
N_VOCAB = 32
HC = 4            # hc 数（模型头 KV qwen4exp.hyper_connection.count）
HC_LR = 2         # low_rank（KV qwen4exp.hyper_connection.low_rank / hc_*_up 第一维）
HC_FUSED = HC_LR + HC   # 融合张量第二维 = low_rank + hc数（真模型 256+4=260）
HC_DIM = HC * N_EMBD   # 64
N_EXPERT = 8
N_FF_EXP = 4
N_FF_SHEXP = 4
SSM_D_CONV = 4
SSM_DT_RANK = 2
SSM_N_GROUP = 4        # n_v_heads
SSM_D_STATE = 4        # head_v_dim
CONV_DIM = SSM_N_GROUP * SSM_D_STATE * 2 + SSM_DT_RANK * SSM_N_GROUP  # 4*4*2 + 2*4 = 40
VALUE_DIM = SSM_DT_RANK * SSM_N_GROUP  # 8
N_HEAD = 4
N_EMBD_HEAD_K = 4
ATTN_OUT_DIM = 32  # 故意与 N_EMBD 不等，便于检出转置
IDX_DIM = 8
IDX_Q_DIM = 24
PLE_CONV_KERNEL = 4
PLE_HEAD_DIM = 8
PLE_ROWS = 16
EH_PROJ_DIM = 16


def _t(name, dims, typ="F32", offset=0):
    return (name, list(dims), typ, offset)


def _global_tensors():
    """全局张量（主模型）。"""
    return [
        _t("token_embd.weight", [N_EMBD, N_VOCAB], "F32"),
        _t("output.weight", [N_EMBD, N_VOCAB], "F32"),
        _t("output_hc_norm.weight", [HC_DIM], "F32"),
        _t("output_hc_down.weight", [HC_DIM, HC_LR], "BF16"),
        _t("output_hc_up.weight", [HC_LR, HC_DIM], "BF16"),
        _t("per_layer_token_embd.weight", [PLE_HEAD_DIM, PLE_ROWS], "F32"),
    ]


def _ssm_tensors(il):
    p = f"blk.{il}."
    return [
        _t(p + "hc_attn_norm.weight", [HC_DIM]),
        _t(p + "hc_attn_down_inject.weight", [HC_DIM, HC_FUSED], "Q8_0"),
        _t(p + "hc_attn_up.weight", [HC_LR, HC_DIM], "Q8_0"),
        _t(p + "hc_ffn_norm.weight", [HC_DIM]),
        _t(p + "hc_ffn_down_inject.weight", [HC_DIM, HC_FUSED], "BF16"),
        _t(p + "hc_ffn_up.weight", [HC_LR, HC_DIM], "BF16"),
        _t(p + "attn_qkv_gate.weight", [N_EMBD, VALUE_DIM], "Q8_0"),
        _t(p + "ssm_conv1d.weight", [SSM_D_CONV, CONV_DIM]),
        _t(p + "ssm_dt.bias", [SSM_DT_RANK]),
        _t(p + "ssm_a", [SSM_DT_RANK]),
        _t(p + "ssm_beta_alpha.weight", [N_EMBD, SSM_N_GROUP], "BF16"),
        _t(p + "ssm_norm.weight", [SSM_D_STATE]),
        _t(p + "ssm_out.weight", [VALUE_DIM, N_EMBD], "Q8_0"),
    ]


def _ple_extra(il):
    p = f"blk.{il}."
    return [
        _t(p + "ple_key.weight", [N_EMBD, HC_DIM], "Q8_0"),
        _t(p + "ple_value.weight", [N_EMBD, N_EMBD], "Q8_0"),
        _t(p + "ple_norm_key.weight", [HC_DIM]),
        _t(p + "ple_norm_query.weight", [HC_DIM]),
        _t(p + "ple_norm_conv.weight", [HC_DIM]),
        _t(p + "ple_conv1d.weight", [PLE_CONV_KERNEL, HC_DIM], "BF16"),
    ]


def _attn_tensors(il):
    p = f"blk.{il}."
    return [
        _t(p + "hc_attn_norm.weight", [HC_DIM]),
        _t(p + "hc_attn_down_inject.weight", [HC_DIM, HC_FUSED], "Q8_0"),
        _t(p + "hc_attn_up.weight", [HC_LR, HC_DIM], "Q8_0"),
        _t(p + "hc_ffn_norm.weight", [HC_DIM]),
        _t(p + "hc_ffn_down_inject.weight", [HC_DIM, HC_FUSED], "BF16"),
        _t(p + "hc_ffn_up.weight", [HC_LR, HC_DIM], "BF16"),
        _t(p + "attn_q.weight", [N_EMBD, N_EMBD_HEAD_K * N_HEAD], "Q8_0"),
        _t(p + "attn_k.weight", [N_EMBD, N_EMBD_HEAD_K * N_HEAD], "Q8_0"),
        _t(p + "attn_v.weight", [N_EMBD, N_EMBD_HEAD_K * N_HEAD], "Q8_0"),
        _t(p + "attn_output.weight", [ATTN_OUT_DIM, N_EMBD], "Q8_0"),
        _t(p + "attn_q_norm.weight", [N_EMBD_HEAD_K]),
        _t(p + "attn_k_norm.weight", [N_EMBD_HEAD_K]),
        _t(p + "indexer.q_proj.weight", [N_EMBD, IDX_Q_DIM], "BF16"),
        _t(p + "indexer.k_proj.weight", [N_EMBD, IDX_DIM], "BF16"),
        _t(p + "indexer.q_norm.weight", [IDX_DIM]),
        _t(p + "indexer.k_norm.weight", [IDX_DIM]),
    ]


def _moe_tensors(il):
    p = f"blk.{il}."
    return [
        _t(p + "ffn_gate_inp.weight", [N_EMBD, N_EXPERT]),
        _t(p + "ffn_gate_inp_shexp.weight", [N_EMBD]),
        _t(p + "ffn_gate_exps.weight", [N_EMBD, N_FF_EXP, N_EXPERT], "Q4_K"),
        _t(p + "ffn_up_exps.weight", [N_EMBD, N_FF_EXP, N_EXPERT], "Q4_K"),
        _t(p + "ffn_down_exps.weight", [N_FF_EXP, N_EMBD, N_EXPERT], "Q4_K"),
        _t(p + "ffn_gate_shexp.weight", [N_EMBD, N_FF_SHEXP], "Q8_0"),
        _t(p + "ffn_up_shexp.weight", [N_EMBD, N_FF_SHEXP], "Q8_0"),
        _t(p + "ffn_down_shexp.weight", [N_FF_SHEXP, N_EMBD], "Q8_0"),
    ]


def _kv():
    return {
        "general.architecture": "qwen4exp",
        "qwen4exp.block_count": 3,
        "qwen4exp.expert_count": N_EXPERT,
        "qwen4exp.expert_feed_forward_length": N_FF_EXP,
        "qwen4exp.expert_shared_feed_forward_length": N_FF_SHEXP,
        # hc 数与 low_rank（与真模型头同键名，量级缩小到本合成模型）
        "qwen4exp.hyper_connection.count": HC,
        "qwen4exp.hyper_connection.low_rank": HC_LR,
    }


class _FakeView:
    """最小视图替身：吃一个 (name, dims, type) 列表，暴露 .tensors / .kv。"""

    def __init__(self, tensor_rows, kv):
        self.label = "synthetic"
        self.kv = dict(kv)
        self.tensors = [
            TensorEntry(name=n, dims=list(d), type_id=0, type=t,
                        offset=o, nbytes=None, index_in_shard=i)
            for i, (n, d, t, o) in enumerate(tensor_rows)
        ]


# ---------------------------------------------------------------------------
# 正常绑定
# ---------------------------------------------------------------------------


def test_build_main_spec_three_layers():
    """3 层（0=SSM, 1=PLE, 2=ATTENTION）+ 全局张量全量绑定，逐张量不重不漏。"""
    rows = list(_global_tensors())
    rows += _ssm_tensors(0)              # 层 0：SSM
    rows += _ssm_tensors(1) + _ple_extra(1)   # 层 1：PLE（=SSM+PLE）
    rows += _attn_tensors(2) + _moe_tensors(2)  # 层 2：ATTENTION
    # MoE 是每层都有的（qwen4exp.cpp:251-260 在层循环内），给 0/1 也补上
    rows += _moe_tensors(0)
    rows += _moe_tensors(1)
    view = _FakeView(rows, _kv())

    spec = build_model_spec(view, label="main")

    assert spec.layer_count == 3
    assert spec.label == "main"
    # 层型判定
    assert spec.layers[0].kind == LayerKind.SSM
    assert spec.layers[1].kind == LayerKind.PLE
    assert spec.layers[2].kind == LayerKind.ATTENTION
    # 全局张量 6 张全部绑定
    assert len(spec.global_slots) == 6
    for gname in ("token_embd.weight", "output.weight", "output_hc_norm.weight",
                  "output_hc_down.weight", "output_hc_up.weight",
                  "per_layer_token_embd.weight"):
        assert gname in spec.bindings
    # 逐张量不重不漏：bindings 数 == 行数
    assert spec.bound_count == len(rows)
    # 无多余张量
    assert spec.unbound == []
    # 每张绑定的张量都能在视图里找到同名项
    names = {t.name for t in view.tensors}
    assert set(spec.bindings) == names


def test_spec_is_guf_error():
    """所有绑定错误都是 GgufError 子类（D01 错误体系内）。"""
    from gguf import GgufError
    assert issubclass(SpecMissingTensorError, GgufError)
    assert issubclass(SpecShapeError, GgufError)


# ---------------------------------------------------------------------------
# 验收①：缺一层必需张量必须报错，指明层号与缺失张量名
# ---------------------------------------------------------------------------


def test_missing_tensor_reports_layer_and_name():
    """层 0 缺一张 ssm 张量（ssm_out.weight），建 spec 必须报错，含层号+名。"""
    rows = list(_global_tensors())
    rows += [t for t in _ssm_tensors(0) if not t[0].endswith("ssm_out.weight")]
    rows += _moe_tensors(0)
    rows += _ssm_tensors(1) + _ple_extra(1) + _moe_tensors(1)
    rows += _attn_tensors(2) + _moe_tensors(2)
    view = _FakeView(rows, _kv())

    with pytest.raises(SpecMissingTensorError) as ei:
        build_model_spec(view, label="main")
    msg = str(ei.value)
    assert "第 0 层" in msg
    assert "ssm_out.weight" in msg
    assert ei.value.layer == 0


def test_missing_global_tensor_reports():
    """缺全局张量（output.weight）也必须报错。"""
    rows = [t for t in _global_tensors() if t[0] != "output.weight"]
    rows += _ssm_tensors(0) + _moe_tensors(0)
    rows += _ssm_tensors(1) + _ple_extra(1) + _moe_tensors(1)
    rows += _attn_tensors(2) + _moe_tensors(2)
    view = _FakeView(rows, _kv())

    with pytest.raises(SpecMissingTensorError) as ei:
        build_model_spec(view, label="main")
    assert ei.value.layer == -1
    assert "output.weight" in str(ei.value)


# ---------------------------------------------------------------------------
# 验收②：误转置（维度顺序不符）必须执行前报错，指明期望 vs 实际
# ---------------------------------------------------------------------------


def test_transposed_tensor_reports_expected_vs_actual():
    """ffn_gate_exps.weight 期望 [n_embd, n_ff_exp, n_expert]，误转置必报错。

    这三个符号都跨多张 MoE 张量共享，转置后 n_embd 位置冲突可被检出。
    """
    rows = list(_global_tensors())
    rows += _ssm_tensors(0)
    moe0 = list(_moe_tensors(0))
    # 把 ffn_gate_exps 的 dims 反转，模拟误转置 [n_expert, n_ff_exp, n_embd]
    for i, t in enumerate(moe0):
        if t[0].endswith("ffn_gate_exps.weight"):
            moe0[i] = _t(t[0], list(reversed(t[1])), t[2], t[3])
    rows += moe0
    rows += _ssm_tensors(1) + _ple_extra(1) + _moe_tensors(1)
    rows += _attn_tensors(2) + _moe_tensors(2)
    view = _FakeView(rows, _kv())

    with pytest.raises(SpecShapeError) as ei:
        build_model_spec(view, label="main")
    msg = str(ei.value)
    assert "ffn_gate_exps.weight" in msg
    assert "期望" in msg and "实际" in msg
    assert ei.value.expected == [N_EMBD, N_FF_EXP, N_EXPERT]
    assert ei.value.actual == [N_EXPERT, N_FF_EXP, N_EMBD]


def test_transposed_attn_q_reports():
    """attn_output.weight 期望 [attn_out_dim, n_embd]，转置后报错（n_embd 跨张量共享可校验）。"""
    rows = list(_global_tensors())
    rows += _ssm_tensors(0) + _moe_tensors(0)
    rows += _ssm_tensors(1) + _ple_extra(1) + _moe_tensors(1)
    attn2 = list(_attn_tensors(2))
    for i, t in enumerate(attn2):
        if t[0].endswith("attn_output.weight"):
            attn2[i] = _t(t[0], list(reversed(t[1])), t[2], t[3])
    rows += attn2 + _moe_tensors(2)
    view = _FakeView(rows, _kv())

    with pytest.raises(SpecShapeError) as ei:
        build_model_spec(view, label="main")
    assert "attn_output.weight" in str(ei.value)


# ---------------------------------------------------------------------------
# 层数不符
# ---------------------------------------------------------------------------


def test_layer_count_mismatch():
    """声明期望 5 层、实际 3 层，报 SpecLayerCountError。"""
    rows = list(_global_tensors())
    rows += _ssm_tensors(0) + _moe_tensors(0)
    rows += _ssm_tensors(1) + _ple_extra(1) + _moe_tensors(1)
    rows += _attn_tensors(2) + _moe_tensors(2)
    view = _FakeView(rows, _kv())

    with pytest.raises(SpecError) as ei:
        build_model_spec(view, label="main", expect_layer_count=5)
    from gguf import SpecLayerCountError
    assert isinstance(ei.value, SpecLayerCountError)


def test_extra_tensor_reports():
    """层内出现未声明的额外张量，报 SpecExtraTensorError（含层号 + 张量名）。"""
    rows = list(_global_tensors())
    rows += _ssm_tensors(0) + _moe_tensors(0)
    # 在层 0 里塞一个 spec 必需集里没有的张量 blk.0.foo_unknown.weight
    rows.append(_t("blk.0.foo_unknown.weight", [N_EMBD], "F32"))
    rows += _ssm_tensors(1) + _ple_extra(1) + _moe_tensors(1)
    rows += _attn_tensors(2) + _moe_tensors(2)
    view = _FakeView(rows, _kv())

    with pytest.raises(SpecExtraTensorError) as ei:
        build_model_spec(view, label="main")
    assert ei.value.layer == 0
    assert ei.value.tensor_name == "blk.0.foo_unknown.weight"
    assert "blk.0.foo_unknown.weight" in str(ei.value)


# ---------------------------------------------------------------------------
# MTP sidecar
# ---------------------------------------------------------------------------


def _mtp_rows():
    p = "blk.40."
    rows = [
        _t(p + "attn_q.weight", [N_EMBD, N_EMBD_HEAD_K * N_HEAD], "Q8_0"),
        _t(p + "attn_k.weight", [N_EMBD, N_EMBD_HEAD_K * N_HEAD], "Q8_0"),
        _t(p + "attn_v.weight", [N_EMBD, N_EMBD_HEAD_K * N_HEAD], "Q8_0"),
        _t(p + "attn_output.weight", [ATTN_OUT_DIM, N_EMBD], "Q8_0"),
        _t(p + "attn_q_norm.weight", [N_EMBD_HEAD_K]),
        _t(p + "attn_k_norm.weight", [N_EMBD_HEAD_K]),
        _t(p + "ffn_gate_inp.weight", [N_EMBD, N_EXPERT]),
        _t(p + "ffn_gate_inp_shexp.weight", [N_EMBD]),
        _t(p + "ffn_gate_exps.weight", [N_EMBD, N_FF_EXP, N_EXPERT], "Q4_0"),
        _t(p + "ffn_up_exps.weight", [N_EMBD, N_FF_EXP, N_EXPERT], "Q4_0"),
        _t(p + "ffn_down_exps.weight", [N_FF_EXP, N_EMBD, N_EXPERT], "Q4_0"),
        _t(p + "ffn_gate_shexp.weight", [N_EMBD, N_FF_SHEXP], "Q8_0"),
        _t(p + "ffn_up_shexp.weight", [N_EMBD, N_FF_SHEXP], "Q8_0"),
        _t(p + "ffn_down_shexp.weight", [N_FF_SHEXP, N_EMBD], "Q8_0"),
        _t(p + "hc_attn_norm.weight", [HC_DIM]),
        _t(p + "hc_attn_down_inject.weight", [HC_DIM, HC_FUSED], "Q8_0"),
        _t(p + "hc_attn_up.weight", [HC_LR, HC_DIM], "Q8_0"),
        _t(p + "hc_ffn_norm.weight", [HC_DIM]),
        _t(p + "hc_ffn_down_inject.weight", [HC_DIM, HC_FUSED], "Q4_0"),
        _t(p + "hc_ffn_up.weight", [HC_LR, HC_DIM], "Q4_0"),
        _t(p + "indexer.q_proj.weight", [N_EMBD, IDX_Q_DIM], "BF16"),
        _t(p + "indexer.k_proj.weight", [N_EMBD, IDX_DIM], "BF16"),
        _t(p + "indexer.q_norm.weight", [IDX_DIM]),
        _t(p + "indexer.k_norm.weight", [IDX_DIM]),
        _t(p + "nextn.eh_proj.weight", [EH_PROJ_DIM, N_EMBD], "Q4_0"),
        _t(p + "nextn.enorm.weight", [N_EMBD]),
        _t(p + "nextn.hnorm.weight", [HC_DIM]),
        _t(p + "nextn.hc_head_down.weight", [HC_DIM, HC_LR], "Q4_0"),
        _t(p + "nextn.hc_head_up.weight", [HC_LR, HC_DIM], "Q4_0"),
        _t(p + "nextn.hc_head_norm.weight", [HC_DIM]),
        _t("token_embd.weight", [N_EMBD, N_VOCAB], "Q4_0"),
        _t("output.weight", [N_EMBD, N_VOCAB], "Q4_0"),
    ]
    return rows


def test_build_mtp_spec():
    """MTP sidecar（blk.40.nextn.*）绑定：attn + MoE + HC + nextn 全量。"""
    view = _FakeView(_mtp_rows(), {"qwen4exp.block_count": 41,
                                   "qwen4exp.nextn_predict_layers": 1})
    spec = build_mtp_spec(view, label="mtp")
    assert spec.layer_count == 1
    assert spec.layers[0].layer == 40
    # 30 层张量 + 2 全局 = 32 张
    assert spec.bound_count == 32
    assert spec.unbound == []
    # nextn 张量都绑上了
    assert "blk.40.nextn.eh_proj.weight" in spec.bindings
    assert "blk.40.nextn.hc_head_norm.weight" in spec.bindings


def test_mtp_missing_nextn_reports():
    """MTP 缺 nextn.eh_proj.weight 必须报错，指明层号 + 名。"""
    rows = [t for t in _mtp_rows() if not t[0].endswith("nextn.eh_proj.weight")]
    view = _FakeView(rows, {"qwen4exp.nextn_predict_layers": 1})
    with pytest.raises(SpecMissingTensorError) as ei:
        build_mtp_spec(view, label="mtp")
    assert ei.value.layer == 40
    assert "nextn.eh_proj.weight" in str(ei.value)


# ---------------------------------------------------------------------------
# HC 维度交叉校验（D04 补强）：hc_dim = hc数×n_embd、融合第二维 = low_rank+hc数
# 期望值独立手算，不调用被测实现生成。
# ---------------------------------------------------------------------------
X_N_EMBD = 64
X_HC_COUNT = 4
X_LOW_RANK = 256
X_HC_DIM = X_HC_COUNT * X_N_EMBD        # 手算 4×64 = 256
X_HC_FUSED = X_LOW_RANK + X_HC_COUNT    # 手算 256+4 = 260


def _x_hc_rows(hc_dim=X_HC_DIM, hc_fused=X_HC_FUSED, hc_lr=X_LOW_RANK):
    """单 SSM 层 + 全局张量的小模型，HC 三个参数可注入错值。

    与真模型同语义：hc_*_norm 长度 = hc_dim；hc_*_down_inject 第二维 =
    hc_fused（= low_rank + hc数）；hc_*_up 第一维 = low_rank。
    """
    p = "blk.0."
    rows = [
        _t("token_embd.weight", [X_N_EMBD, 32], "F32"),
        _t("output.weight", [X_N_EMBD, 32], "F32"),
        _t("output_hc_norm.weight", [hc_dim], "F32"),
        _t("output_hc_down.weight", [hc_dim, hc_lr], "BF16"),
        _t("output_hc_up.weight", [hc_lr, hc_dim], "BF16"),
        _t(p + "hc_attn_norm.weight", [hc_dim]),
        _t(p + "hc_attn_down_inject.weight", [hc_dim, hc_fused], "Q8_0"),
        _t(p + "hc_attn_up.weight", [hc_lr, hc_dim], "Q8_0"),
        _t(p + "hc_ffn_norm.weight", [hc_dim]),
        _t(p + "hc_ffn_down_inject.weight", [hc_dim, hc_fused], "BF16"),
        _t(p + "hc_ffn_up.weight", [hc_lr, hc_dim], "BF16"),
        _t(p + "attn_qkv_gate.weight", [X_N_EMBD, VALUE_DIM], "Q8_0"),
        _t(p + "ssm_conv1d.weight", [SSM_D_CONV, CONV_DIM]),
        _t(p + "ssm_dt.bias", [SSM_DT_RANK]),
        _t(p + "ssm_a", [SSM_DT_RANK]),
        _t(p + "ssm_beta_alpha.weight", [X_N_EMBD, SSM_N_GROUP], "BF16"),
        _t(p + "ssm_norm.weight", [SSM_D_STATE]),
        _t(p + "ssm_out.weight", [VALUE_DIM, X_N_EMBD], "Q8_0"),
        _t(p + "ffn_gate_inp.weight", [X_N_EMBD, N_EXPERT]),
        _t(p + "ffn_gate_inp_shexp.weight", [X_N_EMBD]),
        _t(p + "ffn_gate_exps.weight", [X_N_EMBD, N_FF_EXP, N_EXPERT], "Q4_K"),
        _t(p + "ffn_up_exps.weight", [X_N_EMBD, N_FF_EXP, N_EXPERT], "Q4_K"),
        _t(p + "ffn_down_exps.weight", [N_FF_EXP, X_N_EMBD, N_EXPERT], "Q4_K"),
        _t(p + "ffn_gate_shexp.weight", [X_N_EMBD, N_FF_SHEXP], "Q8_0"),
        _t(p + "ffn_up_shexp.weight", [X_N_EMBD, N_FF_SHEXP], "Q8_0"),
        _t(p + "ffn_down_shexp.weight", [N_FF_SHEXP, X_N_EMBD], "Q8_0"),
    ]
    return rows


def _x_kv(count=X_HC_COUNT, low_rank=X_LOW_RANK):
    """合成 KV：hyper_connection 两键可按需去掉（None=从 _kv 基础上删掉）。"""
    kv = _kv()
    if count is None:
        kv.pop("qwen4exp.hyper_connection.count", None)
    else:
        kv["qwen4exp.hyper_connection.count"] = count
    if low_rank is None:
        kv.pop("qwen4exp.hyper_connection.low_rank", None)
    else:
        kv["qwen4exp.hyper_connection.low_rank"] = low_rank
    return kv


def test_hc_cross_check_synthetic_ok():
    """hc数4 / low_rank256 / n_embd64：hc_dim=256、融合第二维=260，绑定通过。"""
    view = _FakeView(_x_hc_rows(), _x_kv())
    spec = build_model_spec(view, label="hc-ok")
    assert spec.bound_count == len(_x_hc_rows())
    assert spec.unbound == []
    # 独立手算的期望值：hc_dim = 4×64 = 256；融合第二维 = 256+4 = 260
    assert spec.bindings["blk.0.hc_attn_norm.weight"].dims == [256]
    assert spec.bindings["blk.0.hc_attn_down_inject.weight"].dims == [256, 260]
    assert spec.bindings["output_hc_norm.weight"].dims == [256]
    env = _build_dim_env(list(view.tensors), dict(view.kv), "hc-ok")
    assert env.get("hc_count") == X_HC_COUNT
    assert env.get("hc_lr") == X_LOW_RANK
    assert env.get("hc_fused") == X_HC_FUSED


@pytest.mark.parametrize("bad_fused", [261, 256])
def test_hc_cross_check_fused_mismatch_reports_tensor(bad_fused):
    """融合第二维错值（261 / 256）→ SpecError，指名张量与期望/实际。"""
    view = _FakeView(_x_hc_rows(hc_fused=bad_fused), _x_kv())
    with pytest.raises(SpecError) as ei:
        build_model_spec(view, label="hc-fused")
    msg = str(ei.value)
    assert "hc_attn_down_inject.weight" in msg
    assert f"实际第二维={bad_fused}" in msg
    assert "期望第二维=260" in msg
    assert "low_rank=256" in msg and "hc数=4" in msg


def test_hc_cross_check_hc_dim_mismatch_reports_tensor():
    """hc_dim 改成非 hc数×n_embd（300 ≠ 4×64=256）→ SpecError，指名张量。"""
    view = _FakeView(_x_hc_rows(hc_dim=300), _x_kv())
    with pytest.raises(SpecError) as ei:
        build_model_spec(view, label="hc-dim")
    msg = str(ei.value)
    assert "hc_dim=300" in msg
    assert "期望 hc_dim=256" in msg
    assert ".weight" in msg  # 报错指名了提供 hc_dim / n_embd 的具体张量


def test_hc_fallback_no_kv_count_derives_from_hc_dim():
    """KV 缺 hc 数：退路 hc_dim // n_embd = 256//64 = 4，绑定通过。"""
    view = _FakeView(_x_hc_rows(), _x_kv(count=None))
    env = _build_dim_env(list(view.tensors), dict(view.kv), "fallback-count")
    assert env.get("hc_count") == 4  # 手算 256 // 64
    spec = build_model_spec(view, label="fallback-count")
    assert spec.bindings["blk.0.hc_attn_down_inject.weight"].dims == [256, 260]


def test_hc_fallback_no_kv_low_rank_uses_up_first_dim():
    """KV 缺 low_rank：退路用 hc_*_up.weight 第一维（256）反推，绑定通过。"""
    view = _FakeView(_x_hc_rows(), _x_kv(low_rank=None))
    env = _build_dim_env(list(view.tensors), dict(view.kv), "fallback-lr")
    assert env.get("hc_lr") == 256
    spec = build_model_spec(view, label="fallback-lr")
    assert spec.bindings["blk.0.hc_attn_up.weight"].dims == [256, 256]
    assert spec.bindings["blk.0.hc_attn_down_inject.weight"].dims == [256, 260]


def test_hc_fallback_no_kv_count_divisibility_error():
    """KV 缺 hc 数且 hc_dim 不能被 n_embd 整除 → 退路报错，指名张量与键名。"""
    view = _FakeView(_x_hc_rows(hc_dim=300), _x_kv(count=None))
    with pytest.raises(SpecError) as ei:
        build_model_spec(view, label="hc-div")
    msg = str(ei.value)
    assert "整除" in msg
    assert "qwen4exp.hyper_connection.count" in msg
    assert ".weight" in msg


# ===========================================================================
# qwen3（D-qwen3-spec.01）：稠密 11 槽位布局 + 架构选择器
# ---------------------------------------------------------------------------
# 合成尺寸不照抄真模型：KV 用 n_embd=8、head_count=2、head_count_kv=1、
# key_length=value_length=4（推出 n_embd_q=8、n_embd_k=4、n_embd_v=4）、
# n_ff=16；n_vocab 不进 <arch>.* KV，按 llama.cpp 口径从 token_embd.weight
# 第二维反推（这里 32）。
# ===========================================================================

from gguf.spec import SpecArchitectureError

Q3_EMBD = 8
Q3_VOCAB = 32
Q3_FF = 16
Q3_HEADS = 2
Q3_KV_HEADS = 1
Q3_HEAD_K = 4
Q3_HEAD_V = 4


def _q3_kv():
    return {
        "general.architecture": "qwen3",
        "qwen3.block_count": 2,
        "qwen3.embedding_length": Q3_EMBD,
        "qwen3.feed_forward_length": Q3_FF,
        "qwen3.attention.head_count": Q3_HEADS,
        "qwen3.attention.head_count_kv": Q3_KV_HEADS,
        "qwen3.attention.key_length": Q3_HEAD_K,
        "qwen3.attention.value_length": Q3_HEAD_V,
    }


def _q3_layer(il):
    """qwen3 一层的 11 张必需张量（真名 + 按合成头部 KV 推出的 dims）。"""
    p = f"blk.{il}."
    return [
        _t(p + "attn_norm.weight", [Q3_EMBD]),
        _t(p + "attn_q.weight", [Q3_EMBD, Q3_HEADS * Q3_HEAD_K]),
        _t(p + "attn_q_norm.weight", [Q3_HEAD_K]),
        _t(p + "attn_k.weight", [Q3_EMBD, Q3_KV_HEADS * Q3_HEAD_K]),
        _t(p + "attn_k_norm.weight", [Q3_HEAD_K]),
        _t(p + "attn_v.weight", [Q3_EMBD, Q3_KV_HEADS * Q3_HEAD_V]),
        _t(p + "attn_output.weight", [Q3_HEADS * Q3_HEAD_K, Q3_EMBD]),
        _t(p + "ffn_norm.weight", [Q3_EMBD]),
        _t(p + "ffn_gate.weight", [Q3_EMBD, Q3_FF]),
        _t(p + "ffn_up.weight", [Q3_EMBD, Q3_FF]),
        _t(p + "ffn_down.weight", [Q3_FF, Q3_EMBD]),
    ]


def _q3_globals(with_output=False):
    """全局张量：必需 2 张；output.weight 是可选全局（存在才绑定）。"""
    rows = [
        _t("token_embd.weight", [Q3_EMBD, Q3_VOCAB]),
        _t("output_norm.weight", [Q3_EMBD]),
    ]
    if with_output:
        rows.append(_t("output.weight", [Q3_EMBD, Q3_VOCAB]))
    return rows


def test_qwen3_spec_binds_dense_layers():
    """qwen3 正常绑定：2 层 × 11 槽位 + 全局必需 2 张，逐张量不重不漏。"""
    rows = _q3_globals() + _q3_layer(0) + _q3_layer(1)
    view = _FakeView(rows, _q3_kv())

    spec = build_model_spec(view, label="qwen3-small")

    assert spec.label == "qwen3-small"
    assert spec.layer_count == 2
    assert spec.layers[0].kind == LayerKind.ATTENTION
    assert spec.layers[1].kind == LayerKind.ATTENTION
    assert spec.bound_count == len(rows)
    assert spec.unbound == []
    assert "token_embd.weight" in spec.bindings
    assert "output_norm.weight" in spec.bindings
    assert "blk.0.attn_q.weight" in spec.bindings
    assert "blk.1.ffn_down.weight" in spec.bindings
    # 可选全局缺省时既不报错也不绑定（MNN-Pocket-0.3B 形态）
    assert "output.weight" not in spec.bindings


def test_qwen3_missing_layer_tensor_reports():
    """层 1 缺 attn_v.weight：报层号 + 张量名。"""
    rows = _q3_globals() + _q3_layer(0)
    rows += [t for t in _q3_layer(1) if t[0] != "blk.1.attn_v.weight"]
    view = _FakeView(rows, _q3_kv())

    with pytest.raises(SpecMissingTensorError) as ei:
        build_model_spec(view)
    assert ei.value.layer == 1
    assert ei.value.tensor_name == "blk.1.attn_v.weight"
    assert "blk.1.attn_v.weight" in str(ei.value)


def test_qwen3_transposed_attn_k_reports():
    """blk.0.attn_k (8,4) 转置成 (4,8)：报 SpecShapeError，期望 vs 实际。"""
    rows = _q3_globals() + _q3_layer(0) + _q3_layer(1)
    rows = [
        _t(t[0], list(reversed(t[1])), t[2], t[3])
        if t[0] == "blk.0.attn_k.weight" else t
        for t in rows
    ]
    view = _FakeView(rows, _q3_kv())

    with pytest.raises(SpecShapeError) as ei:
        build_model_spec(view)
    assert ei.value.tensor_name == "blk.0.attn_k.weight"
    assert ei.value.expected == [Q3_EMBD, Q3_KV_HEADS * Q3_HEAD_K]
    assert ei.value.actual == [Q3_KV_HEADS * Q3_HEAD_K, Q3_EMBD]


def test_qwen3_extra_layer_tensor_reports():
    """层内出现必需集外的张量：报 SpecExtraTensorError（层号 + 张量名）。"""
    rows = _q3_globals() + _q3_layer(0) + _q3_layer(1)
    rows.append(_t("blk.0.foo_unknown.weight", [Q3_EMBD]))
    view = _FakeView(rows, _q3_kv())

    with pytest.raises(SpecExtraTensorError) as ei:
        build_model_spec(view)
    assert ei.value.layer == 0
    assert ei.value.tensor_name == "blk.0.foo_unknown.weight"


def test_qwen3_missing_architecture_rejected():
    """KV 没写 general.architecture：SpecArchitectureError（architecture=None）。"""
    kv = _q3_kv()
    del kv["general.architecture"]
    view = _FakeView(_q3_globals() + _q3_layer(0), kv)

    with pytest.raises(SpecArchitectureError) as ei:
        build_model_spec(view)
    assert ei.value.architecture is None
    assert "缺 general.architecture" in str(ei.value)


def test_qwen3_unsupported_architecture_rejected():
    """架构不在支持列表（qwen2）：SpecArchitectureError，报支持列表。"""
    kv = dict(_q3_kv())
    kv["general.architecture"] = "qwen2"
    view = _FakeView(_q3_globals() + _q3_layer(0), kv)

    with pytest.raises(SpecArchitectureError) as ei:
        build_model_spec(view)
    assert ei.value.architecture == "qwen2"
    assert ei.value.supported == ["qwen4exp", "qwen3"]
    assert "qwen2" in str(ei.value)


def test_qwen3_optional_output_weight_binds():
    """带 output.weight 的 qwen3：可选全局照常绑定，不重不漏。"""
    rows = _q3_globals(with_output=True) + _q3_layer(0) + _q3_layer(1)
    view = _FakeView(rows, _q3_kv())

    spec = build_model_spec(view)
    assert "output.weight" in spec.bindings
    assert spec.bound_count == len(rows)
    assert spec.unbound == []


def test_qwen3_without_output_weight_and_layer_count_gate():
    """真小模型形态（无 output.weight）+ expect_layer_count 透传校验。"""
    rows = _q3_globals() + _q3_layer(0) + _q3_layer(1)
    view = _FakeView(rows, _q3_kv())

    spec = build_model_spec(view, expect_layer_count=2)
    assert spec.layer_count == 2
    assert len(spec.global_slots) == 2
    assert spec.bound_count == len(rows)
    assert spec.unbound == []

    from gguf import SpecLayerCountError
    with pytest.raises(SpecLayerCountError):
        build_model_spec(view, expect_layer_count=5)
