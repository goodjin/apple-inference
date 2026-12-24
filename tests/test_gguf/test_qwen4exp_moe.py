"""G00-pre MoE 参照测试（gguf/scalar/qwen4exp_moe.py）。

覆盖：手算锚点（共享专家 SwiGLU + sigmoid 门、8 专家加权合并、累加顺序）、
路由复用与并列规则、重复专家、确定性、非法输入。
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from gguf.scalar.activation import silu
from gguf.scalar.moe_route import moe_route
from gguf.scalar.qwen4exp_moe import (
    moe_expert_forward,
    moe_merge,
    moe_route_qwen4exp,
    shared_expert,
)

# ============================================================
# 路由（复用 moe_route）
# ============================================================


def test_route_reuses_moe_route_with_tie_lower_index():
    logits = [1.0, 1.0, 0.0, 0.0]
    idx, w = moe_route_qwen4exp(logits, top_k=2)
    assert idx == [0, 1]  # 并列取低 index
    assert w == pytest.approx([0.5, 0.5], abs=1e-15)
    assert (idx, w) == moe_route(logits, top_k=2, norm_w=True)


def test_route_256_to_8_and_weight_sum():
    logits = [i * 0.01 for i in range(256)]
    idx, w = moe_route_qwen4exp(logits)
    assert len(idx) == 8 and len(w) == 8
    assert idx == [255, 254, 253, 252, 251, 250, 249, 248]
    assert sum(w) == pytest.approx(1.0, abs=1e-12)
    assert all(w[i] >= w[i + 1] for i in range(7))
    # 与已合入 moe_route 完全一致
    assert (idx, w) == moe_route(logits, top_k=8, norm_w=True)


def test_route_deterministic():
    logits = [math.sin(i) for i in range(256)]
    assert moe_route_qwen4exp(logits) == moe_route_qwen4exp(logits)


# ============================================================
# 单专家 / 共享专家
# ============================================================


def test_expert_forward_anchor():
    """手算锚点：2×2 SwiGLU。

    x=[1,2]；gate_w=I → g=[1,2]；up_w=diag(1,2) → u=[1,4]；
    h = [silu(1)*1, silu(2)*4]；down_w=I → y=h。
    """
    x = [1.0, 2.0]
    gate_w = [[1.0, 0.0], [0.0, 1.0]]
    up_w = [[1.0, 0.0], [0.0, 2.0]]
    down_w = [[1.0, 0.0], [0.0, 1.0]]
    y = moe_expert_forward(x, gate_w, up_w, down_w)
    h0 = 1.0 / (1.0 + math.exp(-1.0))
    h1 = (2.0 / (1.0 + math.exp(-2.0))) * 4.0
    assert y == pytest.approx([h0, h1], abs=1e-15)
    # 交叉：与已合入 activation.silu 一致
    assert y[0] == pytest.approx(silu([1.0])[0], abs=1e-15)
    assert y[1] == pytest.approx(silu([2.0])[0] * 4.0, abs=1e-15)


def test_shared_expert_anchor_sigmoid_gate():
    """手算锚点：共享专家 = SwiGLU 前向 × sigmoid(gate_inp·x)。

    x=[1,2], gate_w=I, up_w=diag(1,2), down_w=I, gate_inp=[1,1] → dot=3。
    """
    x = [1.0, 2.0]
    gate_w = [[1.0, 0.0], [0.0, 1.0]]
    up_w = [[1.0, 0.0], [0.0, 2.0]]
    down_w = [[1.0, 0.0], [0.0, 1.0]]
    gate_inp = [1.0, 1.0]
    out = shared_expert(x, gate_w, up_w, down_w, gate_inp)
    h = moe_expert_forward(x, gate_w, up_w, down_w)
    sg = 1.0 / (1.0 + math.exp(-3.0))
    assert out == pytest.approx([h[0] * sg, h[1] * sg], abs=1e-15)
    # 与独立公式核对（silu(1)*1, silu(2)*4）* sigmoid(3)
    s1 = 1.0 / (1.0 + math.exp(-1.0))
    s2 = 2.0 / (1.0 + math.exp(-2.0))
    assert out == pytest.approx([s1 * sg, s2 * 4.0 * sg], abs=1e-15)


def test_shared_expert_deterministic_and_validates():
    x = [0.5, -0.25, 1.5]
    gw = [[0.1, 0.2, 0.3], [0.4, -0.5, 0.6]]
    uw = [[0.7, 0.8, -0.9], [0.1, 0.2, 0.3]]
    dw = [[0.2, 0.4], [0.6, 0.8], [1.0, -0.5]]
    gi = [0.3, 0.2, 0.1]
    a = shared_expert(x, gw, uw, dw, gi)
    b = shared_expert(x, gw, uw, dw, gi)
    assert a == b
    with pytest.raises(ValueError):
        shared_expert(x, gw, uw, dw, [1.0, 2.0])  # gate_inp 长度不符
    with pytest.raises(ValueError):
        moe_expert_forward(x, gw, uw, [[1.0, 2.0]])  # down 形状不符


# ============================================================
# moe_merge
# ============================================================


def test_merge_anchor_three_experts():
    """手算锚点：outs=[[1,0],[0,1],[2,2]], w=[0.5,0.25,0.25] → [1.0, 0.75]。"""
    out = moe_merge([[1.0, 0.0], [0.0, 1.0], [2.0, 2.0]], [0.5, 0.25, 0.25])
    assert out == pytest.approx([1.0, 0.75], abs=1e-15)


def test_merge_duplicate_experts_not_deduped():
    # 同一专家重复选中（相同输出）各算一次，权重相加
    out = moe_merge([[1.0, 2.0], [1.0, 2.0]], [0.5, 0.5])
    assert out == pytest.approx([1.0, 2.0], abs=1e-15)


def test_merge_accumulation_order_is_route_order():
    """手算锚点：按 slot 0→7 顺序累加，不排序。

    2^53 + 1 在 f64 里舍入回 2^53；顺序累加 ((2^53 + 1) + 1) = 2^53，
    若先加两个 1 再加大数则得 2^53 + 2。
    """
    big = float(2 ** 53)
    out = moe_merge([[big, 0.0], [1.0, 0.0], [1.0, 0.0]], [1.0, 1.0, 1.0])
    assert out[0] == big  # 不是 big + 2
    # 权重乘法在累加之前：e_i * w_i 先算
    out2 = moe_merge([[2.0, 4.0], [6.0, 8.0]], [0.5, 0.25])
    assert out2 == pytest.approx([1.0 + 1.5, 2.0 + 2.0], abs=1e-15)


def test_merge_deterministic_and_validates():
    outs = [[0.1 * i, -0.2 * i] for i in range(8)]
    ws = [0.125] * 8
    assert moe_merge(outs, ws) == moe_merge(outs, ws)
    with pytest.raises(ValueError):
        moe_merge([], [])
    with pytest.raises(ValueError):
        moe_merge([[1.0, 2.0]], [1.0, 1.0])
    with pytest.raises(ValueError):
        moe_merge([[1.0, 2.0], [3.0]], [0.5, 0.5])
