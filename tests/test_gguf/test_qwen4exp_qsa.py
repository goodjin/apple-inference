"""G00-pre QSA 标量参照测试（gguf/scalar/qwen4exp_qsa.py）。

覆盖：手算锚点（块池化、relu 打分、top_k 并列/预算/块边界、稀疏注意力
因果遮罩）、与现有参照交叉（softmax）、确定性、边界（未满块/满块/候选少于
预算/无可见 cell）。
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from gguf.scalar.qwen4exp_qsa import (
    QSA_TAIL_BIAS,
    qsa_expand_scores,
    qsa_pool,
    qsa_score,
    qsa_sparse_attn,
    qsa_top_k,
)
from gguf.scalar.softmax import softmax

# ============================================================
# qsa_pool
# ============================================================


def test_pool_anchor_full_block_mean():
    """手算锚点：6 行 → 1 个整块（前 4 行均值），尾 2 行不池化。"""
    k = [
        [1.0, 2.0],
        [3.0, 4.0],
        [5.0, 6.0],
        [7.0, 8.0],
        [9.0, 9.0],
        [9.0, 9.0],
    ]
    pooled = qsa_pool(k, ratio=4)
    assert len(pooled) == 1
    assert pooled[0] == [4.0, 5.0]


def test_pool_two_full_blocks_and_less_than_ratio():
    k = [[float(i), float(10 * i)] for i in range(8)]
    pooled = qsa_pool(k, ratio=4)
    assert pooled == [[1.5, 15.0], [5.5, 55.0]]
    # 候选少于一个块：无整块，返回空（全部 cell 是永远可见的尾块）
    assert qsa_pool([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], ratio=4) == []
    assert qsa_pool([[1.0, 2.0]], ratio=4) == []


def test_pool_deterministic_and_validates():
    k = [[0.1 * i, -0.2 * i] for i in range(9)]
    assert qsa_pool(k, 4) == qsa_pool(k, 4)
    with pytest.raises(ValueError):
        qsa_pool(k, 0)
    with pytest.raises(ValueError):
        qsa_pool("not a matrix", 4)


# ============================================================
# qsa_score
# ============================================================


def test_score_anchor_relu_before_head_sum():
    """手算锚点：q 2 头、pooled 2 块。

    q=[[1,0],[0,1]], pooled=[[2,3],[4,5]]：
    b0: h0 dot=2, h1 dot=3 → 5；b1: h0 dot=4, h1 dot=5 → 9。
    负头：q=[[1,0],[-1,0]] → h1 dot 为负被 relu 成 0 → [2,4]。
    """
    q = [[1.0, 0.0], [0.0, 1.0]]
    pooled = [[2.0, 3.0], [4.0, 5.0]]
    assert qsa_score(q, pooled) == [5.0, 9.0]
    assert qsa_score([[1.0, 0.0], [-1.0, 0.0]], pooled) == [2.0, 4.0]


def test_score_no_softmax_nonnegative():
    # 非 softmax：分数之和不必为 1；relu 后非负
    q = [[2.0, 0.0]]
    pooled = [[1.0, 0.0], [3.0, 0.0]]
    s = qsa_score(q, pooled)
    assert s == [2.0, 6.0]
    assert sum(s) != pytest.approx(1.0)
    assert all(v >= 0.0 for v in s)


def test_score_deterministic_and_validates():
    q = [[0.1, 0.2], [0.3, -0.4]]
    pooled = [[0.5, 0.6], [-0.7, 0.8]]
    assert qsa_score(q, pooled) == qsa_score(q, pooled)
    with pytest.raises(ValueError):
        qsa_score([[1.0, 2.0, 3.0]], [[1.0, 2.0]])


# ============================================================
# qsa_expand_scores / qsa_top_k
# ============================================================


def test_expand_scores_tail_bias_and_mask():
    expanded = qsa_expand_scores([1.0, 2.0], n_kv=10, ratio=4)
    assert expanded == [1.0, 1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 2.0, QSA_TAIL_BIAS, QSA_TAIL_BIAS]
    # 遮罩 -inf 与尾块 bias 相加 → -inf（未来 cell 不可见）
    mask = [-math.inf] * 8 + [0.0, 0.0]
    masked = qsa_expand_scores([1.0, 2.0], n_kv=10, ratio=4, mask=mask)
    assert all(v == -math.inf for v in masked[:8])
    assert masked[8] == QSA_TAIL_BIAS


def test_top_k_anchor_tail_then_block_order():
    """手算锚点：10 cell = 2 整块 + 2 尾；默认预算 2051 → width=10。

    尾块 bias 1e9 排最前（同分低 index：8,9），块 1（2.0）的 4,5,6,7，
    块 0（1.0）的 0,1,2,3。
    """
    scores = qsa_expand_scores([1.0, 2.0], n_kv=10, ratio=4)
    assert qsa_top_k(scores) == [8, 9, 4, 5, 6, 7, 0, 1, 2, 3]


def test_top_k_anchor_tie_lower_index_first():
    """手算锚点：全并列 → 低 index 优先；width = min(10, 2+4-1)=5。"""
    scores = [0.5] * 10
    assert qsa_top_k(scores, top_k=2, ratio=4) == [0, 1, 2, 3, 4]


def test_top_k_candidate_less_than_budget():
    # n_kv=3 < ratio：无整块 → 全部是尾块（1e9），预算 2051 取全部 3 个
    scores = qsa_expand_scores([], n_kv=3, ratio=4)
    assert scores == [QSA_TAIL_BIAS] * 3
    assert qsa_top_k(scores, ratio=4) == [0, 1, 2]


def test_top_k_block_boundary_budget_arithmetic():
    # n_kv=3000, top_k=2048, ratio=4 → width = 2051（整块 512*4 + 尾 3）
    scores = [0.0] * 3000
    sel = qsa_top_k(scores, top_k=2048, ratio=4)
    assert len(sel) == 2051
    # 8 cell 满块：top_k=2 → width=min(8,5)=5，块 1 全选 + 块 0 最低 index
    scores2 = qsa_expand_scores([0.0, 5.0], n_kv=8, ratio=4)
    assert qsa_top_k(scores2, top_k=2, ratio=4) == [4, 5, 6, 7, 0]


def test_top_k_deterministic_and_validates():
    scores = [0.3, 0.3, 0.9, 0.9, 0.1]
    assert qsa_top_k(scores, top_k=3, ratio=4) == qsa_top_k(scores, top_k=3, ratio=4)
    with pytest.raises(ValueError):
        qsa_top_k([], top_k=2)
    with pytest.raises(ValueError):
        qsa_top_k([1.0], top_k=0)
    with pytest.raises(ValueError):
        qsa_expand_scores([1.0, 2.0], n_kv=4, ratio=4)  # n_kv//ratio=1 != 2
    with pytest.raises(ValueError):
        qsa_expand_scores([1.0], n_kv=5, ratio=4, mask=[0.0])  # mask 长度不符


# ============================================================
# qsa_sparse_attn
# ============================================================


def test_sparse_attn_anchor_causal_mask_and_gqa():
    """手算锚点：2 q 头共享 1 kv 头，selected=[0,1,2]，q_pos=1 → 只见 0,1。

    q=[[1,0],[0,1]]；k0=[1,0], k1=[0,1], k2=[1,1]；
    v0=[1,0], v1=[0,1], v2=[2,2]；kq_scale=1。
    head0 logits=[1,0] → p=[e/(e+1), 1/(e+1)] → out=[p0, p1]。
    head1 logits=[0,1] → p=[1/(e+1), e/(e+1)] → out=[p0', p1']。
    """
    q = [[1.0, 0.0], [0.0, 1.0]]
    k = [[[1.0, 0.0]], [[0.0, 1.0]], [[1.0, 1.0]]]
    v = [[[1.0, 0.0]], [[0.0, 1.0]], [[2.0, 2.0]]]
    out = qsa_sparse_attn(q, k, v, selected=[0, 1, 2], q_pos=1, kq_scale=1.0, n_head_kv=1)
    e = math.exp(1.0)
    p0 = e / (e + 1.0)
    p1 = 1.0 / (e + 1.0)
    assert out[0] == pytest.approx([p0, p1], abs=1e-15)
    assert out[1] == pytest.approx([p1, p0], abs=1e-15)


def test_sparse_attn_cross_check_with_softmax_module():
    q = [[0.5, -0.25]]
    k = [[[0.1, 0.2]], [[0.3, -0.4]], [[0.9, 0.9]]]
    v = [[[1.0, 2.0]], [[3.0, 4.0]], [[5.0, 6.0]]]
    scale = 1.0 / 16.0
    out = qsa_sparse_attn(q, k, v, selected=[0, 1, 2], q_pos=2, kq_scale=scale, n_head_kv=1)
    logits = [scale * (0.5 * kc[0][0] - 0.25 * kc[0][1]) for kc in k]
    probs = softmax(logits)
    exp_out = [sum(probs[i] * v[i][0][d] for i in range(3)) for d in range(2)]
    assert out[0] == pytest.approx(exp_out, abs=1e-15)


def test_sparse_attn_future_only_selected_raises():
    q = [[1.0, 0.0]]
    k = [[[1.0, 0.0]], [[0.0, 1.0]]]
    v = [[[1.0, 0.0]], [[0.0, 1.0]]]
    with pytest.raises(ValueError):
        qsa_sparse_attn(q, k, v, selected=[1], q_pos=0, kq_scale=1.0, n_head_kv=1)
    with pytest.raises(ValueError):
        qsa_sparse_attn(q, k, v, selected=[5], q_pos=0, kq_scale=1.0, n_head_kv=1)


def test_sparse_attn_default_scale_and_deterministic():
    q = [[0.2, 0.4, 0.6, 0.8]]
    k = [[[0.1, 0.2, 0.3, 0.4]], [[0.5, 0.6, 0.7, 0.8]]]
    v = [[[1.0, 0.0, 0.0, 0.0]], [[0.0, 1.0, 0.0, 0.0]]]
    a = qsa_sparse_attn(q, k, v, selected=[0, 1], q_pos=1, n_head_kv=1)
    b = qsa_sparse_attn(q, k, v, selected=[0, 1], q_pos=1, n_head_kv=1)
    assert a == b
    # 默认 kq_scale = 1/16
    logits = [(0.2 * 0.1 + 0.4 * 0.2 + 0.6 * 0.3 + 0.8 * 0.4) / 16.0,
              (0.2 * 0.5 + 0.4 * 0.6 + 0.6 * 0.7 + 0.8 * 0.8) / 16.0]
    probs = softmax(logits)
    assert a[0][0] == pytest.approx(probs[0], abs=1e-15)
    assert a[0][1] == pytest.approx(probs[1], abs=1e-15)
