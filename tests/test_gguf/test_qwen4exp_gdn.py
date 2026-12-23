"""G00-pre GDN 标量参照测试（gguf/scalar/qwen4exp_gdn.py）。

覆盖：手算锚点（2×2 递推、零历史卷积、输入切分、sigmoid 门归一）、
与现有参照交叉（l2_norm / rms_norm / matmul）、确定性（两次重跑逐位相同）、
边界（切块历史一致、清零重放、非法输入）。
"""
from __future__ import annotations

import math
import random
import sys
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from gguf.scalar.activation import silu
from gguf.scalar.l2norm import l2_norm
from gguf.scalar.qwen4exp_gdn import (
    gdn_conv_step,
    gdn_input_project,
    gdn_norm_gated,
    gdn_prepare_qkv,
    gdn_recurrent_step,
)
from gguf.scalar.rmsnorm import rms_norm

# ============================================================
# 独立参照（按 delta-net-base.cpp:289-372 公式转写，不调用被测实现）
# ============================================================


def _ref_step(q, k, v, gate, beta, state):
    h_count = len(q)
    s_k = len(q[0])
    s_v = len(v[0])
    scale = 1.0 / math.sqrt(float(s_k))
    out = []
    new_state = []
    for h in range(h_count):
        g = math.exp(gate[h])
        s = [[state[h][i][j] * g for j in range(s_v)] for i in range(s_k)]
        sk = [sum(s[i][j] * k[h][i] for i in range(s_k)) for j in range(s_v)]
        d = [(v[h][j] - sk[j]) * beta[h] for j in range(s_v)]
        for i in range(s_k):
            for j in range(s_v):
                s[i][j] += k[h][i] * d[j]
        out.append([sum(s[i][j] * (q[h][i] * scale) for i in range(s_k)) for j in range(s_v)])
        new_state.append(s)
    return out, new_state


# ============================================================
# 手算锚点：gdn_recurrent_step
# ============================================================


def test_recurrent_step_anchor_from_zero_state():
    """手算锚点 1：零状态单步 2×2。

    q=[1,0], k=[1,0], v=[0,1], gate=0, beta=0.5, state=0。
    sk=0 → d=[0,0.5] → S=[[0,0.5],[0,0]] →
    out = Sᵀ·(q/√2) = [0, 0.5/√2]。
    """
    out, st = gdn_recurrent_step(
        q=[[1.0, 0.0]],
        k=[[1.0, 0.0]],
        v=[[0.0, 1.0]],
        gate=[0.0],
        beta=[0.5],
        state=[[[0.0, 0.0], [0.0, 0.0]]],
    )
    assert st[0][0] == [0.0, 0.5]
    assert st[0][1] == [0.0, 0.0]
    assert out[0][0] == 0.0
    assert out[0][1] == pytest.approx(0.5 / math.sqrt(2.0), rel=0, abs=1e-15)


def test_recurrent_step_anchor_nonzero_state_delta():
    """手算锚点 2：非零状态 delta 规则（beta=1, gate=0）。

    S=[[1,2],[3,4]], q=[1,0], k=[0,1], v=[0,0]。
    sk = Sᵀk = [3,4]; d = -sk = [-3,-4]; S[1,:] += d → [[1,2],[0,0]];
    out = Sᵀ(q/√2) = [1/√2, 2/√2]。
    """
    out, st = gdn_recurrent_step(
        q=[[1.0, 0.0]],
        k=[[0.0, 1.0]],
        v=[[0.0, 0.0]],
        gate=[0.0],
        beta=[1.0],
        state=[[[1.0, 2.0], [3.0, 4.0]]],
    )
    assert st[0] == [[1.0, 2.0], [0.0, 0.0]]
    assert out[0] == pytest.approx([1.0 / math.sqrt(2.0), 2.0 / math.sqrt(2.0)], abs=1e-15)


def test_recurrent_step_anchor_gate_decay():
    """手算锚点 3：gate 指数衰减（gate=ln 0.5 → 状态乘 0.5）。

    S=[[2,0],[0,2]], q=[1,1], k=[0,0], v=[0,0], beta=0 → S=[[1,0],[0,1]];
    out = Sᵀ(q/√2) = [1/√2, 1/√2]。
    """
    out, st = gdn_recurrent_step(
        q=[[1.0, 1.0]],
        k=[[0.0, 0.0]],
        v=[[0.0, 0.0]],
        gate=[math.log(0.5)],
        beta=[0.0],
        state=[[[2.0, 0.0], [0.0, 2.0]]],
    )
    assert st[0] == [[1.0, 0.0], [0.0, 1.0]]
    assert out[0] == pytest.approx([1.0 / math.sqrt(2.0)] * 2, abs=1e-15)


def test_recurrent_step_does_not_mutate_input_state():
    state = [[[1.0, 2.0], [3.0, 4.0]]]
    snapshot = [[[1.0, 2.0], [3.0, 4.0]]]
    gdn_recurrent_step([[1.0, 0.0]], [[0.0, 1.0]], [[1.0, 1.0]], [0.0], [0.5], state)
    assert state == snapshot


def test_recurrent_step_matches_independent_ref_multistep():
    rng = random.Random(7)
    heads, s_k, s_v = 2, 3, 3
    q = [[rng.uniform(-1, 1) for _ in range(s_k)] for _ in range(heads)]
    k = [[rng.uniform(-1, 1) for _ in range(s_k)] for _ in range(heads)]
    v = [[rng.uniform(-1, 1) for _ in range(s_v)] for _ in range(heads)]
    gate = [rng.uniform(-1, 0) for _ in range(heads)]
    beta = [rng.uniform(0, 1) for _ in range(heads)]
    state = [[[rng.uniform(-1, 1) for _ in range(s_v)] for _ in range(s_k)] for _ in range(heads)]

    st_ref = [[[x for x in row] for row in h] for h in state]
    st_got = [[[x for x in row] for row in h] for h in state]
    for _ in range(5):
        o_ref, st_ref = _ref_step(q, k, v, gate, beta, st_ref)
        o_got, st_got = gdn_recurrent_step(q, k, v, gate, beta, st_got)
        for h in range(heads):
            assert o_got[h] == pytest.approx(o_ref[h], rel=0, abs=1e-14)
            for i in range(s_k):
                assert st_got[h][i] == pytest.approx(st_ref[h][i], rel=0, abs=1e-14)


def test_recurrent_step_deterministic_two_runs():
    rng = random.Random(11)
    heads, d = 2, 4
    args = (
        [[rng.uniform(-1, 1) for _ in range(d)] for _ in range(heads)],
        [[rng.uniform(-1, 1) for _ in range(d)] for _ in range(heads)],
        [[rng.uniform(-1, 1) for _ in range(d)] for _ in range(heads)],
        [rng.uniform(-1, 0) for _ in range(heads)],
        [rng.uniform(0, 1) for _ in range(heads)],
        [[[rng.uniform(-1, 1) for _ in range(d)] for _ in range(d)] for _ in range(heads)],
    )
    o1, s1 = gdn_recurrent_step(*args)
    o2, s2 = gdn_recurrent_step(*args)
    assert o1 == o2 and s1 == s2  # 逐位相同


def test_recurrent_step_rejects_sk_sv_mismatch():
    with pytest.raises(ValueError):
        gdn_recurrent_step(
            [[1.0, 0.0]], [[1.0, 0.0]], [[1.0, 0.0, 0.0]], [0.0], [0.5],
            [[[0.0] * 3 for _ in range(2)]],
        )


# ============================================================
# 手算锚点：gdn_conv_step
# ============================================================


def test_conv_step_zero_history_anchor():
    """手算锚点：零历史 + kernel 单 tap。

    channels=2, K=4, hist=0。kernel: ch0 tap0=1（读最旧历史=0），
    ch1 tap3=1（读当前 token）。
    则 ch0 输出全 silu(0)=0；ch1 输出 silu(qkv[t][1])。
    new_hist = padded 最后 3 行 = qkv（T=3 时）。
    """
    qkv = [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]
    hist = [[0.0, 0.0] for _ in range(3)]
    kernel = [[1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]]
    out, new_hist = gdn_conv_step(qkv, hist, kernel)
    for t, x in enumerate([2.0, 4.0, 6.0]):
        assert out[t][0] == 0.0
        assert out[t][1] == pytest.approx(x / (1.0 + math.exp(-x)), abs=1e-15)
    assert new_hist == qkv


def test_conv_step_nonzero_history_anchor():
    """手算锚点：非零历史 tap 顺序（tap0 读最旧历史）。

    channels=1, K=4, hist=[1,2,3]（oldest-first）, qkv=[[4]], kernel=[1,10,100,1000]。
    padded=[1,2,3,4] → sum = 1*1 + 2*10 + 3*100 + 4*1000 = 4321 → silu(4321)。
    """
    out, new_hist = gdn_conv_step(
        [[4.0]], [[1.0], [2.0], [3.0]], [[1.0, 10.0, 100.0, 1000.0]]
    )
    x = 4321.0
    assert out[0][0] == pytest.approx(x / (1.0 + math.exp(-x)), abs=1e-12)
    assert new_hist == [[2.0], [3.0], [4.0]]


def test_conv_step_chunked_matches_single_shot_and_clear_replay():
    rng = random.Random(3)
    channels, k_size = 3, 4
    qkv = [[rng.uniform(-1, 1) for _ in range(channels)] for _ in range(5)]
    kernel = [[rng.uniform(-1, 1) for _ in range(k_size)] for _ in range(channels)]
    zero_hist = [[0.0] * channels for _ in range(k_size - 1)]

    full_out, full_hist = gdn_conv_step(qkv, zero_hist, kernel)

    # 切块：2 + 3
    out_a, hist_a = gdn_conv_step(qkv[:2], zero_hist, kernel)
    out_b, hist_b = gdn_conv_step(qkv[2:], hist_a, kernel)
    assert out_a + out_b == full_out
    assert hist_b == full_hist

    # 清零后可重放（与首次逐位相同）
    replay_out, replay_hist = gdn_conv_step(qkv, zero_hist, kernel)
    assert replay_out == full_out and replay_hist == full_hist


def test_conv_step_deterministic_and_validates():
    qkv = [[1.0, 2.0]]
    hist = [[0.0, 0.0], [0.0, 0.0], [0.0, 0.0]]
    kernel = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]]
    a = gdn_conv_step(qkv, hist, kernel)
    b = gdn_conv_step(qkv, hist, kernel)
    assert a == b
    with pytest.raises(ValueError):
        gdn_conv_step(qkv, hist[:2], kernel)


# ============================================================
# 手算锚点：gdn_input_project
# ============================================================


def test_input_project_anchor_split_and_gates():
    """手算锚点：小维度融合切分。

    n_embd=2, n_k_heads=1, n_v_heads=2, head_dim=2 → qkv_dim=8, z_dim=4。
    w_qkv_gate 第 i 行 = [i+1, 0] → 输出 [1..12]；x=[1,0] → qkv=[1..8],
    z=[9..12]。w_beta_alpha: 前 2 行 [1,0]（beta logit=1）、后 2 行 [0,1]
    （alpha logit=0）；ssm_dt=[0,0], ssm_a=[-1,-2]。
    beta=sigmoid(1)；gate=softplus(0)*[-1,-2]=ln2*[-1,-2]。
    """
    x = [[1.0, 0.0]]
    w_qz = [[float(i + 1), 0.0] for i in range(12)]
    w_ba = [[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, 1.0]]
    qkv, z, beta, gate = gdn_input_project(
        x, w_qz, w_ba, [0.0, 0.0], [-1.0, -2.0],
        n_embd=2, n_k_heads=1, n_v_heads=2, head_dim=2,
    )
    assert qkv == [[float(v) for v in range(1, 9)]]
    assert z == [[9.0, 10.0, 11.0, 12.0]]
    assert beta[0] == pytest.approx([1.0 / (1.0 + math.exp(-1.0))] * 2, abs=1e-15)
    assert gate[0] == pytest.approx([math.log(2.0) * -1.0, math.log(2.0) * -2.0], abs=1e-15)


def test_input_project_batched_and_deterministic():
    rng = random.Random(5)
    n_embd, nk, nv, hd = 3, 1, 2, 2
    qkv_dim = 2 * nk * hd + nv * hd
    z_dim = nv * hd
    x = [[rng.uniform(-1, 1) for _ in range(n_embd)] for _ in range(2)]
    w_qz = [[rng.uniform(-1, 1) for _ in range(n_embd)] for _ in range(qkv_dim + z_dim)]
    w_ba = [[rng.uniform(-1, 1) for _ in range(n_embd)] for _ in range(2 * nv)]
    dt = [rng.uniform(-1, 1) for _ in range(nv)]
    a = [rng.uniform(-2, -0.1) for _ in range(nv)]
    r1 = gdn_input_project(x, w_qz, w_ba, dt, a, n_embd, nk, nv, hd)
    r2 = gdn_input_project(x, w_qz, w_ba, dt, a, n_embd, nk, nv, hd)
    assert r1 == r2
    assert len(r1[0]) == 2 and len(r1[0][0]) == qkv_dim
    assert len(r1[1][0]) == z_dim
    assert len(r1[2][0]) == nv and len(r1[3][0]) == nv


def test_input_project_rejects_bad_shapes():
    with pytest.raises(ValueError):
        gdn_input_project([[1.0, 0.0]], [[1.0, 0.0]] * 11, [[0.0, 0.0]] * 4,
                          [0.0, 0.0], [-1.0, -1.0], 2, 1, 2, 2)


# ============================================================
# 手算锚点：gdn_prepare_qkv（L2 归一 + 周期重复）
# ============================================================


def test_prepare_qkv_anchor_l2_and_repeat():
    """手算锚点：q=[3,4], k=[1,2], v=[5,6],[7,8]；eps=1e-6。

    l2_norm([3,4]) = [3,4]/sqrt(25+1e-6)；q/k 重复到 2 个 v 头。
    """
    row = [3.0, 4.0, 1.0, 2.0, 5.0, 6.0, 7.0, 8.0]
    q, k, v = gdn_prepare_qkv(row, n_k_heads=1, n_v_heads=2, head_dim=2, eps=1e-6)
    denom_q = math.sqrt(25.0 + 1e-6)
    denom_k = math.sqrt(5.0 + 1e-6)
    exp_q = [3.0 / denom_q, 4.0 / denom_q]
    exp_k = [1.0 / denom_k, 2.0 / denom_k]
    assert q == [exp_q, exp_q]
    assert k == [exp_k, exp_k]
    assert v == [[5.0, 6.0], [7.0, 8.0]]


def test_prepare_qkv_cross_check_with_l2norm_module():
    row = [0.3, -0.7, 1.2, 0.5, -0.4, 0.9, 0.1, 0.2]
    q, k, _ = gdn_prepare_qkv(row, 1, 2, 2, eps=1e-6)
    assert q[0] == l2_norm([0.3, -0.7], 1e-6)
    assert k[1] == l2_norm([1.2, 0.5], 1e-6)


# ============================================================
# 手算锚点：gdn_norm_gated（sigmoid 门）
# ============================================================


def test_norm_gated_anchor_and_cross_check():
    """手算锚点：output=[3,4], weight=[1,1], z=[0,0] → rms 归一 × 0.5。"""
    eps = 1e-6
    out = gdn_norm_gated([[3.0, 4.0]], [1.0, 1.0], [[0.0, 0.0]], eps=eps)
    scale = 1.0 / math.sqrt((9.0 + 16.0) / 2.0 + eps)
    assert out[0] == pytest.approx([3.0 * scale * 0.5, 4.0 * scale * 0.5], abs=1e-15)
    # 交叉：z=0 时就是 rms_norm * 0.5
    ref = rms_norm([3.0, 4.0], eps, [1.0, 1.0])
    assert out[0] == pytest.approx([r * 0.5 for r in ref], abs=1e-15)


def test_norm_gated_sigmoid_not_silu_and_deterministic():
    out1 = gdn_norm_gated([[1.0, -2.0]], [2.0, 0.5], [[1.0, -1.0]], eps=1e-6)
    out2 = gdn_norm_gated([[1.0, -2.0]], [2.0, 0.5], [[1.0, -1.0]], eps=1e-6)
    assert out1 == out2
    normed = rms_norm([1.0, -2.0], 1e-6, [2.0, 0.5])
    sig = [1.0 / (1.0 + math.exp(-1.0)), 1.0 / (1.0 + math.exp(1.0))]
    assert out1[0] == pytest.approx([normed[i] * sig[i] for i in range(2)], abs=1e-15)


def test_silu_helper_matches_activation_module():
    # 卷积后 silu 与已合入 activation.silu 一致（交叉）
    qkv = [[2.0, -3.0]]
    hist = [[0.0, 0.0] for _ in range(3)]
    kernel = [[0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0]]
    out, _ = gdn_conv_step(qkv, hist, kernel)
    assert out[0] == silu([2.0, -3.0])
