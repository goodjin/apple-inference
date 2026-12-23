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


# ============================================================
# 手算锚点：gdn_norm_gated 的 weight≠1（gamma 逐元素缩放，找茬 N5）
# ============================================================


def test_norm_gated_anchor_weight_not_one():
    """手算锚点：output=[3,4], weight=[2,0.5], z=[0,0]。

    rms = sqrt((9+16)/2 + 1e-6)；y = [3/rms*2, 4/rms*0.5] × sigmoid(0)=0.5
        = [3/rms, 1/rms]。
    """
    eps = 1e-6
    rms = math.sqrt(12.5 + eps)
    out = gdn_norm_gated([[3.0, 4.0]], [2.0, 0.5], [[0.0, 0.0]], eps=eps)
    assert out[0] == pytest.approx([3.0 / rms, 1.0 / rms], abs=1e-15)


# ============================================================
# 手算锚点：gdn_prepare_qkv 多头周期重复（n_k=2 → n_v=4，找茬 N9）
# ============================================================


def test_prepare_qkv_multihead_repeat_rotation():
    """手算锚点：2 个 k 头 → 4 个 v 头，v 头 h 用 k 头 h % 2。

    q 头 = [3,4], [0,5]；k 头 = [1,2], [6,8]；v 头 = 4 个 2 维向量。
    期望轮转：头 0/2 用 k 头 0，头 1/3 用 k 头 1（不是全用头 0）。
    """
    eps = 1e-6
    row = [
        3.0, 4.0, 0.0, 5.0,        # q（2 头 × 2 维）
        1.0, 2.0, 6.0, 8.0,        # k（2 头 × 2 维）
        10.0, 11.0, 12.0, 13.0,    # v（4 头 × 2 维）
        14.0, 15.0, 16.0, 17.0,
    ]
    q, k, v = gdn_prepare_qkv(row, n_k_heads=2, n_v_heads=4, head_dim=2, eps=eps)
    q0 = [3.0 / math.sqrt(25.0 + eps), 4.0 / math.sqrt(25.0 + eps)]
    q1 = [0.0, 5.0 / math.sqrt(25.0 + eps)]
    k0 = [1.0 / math.sqrt(5.0 + eps), 2.0 / math.sqrt(5.0 + eps)]
    k1 = [6.0 / math.sqrt(100.0 + eps), 8.0 / math.sqrt(100.0 + eps)]
    assert q == [pytest.approx(q0, abs=1e-15), pytest.approx(q1, abs=1e-15),
                 pytest.approx(q0, abs=1e-15), pytest.approx(q1, abs=1e-15)]
    assert k == [pytest.approx(k0, abs=1e-15), pytest.approx(k1, abs=1e-15),
                 pytest.approx(k0, abs=1e-15), pytest.approx(k1, abs=1e-15)]
    assert q[0] != q[1] and k[0] != k[1]  # 确实按 k 头轮转，不是全取头 0
    assert v == [[10.0, 11.0], [12.0, 13.0], [14.0, 15.0], [16.0, 17.0]]


# ============================================================
# 溢出与 NaN 约定（评审① / 找茬 N8）
# ============================================================


def test_recurrent_step_gate_overflow_yields_inf_not_raise():
    """gate=1000：math.exp 溢出时 g 取 +inf（与源码 f32 一致），不抛异常。"""
    state = [[[1.0, 0.0], [0.0, 0.0]]]
    out, new_state = gdn_recurrent_step(
        [[1.0, 0.0]], [[1.0, 0.0]], [[1.0, 0.0]], [1000.0], [1.0], state
    )
    # s = state * inf = [[inf, nan], [nan, nan]] → d/out 全部 NaN（C f32 同）
    assert math.isnan(new_state[0][0][0])
    assert math.isnan(out[0][0])
    # 负无穷侧 gate：exp 下溢为 0（衰减到零）不抛错；delta 写入仍发生：
    # s = 0 → d = (v - 0)*1 = [1,0] → s[0][0] = 1；out[0][0] = 1 * (q[0]/√2) = 1/√2
    out2, st2 = gdn_recurrent_step(
        [[1.0, 0.0]], [[1.0, 0.0]], [[1.0, 0.0]], [-1000.0], [1.0], state
    )
    assert st2[0][0][0] == 1.0
    assert out2[0][0] == pytest.approx(1.0 / math.sqrt(2.0), abs=1e-15)


def test_nan_input_propagates_as_nan():
    """约定（找茬 N8）：NaN 输入不被拒绝，按 IEEE-754 一路传播为 NaN 结果。"""
    state = [[[0.0, 0.0], [0.0, 0.0]]]
    out, new_state = gdn_recurrent_step(
        [[1.0, 0.0]], [[1.0, 0.0]], [[float("nan"), 0.0]], [0.0], [1.0], state
    )
    # 只有 v[0] 是 NaN 且 k=[1,0]：只有第 0 列被污染，第 1 列保持 0
    assert math.isnan(out[0][0]) and out[0][1] == 0.0
    assert math.isnan(new_state[0][0][0]) and new_state[0][1][1] == 0.0


# ============================================================
# 真 dump 核对：ssm_beta_alpha 切分（找茬 B1，多层，测真 dump 时跳过）
# ============================================================

_GEN_CLEAN_DUMP = Path(
    "/Users/good/local-ai/apps/apple-inference/.worktrees/integration/.runs/"
    "G00-oracle-g4/logs/gen-clean.out"
)
_NEED_DUMP = pytest.mark.skipif(not _GEN_CLEAN_DUMP.exists(), reason="缺 gen-clean.out 实测 dump，跳过")

# 每项：(层, (beta_alpha 行, beta 行, alpha 行), beta_alpha 首 3 值, beta_alpha 末 3 值,
#        beta 首 3 值, alpha 末 3 值, sum(beta_alpha), sum(beta), sum(alpha))。
# 期望值抄自 gen-clean.out（f32 4 位小数打印，行号如各项注释），16 个 SSM 层，
# 含 PLE 特殊层 0 与非 PLE 的普通 SSM 层。
BETA_ALPHA_LAYER_ANCHORS = [
    # 层 0: gen-clean.out:495 (beta_alpha) / :543 (beta) / :502 (alpha)
    (0, (495, 543, 502),
     (3.5713, -2.1292, 3.0339), (-1.7158, 2.6714, 6.2061),
     (3.5713, -2.1292, 3.0339), (-1.7158, 2.6714, 6.2061),
     107.020554, 87.14991, 19.870634),
    # 层 1: gen-clean.out:2246 / :2294 / :2253
    (1, (2246, 2294, 2253),
     (2.7655, -0.2198, -1.4749), (-0.8395, 0.1138, 3.1971),
     (2.7655, -0.2198, -1.4749), (-0.8395, 0.1138, 3.1971),
     67.771935, 26.322578, 41.449356),
    # 层 2: gen-clean.out:3465 / :3513 / :3472
    (2, (3465, 3513, 3472),
     (0.0591, 0.956, 3.4634), (3.6349, 0.1123, 2.7787),
     (0.0591, 0.956, 3.4634), (3.6349, 0.1123, 2.7787),
     143.680969, 47.642086, 96.038887),
    # 层 4: gen-clean.out:5941 / :5989 / :5948
    (4, (5941, 5989, 5948),
     (1.9317, 1.5178, -0.3746), (0.1498, 3.672, 2.9912),
     (1.9317, 1.5178, -0.3746), (0.1498, 3.672, 2.9912),
     98.648445, 37.382919, 61.265545),
    # 层 5: gen-clean.out:7160 / :7208 / :7167
    (5, (7160, 7208, 7167),
     (2.0898, -1.0558, 0.2652), (2.0541, 1.9164, 1.3075),
     (2.0898, -1.0558, 0.2652), (2.0541, 1.9164, 1.3075),
     89.355286, 20.167486, 69.187805),
    # 层 6: gen-clean.out:8379 / :8427 / :8386
    (6, (8379, 8427, 8386),
     (1.2658, 4.5647, 1.1705), (1.6023, 1.3814, 4.7361),
     (1.2658, 4.5647, 1.1705), (1.6023, 1.3814, 4.7361),
     135.679092, 70.672371, 65.006706),
    # 层 8: gen-clean.out:10848 / :10896 / :10855
    (8, (10848, 10896, 10855),
     (-1.1837, 3.6426, -0.1016), (2.0649, 2.1662, 4.3161),
     (-1.1837, 3.6426, -0.1016), (2.0649, 2.1662, 4.3161),
     105.35881, 35.554958, 69.803856),
    # 层 9: gen-clean.out:12067 / :12115 / :12074
    (9, (12067, 12115, 12074),
     (0.1546, 1.472, 2.403), (1.2394, 2.2812, 1.3735),
     (0.1546, 1.472, 2.403), (1.2394, 2.2812, 1.3735),
     116.808128, 35.785206, 81.022926),
    # 层 10: gen-clean.out:13286 / :13334 / :13293
    (10, (13286, 13334, 13293),
     (1.1986, 5.0509, 3.6288), (4.4734, 3.1966, 2.159),
     (1.1986, 5.0509, 3.6288), (4.4734, 3.1966, 2.159),
     123.594376, 29.328266, 94.266098),
    # 层 13: gen-clean.out:16974 / :17022 / :16981
    (13, (16974, 17022, 16981),
     (0.0083, 1.9275, -0.5281), (0.617, 1.812, 2.0448),
     (0.0083, 1.9275, -0.5281), (0.617, 1.812, 2.0448),
     66.301781, 2.299522, 64.002258),
    # 层 17: gen-clean.out:21881 / :21929 / :21888
    (17, (21881, 21929, 21888),
     (1.603, 3.1285, 5.3918), (1.1373, 1.0214, 1.2856),
     (1.603, 3.1285, 5.3918), (1.1373, 1.0214, 1.2856),
     96.980759, 28.650188, 68.330589),
    # 层 22: gen-clean.out:28007 / :28055 / :28014
    (22, (28007, 28055, 28014),
     (-0.1678, 2.3207, 0.2737), (2.2624, 5.21, 3.8572),
     (-0.1678, 2.3207, 0.2737), (2.2624, 5.21, 3.8572),
     123.822617, 29.379013, 94.443604),
    # 层 26: gen-clean.out:32914 / :32962 / :32921
    (26, (32914, 32962, 32921),
     (4.1718, 4.4583, -1.3151), (2.53, 2.903, 4.2673),
     (4.1718, 4.4583, -1.3151), (2.53, 2.903, 4.2673),
     132.287491, 56.770695, 75.516815),
    # 层 30: gen-clean.out:37821 / :37869 / :37828
    (30, (37821, 37869, 37828),
     (5.3645, 2.5299, 1.5913), (4.0269, 1.6862, 1.6154),
     (5.3645, 2.5299, 1.5913), (4.0269, 1.6862, 1.6154),
     171.279037, 63.209984, 108.069084),
    # 层 34: gen-clean.out:42728 / :42776 / :42735
    (34, (42728, 42776, 42735),
     (5.2646, 3.784, 0.9914), (3.4468, 3.1663, 2.3779),
     (5.2646, 3.784, 0.9914), (3.4468, 3.1663, 2.3779),
     124.553909, 48.399174, 76.154701),
    # 层 38: gen-clean.out:47635 / :47683 / :47642
    (38, (47635, 47683, 47642),
     (6.7351, 1.8415, 3.3521), (2.1513, -0.2967, 1.3359),
     (6.7351, 1.8415, 3.3521), (2.1513, -0.2967, 1.3359),
     148.201263, 93.81189, 54.389393),
]

_SUM_TOL = 1e-4  # 4 位小数打印 + f32 累加：30 层实测最大差 7.7e-5


def _dump_node_at(lines, line_no):
    """解析 gen-clean.out 第 line_no 行起的节点块 → (name, header, nums, sum)。"""
    import re

    header = lines[line_no - 1]
    m = re.match(r"^common_debug_cb_eval:\s+(\S+) = \(f32\)(.*)$", header)
    assert m, f"第 {line_no} 行不是节点头：{header!r}"
    j = line_no  # 0-based，指向头行的下一行
    block = []
    while j < len(lines) and "sum =" not in lines[j]:
        block.append(lines[j])
        j += 1
    assert j < len(lines), f"第 {line_no} 行起的节点块缺 sum 行"
    total = float(lines[j].split("sum =")[1].strip())
    nums = [float(x) for x in re.findall(r"-?\d+\.\d+", " ".join(block))]
    return m.group(1), m.group(2).strip(), nums, total


@_NEED_DUMP
def test_beta_alpha_split_multilayer_anchors():
    """B1：16 个 SSM 层逐层核对 beta/alpha 切分（期望值写死，行号可回查 dump）。"""
    assert len(BETA_ALPHA_LAYER_ANCHORS) >= 10
    lines = _GEN_CLEAN_DUMP.read_text(errors="replace").splitlines()
    for layer, (ln_ba, ln_b, ln_a), ba_f, ba_l, b_f, a_l, s_ba, s_b, s_a in BETA_ALPHA_LAYER_ANCHORS:
        name_ba, _, nums_ba, sum_ba = _dump_node_at(lines, ln_ba)
        name_b, hdr_b, nums_b, sum_b = _dump_node_at(lines, ln_b)
        name_a, hdr_a, nums_a, sum_a = _dump_node_at(lines, ln_a)
        assert (name_ba, name_b, name_a) == (
            f"beta_alpha-{layer}", f"beta-{layer}", f"alpha-{layer}")
        # 写死的期望值与 dump 行号一致（防止引用漂移）
        assert tuple(nums_ba[:3]) == ba_f and tuple(nums_ba[-3:]) == ba_l
        assert tuple(nums_b[:3]) == b_f and tuple(nums_a[-3:]) == a_l
        assert (sum_ba, sum_b, sum_a) == pytest.approx((s_ba, s_b, s_a), abs=1e-6)
        # 切分规则：beta 首 3 == beta_alpha 首 3；alpha 末 3 == beta_alpha 末 3
        assert nums_b[:3] == nums_ba[:3]
        assert nums_a[-3:] == nums_ba[-3:]
        assert sum_b + sum_a == pytest.approx(sum_ba, abs=_SUM_TOL)
        # 视图形态：beta {1,32,1,1}、alpha {32,1,1,1}，均为连续 VIEW
        assert "VIEW(beta_alpha-%d{" % layer in hdr_b or "VIEW(beta_alpha-%d " % layer in hdr_b
        assert hdr_b.endswith("= {1, 32, 1, 1}")
        assert hdr_a.endswith("= {32, 1, 1, 1}")


@_NEED_DUMP
def test_beta_alpha_split_all_ssm_layers_sweep():
    """B1（全量扫）：dump 中全部 30 个 SSM 层都满足同一套切分关系。"""
    import re

    lines = _GEN_CLEAN_DUMP.read_text(errors="replace").splitlines()
    pat = re.compile(r"^common_debug_cb_eval:\s+(beta_alpha|beta|alpha)-(\d+) = \(f32\)")
    nodes = {}
    for idx, line in enumerate(lines, start=1):
        m = pat.match(line)
        if not m:
            continue
        kind, layer = m.group(1), int(m.group(2))
        name, hdr, nums, total = _dump_node_at(lines, idx)
        assert name == f"{kind}-{layer}"
        nodes[(kind, layer)] = (hdr, nums, total)
    layers = sorted(L for (k, L) in nodes if k == "beta_alpha")
    # ATTN 层（3,7,...,39）没有 beta_alpha 节点；SSM 层共 30 个
    assert layers == [i for i in range(40) if i % 4 != 3]
    assert len(layers) == 30
    for L in layers:
        hdr_ba, nums_ba, sum_ba = nodes[("beta_alpha", L)]
        hdr_b, nums_b, sum_b = nodes[("beta", L)]
        hdr_a, nums_a, sum_a = nodes[("alpha", L)]
        assert nums_b[:3] == nums_ba[:3], f"层 {L} beta 首 3 值不等于 beta_alpha 首 3 值"
        assert nums_a[-3:] == nums_ba[-3:], f"层 {L} alpha 末 3 值不等于 beta_alpha 末 3 值"
        assert sum_b + sum_a == pytest.approx(sum_ba, abs=_SUM_TOL), f"层 {L} sum 不守恒"
        assert hdr_b.endswith("= {1, 32, 1, 1}")
        assert hdr_a.endswith("= {32, 1, 1, 1}")
