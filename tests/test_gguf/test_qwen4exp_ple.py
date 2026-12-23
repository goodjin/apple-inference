"""G00-pre PLE 标量参照测试（gguf/scalar/qwen4exp_ple.py）。

覆盖：手算锚点（位置 0 前导 token 口径、小表哈希、零历史/膨胀卷积、
注入图三路相加）、真实 KV 常量与 64 位回绕、确定性、边界（切块/清零重放）、
以及真模型 dump sum 量级交叉（oracle 档 ③ 粗筛，缺模型文件则跳过）。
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
from gguf.scalar.qwen4exp_ple import (
    QWEN4_PLE_EOS_TOKEN_ID,
    QWEN4_PLE_HEAD_OFFSETS,
    QWEN4_PLE_HEAD_VOCAB_SIZES,
    QWEN4_PLE_LAYER_MULTIPLIERS,
    ple_context,
    ple_conv_step,
    ple_hash_rows,
    ple_inject,
)
from gguf.scalar.rmsnorm import rms_norm

MODEL_SHARD2 = Path(
    "/Users/good/local-ai/models/qwen4-35b-a3b-gguf/Qwen4-35B-A3B-Q4_K_M-00002-of-00003.gguf"
)

# ============================================================
# ple_context（位置 0 口径 + EOS 截断）
# ============================================================


def test_context_position_zero_reads_eos():
    """手算锚点：位置 0 无历史 → [token, 248044, 248044]（不是 pad/248046）。"""
    assert ple_context(100) == [100, QWEN4_PLE_EOS_TOKEN_ID, QWEN4_PLE_EOS_TOKEN_ID]
    assert QWEN4_PLE_EOS_TOKEN_ID == 248044
    assert ple_context(100, prev_tokens=()) == [100, 248044, 248044]


def test_context_prev_tokens_and_eos_cut():
    # 前驱由近到远：prev[0]=t-1, prev[1]=t-2
    assert ple_context(100, [5]) == [100, 5, 248044]
    assert ple_context(100, [5, 7]) == [100, 5, 7]
    # 前驱是 PLE EOS → 截断（它自己及更早都写成 EOS）
    assert ple_context(100, [248044]) == [100, 248044, 248044]
    assert ple_context(100, [5, 248044]) == [100, 5, 248044]
    # 缺失（None/负数）同样截断
    assert ple_context(100, [5, None]) == [100, 5, 248044]
    assert ple_context(100, [-1, 7]) == [100, 248044, 248044]
    # 248046 是 tokenizer eos，不是 PLE EOS → 当普通 token
    assert ple_context(100, [5, 248046]) == [100, 5, 248046]
    # 当前 token 自身是 EOS 不截断自己的上下文
    assert ple_context(248044, [5, 7]) == [248044, 5, 7]


def test_context_validates():
    with pytest.raises(ValueError):
        ple_context(1, [], n_gram=1)
    with pytest.raises(ValueError):
        ple_context("x", [])  # type: ignore[arg-type]


# ============================================================
# ple_hash_rows
# ============================================================


def test_hash_rows_small_table_anchor():
    """手算锚点：m=[3,5,7], vocab=[7,11,13,17], offsets=[0,100,200,300], ctx=[1,2,3]。

    n=2: mixed = 1*3 ^ 2*5 = 3 ^ 10 = 9 → row0 = 9%7 = 2, row1 = 9%11+100 = 109。
    n=3: mixed = 9 ^ 3*7 = 9 ^ 21 = 28 → row2 = 28%13+200 = 202, row3 = 28%17+300 = 311。
    """
    rows = ple_hash_rows(
        [1, 2, 3],
        layer_multipliers=[3, 5, 7],
        head_vocab_sizes=[7, 11, 13, 17],
        head_offsets=[0, 100, 200, 300],
        n_gram=3,
        heads_per_ngram=2,
    )
    assert rows == [2, 109, 202, 311]


def test_hash_rows_real_kv_ranges_and_wraparound():
    """真实 KV：16 个头、行号落在 [offset, offset+vocab)；uint64 回绕独立核对。"""
    ctx = ple_context(14556)  # 位置 0 的 "hello"
    assert ctx == [14556, 248044, 248044]
    rows = ple_hash_rows(ctx)
    assert len(rows) == 16
    for h, row in enumerate(rows):
        assert QWEN4_PLE_HEAD_OFFSETS[h] <= row < QWEN4_PLE_HEAD_OFFSETS[h] + QWEN4_PLE_HEAD_VOCAB_SIZES[h]
    # 独立核对（64 位回绕 + XOR）
    mask = (1 << 64) - 1
    m = QWEN4_PLE_LAYER_MULTIPLIERS
    mixed2 = ((ctx[0] * m[0]) & mask) ^ ((ctx[1] * m[1]) & mask)
    mixed3 = mixed2 ^ ((ctx[2] * m[2]) & mask)
    for h in range(8):
        assert rows[h] == mixed2 % QWEN4_PLE_HEAD_VOCAB_SIZES[h] + QWEN4_PLE_HEAD_OFFSETS[h]
    for h in range(8, 16):
        assert rows[h] == mixed3 % QWEN4_PLE_HEAD_VOCAB_SIZES[h] + QWEN4_PLE_HEAD_OFFSETS[h]

    # uint64 回绕口径（真实 token id 乘真实乘子不会溢出 2^64，用合成大乘子钉住回绕）：
    # 2^40 * 2^30 = 2^70 在 uint64 里回绕成 0
    rows_wrap = ple_hash_rows(
        [2 ** 40, 2 ** 40, 1],
        layer_multipliers=[2 ** 30, 2 ** 30, 1],
        head_vocab_sizes=[7, 11, 13, 17],
        head_offsets=[0, 100, 200, 300],
        n_gram=3,
        heads_per_ngram=2,
    )
    # mixed2 = (2^70 & mask) ^ (2^70 & mask) = 0；mixed3 = 0 ^ 1 = 1
    assert rows_wrap == [0, 100, 201, 301]


def test_hash_rows_deterministic_and_validates():
    ctx = [7, 8, 9]
    assert ple_hash_rows(ctx) == ple_hash_rows(ctx)
    with pytest.raises(ValueError):
        ple_hash_rows([7, 8])  # len != n_gram=3
    with pytest.raises(ValueError):
        ple_hash_rows([7, 8, 9], head_vocab_sizes=[1] * 8)  # 长度 != 16


# ============================================================
# ple_conv_step（核宽 4、膨胀 3、历史 9）
# ============================================================


def test_conv_step_zero_history_anchor():
    """手算锚点：零历史，ch0 tap0（读最旧历史=0）→ 0；ch1 tap3（读当前）→ silu(2)。"""
    x = [[1.0, 2.0]]
    hist = [[0.0, 0.0] for _ in range(9)]
    kernel = [[1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]]
    out, new_hist = ple_conv_step(x, hist, kernel)
    assert out[0][0] == 0.0
    assert out[0][1] == pytest.approx(2.0 / (1.0 + math.exp(-2.0)), abs=1e-15)
    assert new_hist == [[0.0, 0.0] for _ in range(8)] + [[1.0, 2.0]]


def test_conv_step_dilation_tap_anchor():
    """手算锚点：膨胀 3 → tap k 读 padded[t + 3k]。

    hist[0]=1（t-9）, hist[3]=2（t-6）, hist[6]=3（t-3）, x=[4]；
    kernel=[1,10,100,1000] → 1+20+300+4000=4321 → silu(4321)。
    """
    hist = [[0.0] for _ in range(9)]
    hist[0] = [1.0]
    hist[3] = [2.0]
    hist[6] = [3.0]
    out, _ = ple_conv_step([[4.0]], hist, [[1.0, 10.0, 100.0, 1000.0]])
    v = 4321.0
    assert out[0][0] == pytest.approx(v / (1.0 + math.exp(-v)), abs=1e-12)


def test_conv_step_chunked_and_clear_replay():
    rng_vals = [[0.1 * i + 0.01 * c for c in range(2)] for i in range(4)]
    kernel = [[0.5, -0.25, 0.125, 0.0625], [0.3, 0.2, 0.1, -0.4]]
    zero_hist = [[0.0, 0.0] for _ in range(9)]
    full_out, full_hist = ple_conv_step(rng_vals, zero_hist, kernel)
    a_out, a_hist = ple_conv_step(rng_vals[:1], zero_hist, kernel)
    b_out, b_hist = ple_conv_step(rng_vals[1:], a_hist, kernel)
    assert a_out + b_out == full_out
    assert b_hist == full_hist
    replay_out, replay_hist = ple_conv_step(rng_vals, zero_hist, kernel)
    assert replay_out == full_out and replay_hist == full_hist


def test_conv_step_validates():
    with pytest.raises(ValueError):
        ple_conv_step([[1.0]], [[0.0] for _ in range(8)], [[1.0, 0.0, 0.0, 0.0]])  # 历史需 9 行


# ============================================================
# ple_inject 手算锚点（n_embd=2, hc=2, emb_len=2）
# ============================================================


def _inject_anchor_inputs():
    hidden = [[[1.0, 0.0], [0.0, 1.0]]]
    ple_emb = [[1.0, 2.0]]
    ple_key = [[1.0, 0.0], [0.0, 1.0], [1.0, 0.0], [0.0, 1.0]]  # → [1,2,1,2]
    ple_value = [[1.0, 0.0], [0.0, 1.0]]  # → value=[1,2]
    ones4 = [1.0, 1.0, 1.0, 1.0]
    conv_w = [[0.0, 0.0, 0.0, 1.0], [0.0] * 4, [0.0] * 4, [0.0] * 4]
    hist = [[0.0] * 4 for _ in range(9)]
    return hidden, ple_emb, ple_key, ple_value, ones4, ones4, ones4, conv_w, hist


def test_inject_anchor_hand_computed():
    """手算锚点：完整注入图（key/value 投影、signed-sqrt 门、逐流 norm、卷积、三路相加）。

    rms_k = sqrt(2.5+eps), rms_q = sqrt(0.5+eps), a = rms_k*rms_q*sqrt(2)。
    s0 = 1/a, s1 = 2/a → gate_c = sigmoid(sqrt(s_c))。
    gated = value * gate_c；逐流 rms 归一后两流都是 [1,2]/sqrt(2.5+eps)（gate 抵消）。
    conv（ch0 tap3=1）→ silu(1/sqrt(2.5+eps)) 只在 ch0。
    out = hidden + gated + conv。
    """
    eps = 1e-6
    args = _inject_anchor_inputs()
    new_hidden, new_hist = ple_inject(
        *args, eps=eps, n_embd=2, hc=2, kernel_size=4, dilation=3
    )
    rms_k = math.sqrt(2.5 + eps)
    rms_q = math.sqrt(0.5 + eps)
    a = rms_k * rms_q * math.sqrt(2.0)
    g0 = 1.0 / (1.0 + math.exp(-math.sqrt(1.0 / a)))
    g1 = 1.0 / (1.0 + math.exp(-math.sqrt(2.0 / a)))
    # 逐流 norm：rms([g, 2g]) = sqrt(2.5*g^2 + eps)（eps 不随 g 缩放）
    rms0 = math.sqrt(2.5 * g0 * g0 + eps)
    rms1 = math.sqrt(2.5 * g1 * g1 + eps)
    norm0 = [g0 / rms0, 2.0 * g0 / rms0]
    norm1 = [g1 / rms1, 2.0 * g1 / rms1]
    c0 = norm0[0] / (1.0 + math.exp(-norm0[0]))  # silu(conv ch0)
    exp = [
        1.0 + 1.0 * g0 + c0,   # c0,d0：hidden 1 + gated 1*g0 + conv silu
        0.0 + 2.0 * g0 + 0.0,  # c0,d1
        0.0 + 1.0 * g1 + 0.0,  # c1,d0
        1.0 + 2.0 * g1 + 0.0,  # c1,d1
    ]
    got = [new_hidden[0][0][0], new_hidden[0][0][1], new_hidden[0][1][0], new_hidden[0][1][1]]
    assert got == pytest.approx(exp, abs=1e-14)
    # 新历史 = 8 行零 + 归一后的 gated（流优先布局：流0 两维 + 流1 两维）
    norm_row = norm0 + norm1
    assert new_hist[-1] == pytest.approx(norm_row, abs=1e-14)
    assert new_hist[:-1] == [[0.0] * 4 for _ in range(8)]


def test_inject_anchor_cross_check_grouped_norm():
    """交叉：卷积输入（norm 行）与 rms_norm 模块逐值一致。"""
    eps = 1e-6
    args = _inject_anchor_inputs()
    _, new_hist = ple_inject(*args, eps=eps, n_embd=2, hc=2, kernel_size=4, dilation=3)
    rms_k = math.sqrt(2.5 + eps)
    rms_q = math.sqrt(0.5 + eps)
    a = rms_k * rms_q * math.sqrt(2.0)
    g0 = 1.0 / (1.0 + math.exp(-math.sqrt(1.0 / a)))
    g1 = 1.0 / (1.0 + math.exp(-math.sqrt(2.0 / a)))
    # 卷积输入（归一后的 gated）= rms_norm([g, 2g]) 逐流，与已合入 rms_norm 一致
    ref0 = rms_norm([g0, 2.0 * g0], eps, [1.0, 1.0])
    ref1 = rms_norm([g1, 2.0 * g1], eps, [1.0, 1.0])
    assert new_hist[-1][:2] == pytest.approx(ref0, abs=1e-14)
    assert new_hist[-1][2:] == pytest.approx(ref1, abs=1e-14)


def test_inject_chunked_matches_single_shot():
    """切块 prefill：T=2 一次 vs 1+1 两次，hidden 与历史逐位一致。"""
    eps = 1e-6
    base = _inject_anchor_inputs()
    hidden1, ple_emb1, key, value, nk, nq, nc, conv_w, hist = base
    hidden2 = [[[0.3, -0.4], [0.5, 0.6]]]
    hidden = hidden1 + hidden2
    emb = ple_emb1 + [[-0.5, 0.7]]
    full_h, full_hist = ple_inject(
        hidden, emb, key, value, nk, nq, nc, conv_w, hist,
        eps=eps, n_embd=2, hc=2, kernel_size=4, dilation=3,
    )
    h_a, hist_a = ple_inject(
        hidden[:1], emb[:1], key, value, nk, nq, nc, conv_w, hist,
        eps=eps, n_embd=2, hc=2, kernel_size=4, dilation=3,
    )
    h_b, hist_b = ple_inject(
        hidden[1:], emb[1:], key, value, nk, nq, nc, conv_w, hist_a,
        eps=eps, n_embd=2, hc=2, kernel_size=4, dilation=3,
    )
    assert h_a + h_b == full_h
    assert hist_b == full_hist


def test_inject_deterministic_and_validates():
    args = _inject_anchor_inputs()
    a = ple_inject(*args, eps=1e-6, n_embd=2, hc=2, kernel_size=4, dilation=3)
    b = ple_inject(*args, eps=1e-6, n_embd=2, hc=2, kernel_size=4, dilation=3)
    assert a == b
    with pytest.raises(ValueError):
        ple_inject(args[0], args[1], args[2], args[3], [1.0], args[5], args[6], args[7], args[8],
                   n_embd=2, hc=2, kernel_size=4, dilation=3)


# ============================================================
# 真模型 dump sum 粗筛交叉（oracle 档 ③，非最终判定）
# ============================================================


def test_context_positions_2_3_and_eos_cut_multi_prev():
    """手算锚点（找茬 N3）：位置 2/3 多前驱，以及前驱里夹 EOS 后的截断。

    prev_tokens 由近到远：[t-1, t-2, t-3]；窗口长度 n_gram 可 > 3。
    """
    # 位置 2：3-gram 窗口 = [tok, t-1, t-2]（已有），补 n_gram=4 的位置 3：
    assert ple_context(100, [5, 7, 9], n_gram=4) == [100, 5, 7, 9]
    # 只给 2 个前驱但窗口要 4：第三前驱缺失 → 从缺失位起写 EOS
    assert ple_context(100, [5, 7], n_gram=4) == [100, 5, 7, 248044]
    # 前驱里夹 EOS：EOS 本身及更早全写 EOS
    assert ple_context(100, [7, 248044, 9], n_gram=4) == [100, 7, 248044, 248044]
    # 最近前驱是 EOS：全部前导位写 EOS
    assert ple_context(100, [248044, 7, 9], n_gram=4) == [100, 248044, 248044, 248044]


# ============================================================
# 真模型 dump 交叉（oracle 档 ③：sum 粗筛 + 边界元素逐值）
# ============================================================


@pytest.mark.skipif(not MODEL_SHARD2.exists(), reason="缺 Qwen4 主模型第 2 分片，跳过真模型交叉")
def test_real_ple_embd_matches_oracle_dump_elements():
    """B2 升级：gen-clean.out:14-20 的 ple_embd（"hello" 位置 0）逐边界元素 + sum。

    dump 打印 f32 4 位小数（容差 6e-5），sum 打印 6 位小数（容差 1e-5）：
    first3 = [0.1307, -0.5435, 0.1986]，last3 = [0.1603, -0.2244, 0.1603]，
    sum = -19.003916。
    """
    from gguf.lookup.ple import lookup_ple_embedding
    from gguf.view import _parse

    view = _parse(MODEL_SHARD2)
    try:
        rows = ple_hash_rows(ple_context(14556))
        flat = [v for r in rows for v in lookup_ple_embedding(view, r)]
    finally:
        view.close()
    assert len(flat) == 2048
    assert flat[:3] == pytest.approx([0.1307, -0.5435, 0.1986], abs=6e-5)
    assert flat[-3:] == pytest.approx([0.1603, -0.2244, 0.1603], abs=6e-5)
    assert sum(flat) == pytest.approx(-19.003916, abs=1e-5)


_HELLO_WORLD_DUMP = _REPO_ROOT / ".runs/G00-pre/hello-world.out"


@pytest.mark.skipif(
    not (MODEL_SHARD2.exists() and _HELLO_WORLD_DUMP.exists()),
    reason="缺 Qwen4 主模型第 2 分片或 .runs/G00-pre/hello-world.out，跳过两位置真值交叉",
)
def test_real_ple_embd_hello_world_two_positions():
    """B2：hello-world.out:14-21 给出 "hello world" 预填（2 token）的两个位置真值。

    prompt 分词（llama-tokenize）：[14556 "hello", 1814 " world"]；dump 的
    ple_embd 形状 {2048, 2}（第 0 行 = 位置 0，第 1 行 = 位置 1）。
      - 位置 0：窗口 [14556, 248044, 248044]（无前驱 → EOS 前导）；
      - 位置 1：窗口 [1814, 14556, 248044] ← 真实多前驱路径（prev_tokens=[14556]）。
    期望值抄自 hello-world.out:14-21（f32 4 位小数，容差 6e-5）；
    两 token 合并 sum = -20.421745（容差 1e-5）。
    """
    from gguf.lookup.ple import lookup_ple_embedding
    from gguf.view import _parse

    view = _parse(MODEL_SHARD2)
    try:
        flat0 = [v for r in ple_hash_rows(ple_context(14556)) for v in lookup_ple_embedding(view, r)]
        flat1 = [v for r in ple_hash_rows(ple_context(1814, [14556]))
                 for v in lookup_ple_embedding(view, r)]
    finally:
        view.close()
    assert flat0[:3] == pytest.approx([0.1307, -0.5435, 0.1986], abs=6e-5)
    assert flat0[-3:] == pytest.approx([0.1603, -0.2244, 0.1603], abs=6e-5)
    assert flat1[:3] == pytest.approx([-0.1238, 0.3996, -0.2299], abs=6e-5)
    assert flat1[-3:] == pytest.approx([0.4638, -0.4974, -0.2124], abs=6e-5)
    assert sum(flat0) + sum(flat1) == pytest.approx(-20.421745, abs=1e-5)
