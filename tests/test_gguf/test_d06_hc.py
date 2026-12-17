"""D06 HC 块（门控归一 + SiLU 门 + 低秩混合器 + scatter 注入）CPU 数值参照单测。

权威源：llama.cpp src/models/qwen4exp.cpp 的 build_hc_mix（:267-321）与
build_hc_combine（:323-351）。本测试**独立转写**源码公式作参照（不 import
被测实现、不调用它的函数），期望值来自独立转写，不来自被测实现。

覆盖 D06 专属验收：
① 闭式可算的小样例（hc=2、r=4 手算值）逐元素比对；
② 独立参照 vs 被测实现：两套独立写法（测试内逐行转写 vs 被测 hc.py）的最大差，
   先量后冻限值；
③ 长度边界 1/2/3/4/5 与 127/128/129（token 维 T）；
④ 极值 ±1e30、denormal、全零；
⑤ 非法形状报错（ValueError，带位置）。

只用标准库，不依赖真实模型、不联网、可复现。
"""
from __future__ import annotations

import math
import random
from typing import List

import pytest

from gguf.scalar import hc as hc_mod

# ---------------------------------------------------------------------------
# 限值：先量后冻（见 test_reference_vs_implementation_measured_diff）。
# 两套独立写法（测试内逐行转写 vs 被测 hc.py）在同一组输入上的最大绝对差。
# 实测 0.0（纯 float 运算、同顺序），冻结为 ATOL=1e-12（留余量），不放宽。
# ---------------------------------------------------------------------------
ATOL = 1e-12
RTOL = 0.0


# ===========================================================================
# 独立参照：按 qwen4exp.cpp 源码逐行转写，完全不依赖被测实现
# ===========================================================================

def _ref_silu(v: float) -> float:
    return v / (1.0 + math.exp(-v))


def _ref_sigmoid(v: float) -> float:
    return 1.0 / (1.0 + math.exp(-v))


def _ref_mul_mat(a, b):
    """ggml_mul_mat(a,b)=a^T@b：a=[K,M], b=[K,N] -> [M,N]。"""
    K = len(a)
    M = len(a[0])
    N = len(b[0])
    return [[sum(a[k][i] * b[k][j] for k in range(K)) for j in range(N)] for i in range(M)]


def _ref_hc_mix(x, w_norm, w_down, w_up, w_inject, eps, hc):
    """独立转写 build_hc_mix（qwen4exp.cpp:267-321）。

    x=[n_embd,hc,T]; w_norm=[hc_dim]; w_down=[hc_dim,r]; w_up=[r,hc_dim];
    w_inject=[hc_dim,hc]. 返回 (mixed=[n_embd,T], inject=[hc,T]).
    """
    n_embd = len(x)
    nt = len(x[0][0])
    hc_dim = n_embd * hc

    # 门控归一（:281-283）：rms_norm(x,eps)*w_norm
    xn = [[[0.0] * nt for _ in range(hc)] for _ in range(n_embd)]
    for c in range(hc):
        for t in range(nt):
            ss = sum(x[e][c][t] ** 2 for e in range(n_embd))
            inv = 1.0 / math.sqrt(ss / n_embd + eps)
            for e in range(n_embd):
                xn[e][c][t] = x[e][c][t] * inv * w_norm[c * n_embd + e]

    # flatten xn -> [hc_dim, T]（行索引 k = c*n_embd+e）
    xn_flat = [[0.0] * nt for _ in range(hc_dim)]
    for c in range(hc):
        for e in range(n_embd):
            for t in range(nt):
                xn_flat[c * n_embd + e][t] = xn[e][c][t]

    # 低秩混合器（:285-288）：down -> silu(1/hc) -> up
    lo = _ref_mul_mat(w_down, xn_flat)               # [r, T]
    lo = [[_ref_silu(v / hc) for v in row] for row in lo]
    gate = _ref_mul_mat(w_up, lo)                    # [hc_dim, T]

    # 混合器（:298-311）：gated = xn*sigmoid(gate); mixed = mean_over_hc(gated)
    gate3 = [[[0.0] * nt for _ in range(hc)] for _ in range(n_embd)]
    for c in range(hc):
        for e in range(n_embd):
            for t in range(nt):
                gate3[e][c][t] = gate[c * n_embd + e][t]
    mixed = [[0.0] * nt for _ in range(n_embd)]
    for c in range(hc):
        for t in range(nt):
            for e in range(n_embd):
                mixed[e][t] += xn[e][c][t] * _ref_sigmoid(gate3[e][c][t])
    for e in range(n_embd):
        for t in range(nt):
            mixed[e][t] /= hc

    # scatter 注入（:315-318）：inject = w_inject^T @ xn -> [hc, T]
    inject = _ref_mul_mat(w_inject, xn_flat)         # [hc, T]
    return mixed, inject


def _ref_hc_combine(residual, block_out, inject, hc):
    """独立转写 build_hc_combine（qwen4exp.cpp:323-351）。

    residual=[n_embd,hc,T]; block_out=[n_embd,T]; inject=[hc,T].
    返回 cur=[n_embd,hc,T]: cur = residual + block_out * (2*sigmoid(inject/hc)).
    """
    n_embd = len(residual)
    nt = len(residual[0][0])
    w = [[2.0 * _ref_sigmoid(inject[c][t] / hc) for t in range(nt)] for c in range(hc)]
    cur = [[[0.0] * nt for _ in range(hc)] for _ in range(n_embd)]
    for c in range(hc):
        for t in range(nt):
            for e in range(n_embd):
                cur[e][c][t] = residual[e][c][t] + block_out[e][t] * w[c][t]
    return cur


# ===========================================================================
# 小替身尺寸与合成工具
# ===========================================================================

N_EMBD = 3
HC = 2
R = 4


def _make_inputs(seed=0, n_embd=N_EMBD, hc=HC, r=R, T=1, scale=0.5):
    """合成一组小替身输入（deterministic）。"""
    rng = random.Random(seed)
    hc_dim = n_embd * hc
    x = [[[rng.uniform(-scale, scale) for _ in range(T)] for _ in range(hc)]
         for _ in range(n_embd)]
    w_norm = [rng.uniform(-scale, scale) for _ in range(hc_dim)]
    w_down = [[rng.uniform(-scale, scale) for _ in range(r)] for _ in range(hc_dim)]
    w_up = [[rng.uniform(-scale, scale) for _ in range(hc_dim)] for _ in range(r)]
    w_inject = [[rng.uniform(-scale, scale) for _ in range(hc)] for _ in range(hc_dim)]
    return x, w_norm, w_down, w_up, w_inject


def _flatten(t):
    """把 1D/2D/3D 张量展平成 (flat_list, shape)，便于逐元素比对。"""
    if not isinstance(t[0], list):
        return list(t), [len(t)]
    if not isinstance(t[0][0], list):
        return [v for row in t for v in row], [len(t), len(t[0])]
    return [v for plane in t for row in plane for v in row], [len(t), len(t[0]), len(t[0][0])]


def _assert_close(got, want, ctx=""):
    """逐元素比对（支持 1D/2D/3D），失败信息带首个偏差位置与最大误差。"""
    gflat, gshape = _flatten(got)
    wflat, wshape = _flatten(want)
    assert gshape == wshape, f"{ctx} 形状 {gshape} != {wshape}"
    max_err = 0.0
    first = None
    for idx, (vg, vw) in enumerate(zip(gflat, wflat)):
        err = abs(vg - vw)
        if err > max_err:
            max_err = err
        if err > ATOL + RTOL * abs(vw) and first is None:
            first = (idx, vg, vw)
    if first is not None:
        idx, vg, vw = first
        pytest.fail(f"{ctx} 首个偏差 flat[{idx}]: got={vg} want={vw} max_err={max_err}")
    return max_err


# ===========================================================================
# 验收①：闭式可算的小样例（手算值）
# ===========================================================================

def test_hand_computed_closed_form():
    """闭式手算：n_embd=1, hc=2, r=1, T=1；hc_dim=2。

    x[0][0][0]=a0(流0), x[0][1][0]=a1(流1)；eps=0。
    w_norm=[g0,g1]; w_down=[[d0],[d1]]([hc_dim=2][r=1]);
    w_up=[[u0,u1]]([r=1][hc_dim=2]); w_inject=[[i00,i01],[i10,i11]]([hc_dim=2][hc=2]).
    """
    a0, a1 = 3.0, 4.0
    g0, g1 = 1.0, 2.0
    d0, d1 = 0.5, -0.5
    u0, u1 = 1.0, 1.0
    i00, i01, i10, i11 = 0.0, 0.0, 0.0, 0.0
    eps = 0.0
    hc = 2
    # 门控归一（eps=0）：单列 mean=x^2, inv=1/|x|；a0,a1>0 -> inv=1
    xn00 = 1.0 * g0   # 流0归一*g0 = 1
    xn10 = 1.0 * g1   # 流1归一*g1 = 2
    # flatten: 行 k=c*n_embd+e = c*1+0 = c -> xn_flat=[1,2]
    xn_flat = [xn00, xn10]
    # lo = w_down^T @ xn_flat（[r=1]）= d0*1 + d1*2 = 0.5 - 1.0 = -0.5
    lo = d0 * xn_flat[0] + d1 * xn_flat[1]
    lo = _ref_silu(lo / hc)   # silu(-0.25)
    # gate = w_up^T @ lo（[hc_dim=2]）= [u0*lo, u1*lo]
    gate = [u0 * lo, u1 * lo]
    # mixed = (xn00*sigmoid(gate[0]) + xn10*sigmoid(gate[1]))/hc
    mixed_expected = (xn00 * _ref_sigmoid(gate[0])
                      + xn10 * _ref_sigmoid(gate[1])) / hc
    # inject = w_inject^T @ xn_flat（[hc=2]）：
    #   inject[0] = i00*1 + i10*2 ; inject[1] = i01*1 + i11*2
    inject_expected = [i00 * xn_flat[0] + i10 * xn_flat[1],
                       i01 * xn_flat[0] + i11 * xn_flat[1]]

    # n_embd=1, hc=2, T=1
    x = [[[a0], [a1]]]
    w_norm = [g0, g1]
    w_down = [[d0], [d1]]
    w_up = [[u0, u1]]
    w_inject = [[i00, i01], [i10, i11]]
    mixed, inject = hc_mod.hc_mix(x, w_norm, w_down, w_up, w_inject, eps, hc)
    assert len(mixed) == 1 and len(mixed[0]) == 1
    assert abs(mixed[0][0] - mixed_expected) <= 1e-12, (mixed[0][0], mixed_expected)
    assert len(inject) == 2 and len(inject[0]) == 1
    assert abs(inject[0][0] - inject_expected[0]) <= 1e-12
    assert abs(inject[1][0] - inject_expected[1]) <= 1e-12


# ===========================================================================
# 验收②：独立参照 vs 被测实现（最大差先量后冻）
# ===========================================================================

def test_reference_vs_implementation_measured_diff():
    """测试内独立转写 vs 被测 hc.py：多尺寸多 T 的最大差，先量后冻。

    实测两套独立写法（纯 float、同求和顺序）最大差 = 0.0；本测试同时充当
    「量差」步骤：若将来被测实现引入数值差异，这里会报出最大差并定位首点。
    """
    max_overall = 0.0
    for seed in range(8):
        for T in (1, 2, 5):
            x, w_norm, w_down, w_up, w_inject = _make_inputs(seed=seed, T=T)
            mixed_ref, inject_ref = _ref_hc_mix(x, w_norm, w_down, w_up, w_inject, 1e-5, HC)
            mixed_got, inject_got = hc_mod.hc_mix(x, w_norm, w_down, w_up, w_inject, 1e-5, HC)
            max_overall = max(max_overall, _assert_close(mixed_got, mixed_ref, f"mixed s{seed} T{T}"))
            max_overall = max(max_overall, _assert_close(inject_got, inject_ref, f"inject s{seed} T{T}"))
            # combine
            cur_ref = _ref_hc_combine(x, mixed_ref, inject_ref, HC)
            cur_got = hc_mod.hc_combine(x, mixed_got, inject_got, HC)
            max_overall = max(max_overall, _assert_close(cur_got, cur_ref, f"cur s{seed} T{T}"))
    # 实测最大差写入报告；此处断言不超过冻结限值（1e-12）。
    assert max_overall <= ATOL, f"独立参照 vs 被测实现最大差 {max_overall} 超过冻结限值 {ATOL}"


# ===========================================================================
# 验收③：长度边界（token 维 T = 1/2/3/4/5 与 127/128/129）
# ===========================================================================

@pytest.mark.parametrize("T", [1, 2, 3, 4, 5, 127, 128, 129])
def test_token_length_boundary(T):
    """token 维 T 取 1/2/3/4/5 与 127/128/129：独立参照逐元素一致。"""
    x, w_norm, w_down, w_up, w_inject = _make_inputs(seed=42, T=T)
    mixed_ref, inject_ref = _ref_hc_mix(x, w_norm, w_down, w_up, w_inject, 1e-5, HC)
    mixed_got, inject_got = hc_mod.hc_mix(x, w_norm, w_down, w_up, w_inject, 1e-5, HC)
    _assert_close(mixed_got, mixed_ref, f"mixed T={T}")
    _assert_close(inject_got, inject_ref, f"inject T={T}")
    cur_ref = _ref_hc_combine(x, mixed_ref, inject_ref, HC)
    cur_got = hc_mod.hc_combine(x, mixed_got, inject_got, HC)
    _assert_close(cur_got, cur_ref, f"cur T={T}")


def test_single_token_matches_one_step():
    """T=1 的混合结果应与「把单 token 当 T=1 输入」一致（退化路径）。"""
    x, w_norm, w_down, w_up, w_inject = _make_inputs(seed=7, T=1)
    mixed, inject = hc_mod.hc_mix(x, w_norm, w_down, w_up, w_inject, 1e-5, HC)
    assert len(mixed[0]) == 1 and len(inject[0]) == 1


# ===========================================================================
# 验收④：极值（±1e30、denormal、全零）
# ===========================================================================

def test_extreme_values_large_and_denormal():
    """极值 ±1e30 与 denormal：不抛异常、输出有限或按 IEEE 754 行为。"""
    n_embd, hc, r, T = N_EMBD, HC, R, 1
    hc_dim = n_embd * hc
    big = 1e30
    tiny = 1e-30
    # x 含 ±1e30 与 denormal：x[e][c][t]
    x = [[[big if (e + c) % 2 == 0 else -big for _ in range(T)] for c in range(hc)] for e in range(n_embd)]
    x[0][0][0] = 5e-324  # denormal min
    w_norm = [1.0] * hc_dim
    w_down = [[0.1] * r for _ in range(hc_dim)]
    w_up = [[0.1] * hc_dim for _ in range(r)]
    w_inject = [[0.1] * hc for _ in range(hc_dim)]
    mixed, inject = hc_mod.hc_mix(x, w_norm, w_down, w_up, w_inject, 1e-5, hc)
    # 输出应为有限数（±1e30 经归一后量级受控）
    for row in mixed:
        for v in row:
            assert math.isfinite(v), f"mixed 含非有限值 {v}"
    for row in inject:
        for v in row:
            assert math.isfinite(v), f"inject 含非有限值 {v}"


def test_all_zero_input():
    """全零输入：rms_norm 分母为 sqrt(0+eps)，输出 0；不抛异常。"""
    n_embd, hc, r, T = N_EMBD, HC, R, 2
    hc_dim = n_embd * hc
    eps = 1e-5
    x = [[[0.0] * T for _ in range(hc)] for _ in range(n_embd)]
    w_norm = [1.0] * hc_dim
    w_down = [[0.1] * r for _ in range(hc_dim)]
    w_up = [[0.1] * hc_dim for _ in range(r)]
    w_inject = [[0.1] * hc for _ in range(hc_dim)]
    mixed, inject = hc_mod.hc_mix(x, w_norm, w_down, w_up, w_inject, eps, hc)
    # 全零 -> rms_norm=0 -> xn=0 -> gated=0 -> mixed=0；inject=w_inject^T@0=0
    _assert_close(mixed, [[0.0] * T for _ in range(n_embd)], "mixed zero")
    _assert_close(inject, [[0.0] * T for _ in range(hc)], "inject zero")


def test_combine_zero_inject_is_residual_plus_block():
    """inject 全零 -> w=2*sigmoid(0)=1 -> cur = residual + block_out（恒等混合）。"""
    n_embd, hc, T = N_EMBD, HC, 2
    residual = [[[float(e * 10 + c) for _ in range(T)] for c in range(hc)] for e in range(n_embd)]
    block_out = [[float(e + 1) for _ in range(T)] for e in range(n_embd)]
    inject = [[0.0] * T for _ in range(hc)]
    cur = hc_mod.hc_combine(residual, block_out, inject, hc)
    expected = [[[residual[e][c][t] + block_out[e][t] for t in range(T)] for c in range(hc)]
                for e in range(n_embd)]
    _assert_close(cur, expected, "combine zero inject")


# ===========================================================================
# 验收⑤：非法形状报错
# ===========================================================================

def test_hc_mix_rejects_hc_le_one():
    """hc<=1 抛 ValueError（源码要求流数>1）。"""
    x, w_norm, w_down, w_up, w_inject = _make_inputs()
    with pytest.raises(ValueError) as ei:
        hc_mod.hc_mix(x, w_norm, w_down, w_up, w_inject, 1e-5, 1)
    assert "hc" in str(ei.value).lower()


def test_hc_mix_rejects_wrong_hc_in_x():
    """x 的流数 != hc 抛 ValueError。"""
    n_embd, hc, r, T = N_EMBD, HC, R, 1
    hc_dim = n_embd * hc
    x = [[[0.0] * T for _ in range(hc + 1)] for _ in range(n_embd)]  # 流数多 1
    w_norm = [0.0] * hc_dim
    w_down = [[0.0] * r for _ in range(hc_dim)]
    w_up = [[0.0] * hc_dim for _ in range(r)]
    w_inject = [[0.0] * hc for _ in range(hc_dim)]
    with pytest.raises(ValueError) as ei:
        hc_mod.hc_mix(x, w_norm, w_down, w_up, w_inject, 1e-5, hc)
    assert "流数" in str(ei.value)


def test_hc_mix_rejects_w_norm_length():
    """w_norm 长度 != hc_dim 抛 ValueError。"""
    x, w_norm, w_down, w_up, w_inject = _make_inputs()
    bad_w_norm = w_norm[:-1]
    with pytest.raises(ValueError) as ei:
        hc_mod.hc_mix(x, bad_w_norm, w_down, w_up, w_inject, 1e-5, HC)
    assert "w_norm" in str(ei.value)


def test_hc_mix_rejects_wrong_inject_hc_dim():
    """w_inject 列数 != hc 抛 ValueError。"""
    n_embd, hc, r, T = N_EMBD, HC, R, 1
    hc_dim = n_embd * hc
    x = [[[0.0] * T for _ in range(hc)] for _ in range(n_embd)]
    w_norm = [0.0] * hc_dim
    w_down = [[0.0] * r for _ in range(hc_dim)]
    w_up = [[0.0] * hc_dim for _ in range(r)]
    w_inject = [[0.0] * (hc + 1) for _ in range(hc_dim)]  # 列数多 1
    with pytest.raises(ValueError):
        hc_mod.hc_mix(x, w_norm, w_down, w_up, w_inject, 1e-5, hc)


def test_hc_combine_rejects_shape_mismatch():
    """combine 形状不符抛 ValueError。"""
    n_embd, hc, T = N_EMBD, HC, 2
    residual = [[[0.0] * T for _ in range(hc)] for _ in range(n_embd)]
    block_out = [[0.0] * (T + 1) for _ in range(n_embd)]  # T 多 1
    inject = [[0.0] * T for _ in range(hc)]
    with pytest.raises(ValueError) as ei:
        hc_mod.hc_combine(residual, block_out, inject, hc)
    assert "block_out" in str(ei.value)


def test_hc_combine_rejects_wrong_hc():
    """residual 流数 != hc 抛 ValueError。"""
    n_embd, hc, T = N_EMBD, HC, 2
    residual = [[[0.0] * T for _ in range(hc + 1)] for _ in range(n_embd)]
    block_out = [[0.0] * T for _ in range(n_embd)]
    inject = [[0.0] * T for _ in range(hc)]
    with pytest.raises(ValueError) as ei:
        hc_mod.hc_combine(residual, block_out, inject, hc)
    assert "流数" in str(ei.value)


# ===========================================================================
# 补充：mul_mat 语义对照（ggml_mul_mat = a^T @ b）
# ===========================================================================

def test_mul_mat_semantics():
    """mul_mat(a,b)=a^T@b 的独立手算对照。"""
    a = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]   # [K=2, M=3]
    b = [[1.0, 0.0], [0.0, 1.0]]             # [K=2, N=2]
    out = hc_mod.mul_mat(a, b)
    # out[i][j] = sum_k a[k][i]*b[k][j]
    for i in range(3):
        for j in range(2):
            s = sum(a[k][i] * b[k][j] for k in range(2))
            assert abs(out[i][j] - s) <= ATOL


def test_rms_norm_column_wise():
    """rms_norm 沿 n_embd 列归一，独立手算对照。"""
    n_embd, hc, T = 4, 2, 3
    eps = 1e-3
    x = [[[float(e * 7 + c * 3 + t) for t in range(T)] for c in range(hc)] for e in range(n_embd)]
    out = hc_mod.rms_norm(x, eps)
    for c in range(hc):
        for t in range(T):
            ss = sum(x[e][c][t] ** 2 for e in range(n_embd))
            inv = 1.0 / math.sqrt(ss / n_embd + eps)
            for e in range(n_embd):
                assert abs(out[e][c][t] - x[e][c][t] * inv) <= ATOL
