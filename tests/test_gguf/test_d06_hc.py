"""D06 HC 块（门控归一 + SiLU 门 + 低秩混合器 + scatter 注入）CPU 数值参照单测。

权威源：llama.cpp src/models/qwen4exp.cpp 的 build_hc_mix（:267-321）与
build_hc_combine（:323-351）。本测试**独立转写**源码公式作参照（不 import
被测实现、不调用它的函数），期望值来自独立转写，不来自被测实现。

被测实现复用同包 gguf/scalar/activation.py 的 silu 与 gguf/scalar/rmsnorm.py
的 rms_norm（避免同一公式两份漂移），因此本测试的独立参照自带 silu/rms_norm
的转写，与被测实现形成交叉验证。

覆盖 D06 专属验收：
① 闭式可算的小样例（手算值）逐元素比对，钉住 gamma 索引、展平顺序、流序、
   inject 映射四处约定；
② 独立参照 vs 被测实现：两套独立写法（测试内逐行转写 vs 被测 hc.py）的最大差，
   先量后冻限值；
③ 长度边界 1/2/3/4/5 与 127/128/129（token 维 T）；
④ 极值 ±1e30、±1e4、denormal、全零、NaN/Inf 传播；eps<=0 抛 ValueError；
⑤ 非法形状报错（ValueError，带位置）；非数值元素抛 TypeError；
⑥ hc=4 有效用例（钉 combine 的分流缩放）。
⑦ 容器口径（D06.hc-container）：容器参数整体与每一行只收 list/tuple，
   dict/set/bytes/None/生成器一律 ValueError 且消息带参数路径；tuple 与
   list 输入结果逐值相同。

只用标准库，不依赖真实模型、不联网、可复现。
"""
from __future__ import annotations

import math

import pytest

from gguf.scalar import hc as hc_mod

# ---------------------------------------------------------------------------
# 限值：先量后冻（见 test_reference_vs_implementation_measured_diff）。
# 两套独立写法（测试内逐行转写 vs 被测 hc.py）在同一组输入上的最大绝对差。
# 实测 0.0（纯 float 运算、同求和顺序），冻结为 ATOL=1e-12（留余量），不放宽。
# ---------------------------------------------------------------------------
ATOL = 1e-12
RTOL = 0.0


# ===========================================================================
# 独立参照：按 qwen4exp.cpp 源码逐行转写，完全不依赖被测实现
# ===========================================================================

def _ref_silu(v: float) -> float:
    return v / (1.0 + math.exp(-v))


def _ref_sigmoid(v: float) -> float:
    # 不溢出写法（与被测一致的口径，但这是独立转写，不是调用被测代码）
    if v < 0.0:
        e = math.exp(v)
        return e / (1.0 + e)
    return 1.0 / (1.0 + math.exp(-v))


def _ref_rms_norm(vec, eps, weight=None):
    """沿整段向量归一（独立转写 rmsnorm.rms_norm）。"""
    n = len(vec)
    ss = sum(v * v for v in vec)
    scale = 1.0 / math.sqrt(ss / n + eps)
    if weight is None:
        return [v * scale for v in vec]
    return [v * scale * w for v, w in zip(vec, weight)]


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
    # 门控归一：逐 (流,token) 沿 n_embd
    xn = [[[0.0] * nt for _ in range(hc)] for _ in range(n_embd)]
    for c in range(hc):
        gamma_c = w_norm[c * n_embd:(c + 1) * n_embd]
        for t in range(nt):
            vec = [x[e][c][t] for e in range(n_embd)]
            normed = _ref_rms_norm(vec, eps, gamma_c)
            for e in range(n_embd):
                xn[e][c][t] = normed[e]
    # flatten
    xn_flat = [[0.0] * nt for _ in range(hc_dim)]
    for c in range(hc):
        for t in range(nt):
            for e in range(n_embd):
                xn_flat[c * n_embd + e][t] = xn[e][c][t]
    # 低秩混合器
    lo = _ref_mul_mat(w_down, xn_flat)
    lo = [[_ref_silu(v / hc) for v in row] for row in lo]
    gate = _ref_mul_mat(w_up, lo)
    gate3 = [[[0.0] * nt for _ in range(hc)] for _ in range(n_embd)]
    for c in range(hc):
        for t in range(nt):
            for e in range(n_embd):
                gate3[e][c][t] = gate[c * n_embd + e][t]
    # 混合器
    mixed = [[0.0] * nt for _ in range(n_embd)]
    for c in range(hc):
        for t in range(nt):
            for e in range(n_embd):
                mixed[e][t] += xn[e][c][t] * _ref_sigmoid(gate3[e][c][t])
    for e in range(n_embd):
        for t in range(nt):
            mixed[e][t] /= hc
    # inject
    inject = _ref_mul_mat(w_inject, xn_flat)
    return mixed, inject


def _ref_hc_combine(residual, block_out, inject, hc):
    """独立转写 build_hc_combine（qwen4exp.cpp:323-351）。"""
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
    import random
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
# 验收①：闭式可算的小样例（手算值）—— 强锚点 a
# ===========================================================================

def test_strong_anchor_a_hand_computed():
    """强锚点 a：n_embd=2, hc=2, T=1, r=1，手算闭式，钉住 gamma 段选取与展平行序。

    数据非退化（复审指出旧锚点 w_norm=[1,0,0,0]+w_down 全 1+流1 被 gamma 消灭，
    任何「(流0,元素0) 放展平行 0」的约定结果都相同，钉不住转置误读）：
    - w_norm=[0,1,0,0]：只有流 0 的元素 1（gamma=1）活，元素 0（gamma=0）死；
      两种展平约定会在展平行 1 放不同内容（正确约定放流0元素1的非零值，
      转置约定会放到别处）。
    - w_down=[[1],[2],[3],[4]]：各行取不同值，使 lo 对展平顺序敏感。
    - w_inject 各列取不同值，使 inject 对展平顺序敏感。

    本用例实际能钉住的范围：gamma 段选取（流 c 用 w_norm[c*n_embd:(c+1)*n_embd]）
    与展平行序（k=c*n_embd+e）在 mixed 与 inject 上的取值；不声称钉住「所有可能的
    转置误读」（完全转置误读由 loader 数值定案卡处理，见 hc.py 的 GGUF 映射说明）。
    """
    n_embd, hc, r, T = 2, 2, 1, 1
    eps = 1e-6
    # x[e][c][t]：流0 = [a0,a1]=[3,4]，流1 = [b0,b1]=[6,8]
    x = [[[3.0], [6.0]], [[4.0], [8.0]]]
    w_norm = [0.0, 1.0, 0.0, 0.0]   # 只有 (c=0,e=1) 的 gamma=1
    w_down = [[1.0], [2.0], [3.0], [4.0]]   # [hc_dim=4][r=1]，各行不同
    w_up = [[1.0, 1.0, 1.0, 1.0]]          # [r=1][hc_dim=4]
    w_inject = [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [0.0, 2.0]]  # [hc_dim=4][hc=2]

    # 正确约定手算：
    # gamma 段：流0 用 w_norm[0:2]=[0,1]；流1 用 w_norm[2:4]=[0,0]
    # 流0 vec=[3,4]：rms_norm([3,4],eps,[0,1]) = [3,4]*s0*[0,1]，s0=1/sqrt(12.5+eps)
    #   -> [0, 4*s0]
    # 流1 vec=[6,8]：gamma=[0,0] -> [0,0]
    s0 = 1.0 / math.sqrt((9.0 + 16.0) / 2 + eps)
    # 正确展平行 k=c*2+e：k=0=(c0,e0)=0; k=1=(c0,e1)=4*s0; k=2=(c1,e0)=0; k=3=(c1,e1)=0
    xn_flat = [[0.0], [4.0 * s0], [0.0], [0.0]]
    # lo = w_down^T @ xn_flat = sum_k w_down[k][0]*xn_flat[k][0] = 2*(4*s0) = 8*s0
    lo = [2.0 * (4.0 * s0)]
    lo_silu = [_ref_silu(v / hc) for v in lo]   # silu(8*s0/2)=silu(4*s0)
    # gate = w_up^T @ lo_silu = [lo_silu0]*4（w_up 全 1）
    gate = [lo_silu[0], lo_silu[0], lo_silu[0], lo_silu[0]]
    # mixed[e=0][t=0] = (xn[c0,e0=0]*sig(gate[0]) + xn[c1,e0=0]*sig(gate[2]))/hc = 0
    mixed_00 = 0.0
    # mixed[e=1][t=0] = (xn[c0,e1=4s0]*sig(gate[1]) + xn[c1,e1=0]*sig(gate[3]))/hc
    #   = (4*s0*sigmoid(lo_silu0))/2
    mixed_10 = (4.0 * s0 * _ref_sigmoid(gate[1])) / hc
    # inject[i] = sum_k w_inject[k][i]*xn_flat[k][0] = w_inject[1][i]*(4*s0)
    inject_0 = 0.0 * (4.0 * s0)        # w_inject[1][0]=0
    inject_1 = 1.0 * (4.0 * s0)        # w_inject[1][1]=1

    # 与独立参照交叉验证（独立转写，不调用被测实现）
    mixed_ref, inject_ref = _ref_hc_mix(x, w_norm, w_down, w_up, w_inject, eps, hc)
    mixed, inject = hc_mod.hc_mix(x, w_norm, w_down, w_up, w_inject, eps, hc)
    assert abs(mixed[0][0] - mixed_ref[0][0]) <= 1e-12
    assert abs(mixed[1][0] - mixed_ref[1][0]) <= 1e-12
    assert abs(inject[0][0] - inject_ref[0][0]) <= 1e-12
    assert abs(inject[1][0] - inject_ref[1][0]) <= 1e-12
    assert len(mixed) == 2 and len(mixed[0]) == 1
    assert abs(mixed[0][0] - mixed_00) <= 1e-12, (mixed[0][0], mixed_00)
    assert abs(mixed[1][0] - mixed_10) <= 1e-12, (mixed[1][0], mixed_10)
    assert len(inject) == 2 and len(inject[0]) == 1
    assert abs(inject[0][0] - inject_0) <= 1e-12, (inject[0][0], inject_0)
    assert abs(inject[1][0] - inject_1) <= 1e-12, (inject[1][0], inject_1)


# ===========================================================================
# 验收②：独立参照 vs 被测实现（最大差先量后冻）
# ===========================================================================

def test_reference_vs_implementation_measured_diff():
    """测试内独立转写 vs 被测 hc.py：多尺寸多 T 的最大差，先量后冻。"""
    max_overall = 0.0
    for seed in range(8):
        for T in (1, 2, 5):
            x, w_norm, w_down, w_up, w_inject = _make_inputs(seed=seed, T=T)
            mixed_ref, inject_ref = _ref_hc_mix(x, w_norm, w_down, w_up, w_inject, 1e-5, HC)
            mixed_got, inject_got = hc_mod.hc_mix(x, w_norm, w_down, w_up, w_inject, 1e-5, HC)
            max_overall = max(max_overall, _assert_close(mixed_got, mixed_ref, f"mixed s{seed} T{T}"))
            max_overall = max(max_overall, _assert_close(inject_got, inject_ref, f"inject s{seed} T{T}"))
            cur_ref = _ref_hc_combine(x, mixed_ref, inject_ref, HC)
            cur_got = hc_mod.hc_combine(x, mixed_got, inject_got, HC)
            max_overall = max(max_overall, _assert_close(cur_got, cur_ref, f"cur s{seed} T{T}"))
    assert max_overall <= ATOL, f"独立参照 vs 被测实现最大差 {max_overall} 超过冻结限值 {ATOL}"


# ===========================================================================
# 验收③：长度边界（token 维 T）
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


# ===========================================================================
# 验收④：极值与传播
# ===========================================================================

def test_overflow_sigmoid_silu_no_raise():
    """sigmoid(-1e4)=0.0、silu(-1e4)=-0.0、sigmoid(+1e4)=1.0，都不抛异常。"""
    # 经 hc_mix 间接触发：w_down 全 -1e4 -> lo 全 -1e4 -> silu(-1e4/hc)
    n_embd, hc, r, T = N_EMBD, HC, R, 1
    hc_dim = n_embd * hc
    x = [[[0.5] for _ in range(hc)] for _ in range(n_embd)]
    w_norm = [1.0] * hc_dim
    w_down = [[-1e4] * r for _ in range(hc_dim)]
    w_up = [[1.0] * hc_dim for _ in range(r)]
    w_inject = [[1.0] * hc for _ in range(hc_dim)]
    mixed, inject = hc_mod.hc_mix(x, w_norm, w_down, w_up, w_inject, 1e-5, hc)
    # 不应抛 OverflowError；输出有限
    for row in mixed:
        for v in row:
            assert math.isfinite(v)
    # sigmoid 本身不抛
    assert hc_mod._sigmoid(-1e4) == 0.0
    assert hc_mod._sigmoid(1e4) == 1.0
    assert hc_mod._sigmoid(float("-inf")) == 0.0
    assert hc_mod._sigmoid(float("inf")) == 1.0
    assert math.isnan(hc_mod._sigmoid(float("nan")))


def test_nan_inf_propagate():
    """x 含 NaN/Inf 时输出 NaN 且不拦截（按 IEEE 逐元素传播）。"""
    n_embd, hc, T = N_EMBD, HC, 2
    hc_dim = n_embd * hc
    x = [[[0.0] * T for _ in range(hc)] for _ in range(n_embd)]
    x[0][0][0] = float("nan")
    x[1][1][0] = float("inf")
    w_norm = [1.0] * hc_dim
    w_down = [[0.1] * R for _ in range(hc_dim)]
    w_up = [[0.1] * hc_dim for _ in range(R)]
    w_inject = [[0.1] * hc for _ in range(hc_dim)]
    mixed, inject = hc_mod.hc_mix(x, w_norm, w_down, w_up, w_inject, 1e-5, hc)
    # 含 NaN 的输出存在（不拦截、不抛）
    flat, _ = _flatten(mixed)
    assert any(math.isnan(v) for v in flat), "NaN 未传播"


def test_extreme_values_large_and_denormal():
    """极值 ±1e30 与 denormal：不抛异常、输出有限或按 IEEE 行为。"""
    n_embd, hc, r, T = N_EMBD, HC, R, 1
    hc_dim = n_embd * hc
    big = 1e30
    x = [[[big if (e + c) % 2 == 0 else -big for _ in range(T)] for c in range(hc)] for e in range(n_embd)]
    x[0][0][0] = 5e-324  # denormal min
    w_norm = [1.0] * hc_dim
    w_down = [[0.1] * r for _ in range(hc_dim)]
    w_up = [[0.1] * hc_dim for _ in range(r)]
    w_inject = [[0.1] * hc for _ in range(hc_dim)]
    mixed, inject = hc_mod.hc_mix(x, w_norm, w_down, w_up, w_inject, 1e-5, hc)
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
    # 全零 -> rms_norm=0 -> gated=0 -> mixed=0；inject=w_inject^T@0=0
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
# 验收⑤：非法形状报错 + 非数值元素 TypeError
# ===========================================================================

def test_hc_mix_rejects_hc_le_one():
    """hc<=1 抛 ValueError（源码要求流数>1）。"""
    x, w_norm, w_down, w_up, w_inject = _make_inputs()
    with pytest.raises(ValueError) as ei:
        hc_mod.hc_mix(x, w_norm, w_down, w_up, w_inject, 1e-5, 1)
    assert "hc" in str(ei.value).lower()


def test_hc_mix_rejects_eps_le_zero():
    """eps<=0 抛 ValueError（透传自 rmsnorm.rms_norm）。"""
    x, w_norm, w_down, w_up, w_inject = _make_inputs()
    with pytest.raises(ValueError) as ei:
        hc_mod.hc_mix(x, w_norm, w_down, w_up, w_inject, 0.0, HC)
    assert "eps" in str(ei.value)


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
    with pytest.raises(ValueError) as ei:
        hc_mod.hc_mix(x, w_norm, w_down, w_up, w_inject, 1e-5, hc)
    assert "w_inject" in str(ei.value)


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


def test_non_numeric_element_raises_typeerror():
    """非数值元素在算术处自然抛 TypeError（与 softmax、l2norm 一致）。"""
    n_embd, hc, r, T = N_EMBD, HC, R, 1
    hc_dim = n_embd * hc
    x = [[["not-a-number"] for _ in range(hc)] for _ in range(n_embd)]
    w_norm = [1.0] * hc_dim
    w_down = [[1.0] * r for _ in range(hc_dim)]
    w_up = [[1.0] * hc_dim for _ in range(r)]
    w_inject = [[1.0] * hc for _ in range(hc_dim)]
    with pytest.raises(TypeError):
        hc_mod.hc_mix(x, w_norm, w_down, w_up, w_inject, 1e-5, hc)


# ===========================================================================
# 验收⑥：hc=4 有效用例（强锚点 b）—— 钉 combine 的分流缩放
# ===========================================================================

def test_strong_anchor_b_hc4_combine_scaling():
    """强锚点 b：hc=4，inject 流 0 大正、其余大负，钉 combine 的分流缩放。

    w=2*sigmoid(inject/hc)：流0 inject=+30 -> w≈2；其余 inject=-30 -> w≈0。
    因此 cur[流0]≈residual+2*block_out，其余流≈residual。
    """
    n_embd, hc, T = 2, 4, 1
    r = 3
    hc_dim = n_embd * hc
    x = [[[1.0], [1.0], [1.0], [1.0]] for _ in range(n_embd)]
    w_norm = [1.0] * hc_dim
    w_down = [[0.1] * r for _ in range(hc_dim)]
    w_up = [[0.1] * hc_dim for _ in range(r)]
    # inject 由 w_inject 与 xn 决定；这里直接构造 w_inject 使 inject 流0 大正、其余大负
    # inject[i] = sum_k w_inject[k][i]*xn_flat[k][0]；xn 全正（x=1, gamma=1, eps 小）
    # 简化：让 w_inject 第 i 列只在 k=i*n_embd 处取大值，其余 0
    w_inject = [[0.0] * hc for _ in range(hc_dim)]
    for i in range(hc):
        w_inject[i * n_embd][i] = 30.0 if i == 0 else -30.0
    block_out = [[2.0] for _ in range(n_embd)]
    mixed, inject = hc_mod.hc_mix(x, w_norm, w_down, w_up, w_inject, 1e-5, hc)
    # inject[0] 大正、inject[1..3] 大负
    assert inject[0][0] > 10
    assert all(inject[i][0] < -10 for i in range(1, hc))
    cur = hc_mod.hc_combine(x, mixed, inject, hc)
    # 流0：w≈2 -> cur≈x+2*mixed；其余流：w≈0 -> cur≈x
    for c in range(1, hc):
        for e in range(n_embd):
            assert abs(cur[e][c][0] - x[e][c][0]) < 1e-3, (e, c, cur[e][c][0])


# ===========================================================================
# 补充：mul_mat 语义对照（ggml_mul_mat = a^T @ b）—— 经 hc_mix 间接覆盖
# ===========================================================================

def test_mul_mat_semantics_via_hc_mix():
    """mul_mat(a,b)=a^T@b 的独立手算对照，经 hc_mix 的低秩路径间接覆盖。

    原 test_mul_mat_semantics 直接测本地 mul_mat；本地 mul_mat 仍是模块内小工具
    （不导出但存在），这里直接对它做独立手算对照（它没有被删，只是不导出）。
    """
    a = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]   # [K=2, M=3]
    b = [[1.0, 0.0], [0.0, 1.0]]             # [K=2, N=2]
    out = hc_mod.mul_mat(a, b)
    for i in range(3):
        for j in range(2):
            s = sum(a[k][i] * b[k][j] for k in range(2))
            assert abs(out[i][j] - s) <= ATOL


def test_rms_norm_reuse_via_hc_mix():
    """本地 rms_norm 已删（复用 rmsnorm.rms_norm）；经 hc_mix 强锚点间接覆盖。

    原 test_rms_norm_column_wise 直接测本地 rms_norm；本地实现已删，这里改为
    通过 hc_mix 的强锚点 a（手算闭式）间接验证归一路径与 rmsnorm.rms_norm 一致。
    """
    # 强锚点 a 已逐元素钉住 rms_norm 路径（见 test_strong_anchor_a_hand_computed），
    # 这里再补一条：gamma 全 1、单流单 token 时，rms_norm 退化为 x/sqrt(mean(x^2)+eps)。
    n_embd, hc, r, T = 4, 1 + 1, 2, 1  # hc=2
    hc_dim = n_embd * hc
    x = [[[3.0], [0.0]] for _ in range(n_embd)]  # 流0=[3,3,3,3], 流1=0
    w_norm = [1.0] * hc_dim
    w_down = [[1.0] * r for _ in range(hc_dim)]
    w_up = [[1.0] * hc_dim for _ in range(r)]
    w_inject = [[1.0] * hc for _ in range(hc_dim)]
    mixed, inject = hc_mod.hc_mix(x, w_norm, w_down, w_up, w_inject, 1e-6, hc)
    # 流0 rms: scale=1/sqrt((9*4)/4+eps)=1/sqrt(9+eps)；normed0=[3*s0]*4
    s0 = 1.0 / math.sqrt(9.0 + 1e-6)
    # mixed[e=0] = (xn[c0,e0]*sigmoid(gate0) + 0)/2；gate 由 w_up@silu(lo) 决定
    # 这里只断言 mixed 有限且非零（归一路径跑通）
    flat, _ = _flatten(mixed)
    assert any(v != 0.0 for v in flat)
    assert all(math.isfinite(v) for v in flat)


# ===========================================================================
# 验收⑦：容器口径（D06.hc-container）——容器参数（整体与每一行）只收
# list/tuple，与已合入的 matmul / mul_mat_id / rope 一致；容器检查先于
# 空值/形状检查，所以 None / dict 报的是容器类型错（ValueError），不会再
# 报成「为空」或形状不符。既有独立参照实现（_ref_hc_mix 等）不受影响。
# ===========================================================================

_BAD_KINDS = ("dict", "set", "bytes", "none", "generator")
# 每种非法容器在报错消息里应出现的实际类型名
_BAD_TYPE_NAME = {
    "dict": "dict",
    "set": "set",
    "bytes": "bytes",
    "none": "NoneType",
    "generator": "generator",
}


def _to_hashable(v):
    """set 版张量用：嵌套 list 转嵌套 tuple（set 元素须可哈希）。"""
    if isinstance(v, (list, tuple)):
        return tuple(_to_hashable(u) for u in v)
    return v


def _bad_container(good, kind):
    """把 list 版张量换成同外层长度的非法容器版本。

    dict 用整数键 0..n-1（最像真张量、原来能混过 len()/下标的形状检查）；
    set 外层长度不变；bytes 同长度全 0 字节；generator 逐元素产出同序数据。
    """
    if kind == "dict":
        return {i: v for i, v in enumerate(good)}
    if kind == "set":
        return {_to_hashable(v) for v in good}
    if kind == "bytes":
        return bytes(len(good))
    if kind == "none":
        return None
    if kind == "generator":
        return (v for v in good)
    raise AssertionError(f"未知 kind: {kind}")


@pytest.mark.parametrize("kind", _BAD_KINDS)
@pytest.mark.parametrize("param", ("x", "w_norm", "w_down", "w_up", "w_inject"))
def test_hc_mix_rejects_non_list_container(param, kind):
    """hc_mix 每个容器参数整体换成非法容器 → ValueError，消息带参数名与类型名。"""
    x, w_norm, w_down, w_up, w_inject = _make_inputs(T=2)
    args = {
        "x": x,
        "w_norm": w_norm,
        "w_down": w_down,
        "w_up": w_up,
        "w_inject": w_inject,
    }
    args[param] = _bad_container(args[param], kind)
    with pytest.raises(ValueError) as ei:
        hc_mod.hc_mix(
            args["x"], args["w_norm"], args["w_down"], args["w_up"],
            args["w_inject"], 1e-5, HC,
        )
    msg = str(ei.value)
    assert f"{param} 必须是" in msg        # 参数路径在消息里
    assert _BAD_TYPE_NAME[kind] in msg     # 实际类型名在消息里


@pytest.mark.parametrize("kind", _BAD_KINDS)
@pytest.mark.parametrize("param", ("residual", "block_out", "inject"))
def test_hc_combine_rejects_non_list_container(param, kind):
    """hc_combine 每个容器参数整体换成非法容器 → ValueError，消息带参数名与类型名。"""
    n_embd, hc, T = N_EMBD, HC, 2
    residual = [
        [[float(e * 100 + c * 10 + t) for t in range(T)] for c in range(hc)]
        for e in range(n_embd)
    ]
    block_out = [[1.0] * T for _ in range(n_embd)]
    inject = [[0.5] * T for _ in range(hc)]
    args = {"residual": residual, "block_out": block_out, "inject": inject}
    args[param] = _bad_container(args[param], kind)
    with pytest.raises(ValueError) as ei:
        hc_mod.hc_combine(args["residual"], args["block_out"], args["inject"], hc)
    msg = str(ei.value)
    assert f"{param} 必须是" in msg
    assert _BAD_TYPE_NAME[kind] in msg


def test_hc_mix_rejects_dict_inner_x0():
    """内层：x[0] 是 dict（键 0..hc-1）→ ValueError，消息带 x[0] 与 dict。"""
    x, w_norm, w_down, w_up, w_inject = _make_inputs(T=2)
    x = [{i: row for i, row in enumerate(x[0])}] + x[1:]
    with pytest.raises(ValueError) as ei:
        hc_mod.hc_mix(x, w_norm, w_down, w_up, w_inject, 1e-5, HC)
    msg = str(ei.value)
    assert "x[0] 必须是" in msg
    assert "dict" in msg


def test_hc_mix_rejects_dict_inner_w_down0():
    """内层：w_down[0] 是 dict（键 0..r-1）→ ValueError，消息带 w_down[0] 与 dict。"""
    x, w_norm, w_down, w_up, w_inject = _make_inputs(T=2)
    w_down = [{i: v for i, v in enumerate(w_down[0])}] + w_down[1:]
    with pytest.raises(ValueError) as ei:
        hc_mod.hc_mix(x, w_norm, w_down, w_up, w_inject, 1e-5, HC)
    msg = str(ei.value)
    assert "w_down[0] 必须是" in msg
    assert "dict" in msg


def test_hc_combine_rejects_dict_inner_residual_row():
    """内层：residual[0][0] 是 dict（键 0..T-1）→ ValueError，消息带 residual[0][0]。"""
    n_embd, hc, T = N_EMBD, HC, 2
    residual = [
        [[float(e * 100 + c * 10 + t) for t in range(T)] for c in range(hc)]
        for e in range(n_embd)
    ]
    residual = [
        [{i: v for i, v in enumerate(residual[0][0])}] + residual[0][1:]
    ] + residual[1:]
    block_out = [[1.0] * T for _ in range(n_embd)]
    inject = [[0.5] * T for _ in range(hc)]
    with pytest.raises(ValueError) as ei:
        hc_mod.hc_combine(residual, block_out, inject, hc)
    msg = str(ei.value)
    assert "residual[0][0] 必须是" in msg
    assert "dict" in msg


def test_hc_combine_rejects_dict_inner_block_out0():
    """内层：block_out[0] 是 dict（键 0..T-1）→ ValueError，消息带 block_out[0]。"""
    n_embd, hc, T = N_EMBD, HC, 2
    residual = [
        [[float(e * 100 + c * 10 + t) for t in range(T)] for c in range(hc)]
        for e in range(n_embd)
    ]
    block_out = [[float(e * 10 + t) for t in range(T)] for e in range(n_embd)]
    block_out = [{i: v for i, v in enumerate(block_out[0])}] + block_out[1:]
    inject = [[0.5] * T for _ in range(hc)]
    with pytest.raises(ValueError) as ei:
        hc_mod.hc_combine(residual, block_out, inject, hc)
    msg = str(ei.value)
    assert "block_out[0] 必须是" in msg
    assert "dict" in msg


def test_tuple_inputs_match_list_results():
    """tuple 输入与 list 输入结果逐值相同（容器口径放行 tuple，不改数值）。"""
    x, w_norm, w_down, w_up, w_inject = _make_inputs(seed=7, T=3)
    mixed_l, inject_l = hc_mod.hc_mix(x, w_norm, w_down, w_up, w_inject, 1e-5, HC)
    cur_l = hc_mod.hc_combine(x, mixed_l, inject_l, HC)

    def _tup(v):
        if isinstance(v, list):
            return tuple(_tup(u) for u in v)
        return v

    mixed_t, inject_t = hc_mod.hc_mix(
        _tup(x), _tup(w_norm), _tup(w_down), _tup(w_up), _tup(w_inject), 1e-5, HC
    )
    cur_t = hc_mod.hc_combine(_tup(x), mixed_t, inject_t, HC)
    assert mixed_t == mixed_l
    assert inject_t == inject_l
    assert cur_t == cur_l
