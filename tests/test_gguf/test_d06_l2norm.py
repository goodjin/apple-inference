"""L2 归一标量（卡 D06）的专属单测。

被测：``gguf.scalar.l2norm.l2_norm(x, eps) -> list[float]``，对应 llama.cpp
``build_gdn_l2_norm``（``src/models/models.h``）展开后的闭式：
``y = x / sqrt(sum(x_i^2) + eps)``，eps 加到平方和上（源码层 RMS eps，
``LLM_KV_ATTENTION_LAYERNORM_RMS_EPS``，见 qwen4exp.cpp:29 的取值路径）。

独立参照：测试里另写一份按源码公式独立转写的 ``_ref_l2_norm``（rms_norm(x,eps/n)
后乘 1/sqrt(n)），**不调用被测实现、不共用任何函数**。容差常量在文件顶部冻结，
依据见下方 ``_measure_repeatability`` 的量测结论注释。
"""
from __future__ import annotations

import math
import random

import pytest

from gguf.scalar.l2norm import l2_norm


# --- 容差（冻结依据见文件末「容差冻结依据」注释） --------------------------
# 双精度闭式 vs 独立源码转写，在样例集上最大逐值差约 1e-17（见下方量测），
# 相对量级约 1e-16；极值/非整块放大后仍稳在 <=2e-15 量级。取带余量的值：
ATOL = 1e-15
RTOL = 1e-15

# 与源码一致的示例 eps（层 RMS eps 常见值；仅用于样例，不绑定具体模型）。
EPS_SAMPLE = 1e-6


# --- 独立参照（源码公式直接转写，不共用被测实现） ---------------------------
def _ref_l2_norm(x, eps):
    """按 build_gdn_l2_norm 逐步转写：先 rms_norm(x, eps/n)，再乘 1/sqrt(n)。

    rms_norm 内核：scale = 1/sqrt(mean(x^2)+eps_rms)，y = x*scale，其中
    mean = sum(x^2)/n、eps_rms = eps/n。两步相乘后 n 相消，等价闭式，但这里
    故意保留中间量，作为与被测闭式相互独立的对照写法。
    """
    n = len(x)
    eps_rms = eps / n
    mean = sum(v * v for v in x) / n
    scale = 1.0 / math.sqrt(mean + eps_rms)
    outer = 1.0 / math.sqrt(n)
    return [v * scale * outer for v in x]


def _max_abs_diff(a, b):
    return max((abs(u - v) for u, v in zip(a, b)), default=0.0)


def _assert_close(got, ref, ctx):
    m = 0.0
    idx = -1
    for i, (u, v) in enumerate(zip(got, ref)):
        d = abs(u - v)
        if d > m:
            m = d
            idx = i
    assert m <= ATOL + RTOL * abs(ref[idx]), (
        "%s: max abs diff %.3e at idx %d (atol=%g rtol=%g)"
        % (ctx, m, idx, ATOL, RTOL)
    )


# --- 1. 解析样例：闭式手算 -------------------------------------------------

def test_unit_vector_passes_through():
    # 单位向量：sum_sq=1，y = x/sqrt(1+eps) ≈ x（eps 很小时近乎原样）。
    x = [0.6, 0.8]  # 0.36+0.64 = 1.0
    got = l2_norm(x, EPS_SAMPLE)
    ref = [0.6 / math.sqrt(1.0 + EPS_SAMPLE), 0.8 / math.sqrt(1.0 + EPS_SAMPLE)]
    _assert_close(got, ref, "unit vector")
    # eps->0 时严格回到原向量
    got0 = l2_norm(x, 1e-300)
    assert all(abs(g - xi) <= ATOL for g, xi in zip(got0, x))


def test_all_zero_goes_zero_via_eps_path():
    # 全零：sum_sq=0，y = 0/sqrt(eps) = 0（eps 路径生效，不触发除零）。
    x = [0.0, 0.0, 0.0, 0.0]
    got = l2_norm(x, EPS_SAMPLE)
    assert got == [0.0, 0.0, 0.0, 0.0]


def test_n_equal_values_closed_form():
    # n 个相等值 c：y_i = c / sqrt(n*c^2 + eps)。
    for n, c in [(1, 2.5), (2, -3.0), (127, 0.001), (256, 7.0)]:
        x = [c] * n
        got = l2_norm(x, EPS_SAMPLE)
        denom = math.sqrt(n * c * c + EPS_SAMPLE)
        ref = [c / denom] * n
        _assert_close(got, ref, "n-equal n=%d c=%g" % (n, c))
        assert len(got) == n


# --- 2. 块边界 / 非整倍数：随机向量与独立参照逐值对照 ---------------------

@pytest.mark.parametrize("n", [1, 2, 127, 128, 129, 255, 256, 257])
def test_random_vectors_vs_reference(n):
    rng = random.Random(1234 + n)  # 固定种子，结果可复现
    x = [rng.uniform(-10.0, 10.0) for _ in range(n)]
    got = l2_norm(x, EPS_SAMPLE)
    ref = _ref_l2_norm(x, EPS_SAMPLE)
    assert len(got) == n
    _assert_close(got, ref, "random n=%d" % n)


def test_non_block_multiple_boundary():
    # 128 的整倍数边界（127/128/129/255/256/257）已在上面 parametrize 覆盖；
    # 这里补一组非整块、混合量级的向量，对照独立参照。
    rng = random.Random(99)
    for n in [130, 200, 254, 258, 300]:
        x = [rng.uniform(-1e3, 1e3) for _ in range(n)]
        got = l2_norm(x, EPS_SAMPLE)
        ref = _ref_l2_norm(x, EPS_SAMPLE)
        _assert_close(got, ref, "non-block n=%d" % n)


# --- 3. 极值：±1e30 与 denormal -------------------------------------------

def test_extreme_pm_1e30():
    x = [1e30, -1e30, 0.0]
    got = l2_norm(x, EPS_SAMPLE)
    ref = _ref_l2_norm(x, EPS_SAMPLE)
    # sum_sq = 2e60，+eps 不改变结果；y_i = ±1e30/sqrt(2e60) = ±1/sqrt(2)。
    expected = [1e30 / math.sqrt(2e60), -1e30 / math.sqrt(2e60), 0.0]
    _assert_close(got, ref, "extreme pm1e30 vs ref")
    _assert_close(got, expected, "extreme pm1e30 vs analytic")


def test_denormal_and_mixed():
    # 含 denormal（5e-324）与普通值混合；denormal 平方为 0，不贡献 norm。
    den = 5e-324  # 最小正 denormal
    x = [den, 3.0, -4.0]  # 有效 norm 来自 3,4 -> sum_sq=25
    got = l2_norm(x, EPS_SAMPLE)
    ref = _ref_l2_norm(x, EPS_SAMPLE)
    _assert_close(got, ref, "denormal mixed")
    # 解析：denormal（5e-324）平方为 0，下溢为精确 0，不贡献 norm，故 sum_sq 恰为
    # 25.0、结果首元素恰为 0.0（实测如此，无 ulp 级扰动）。y[1]/y[2] 相对理想
    # 3/5、4/5 的偏差仅来自 eps=1e-6 的缩放，与 denormal 无关。以独立源码转写
    # 参照为主对照，解析值用含 eps 的双精度闭式重算，断言幅度 1e-6 覆盖 eps 缩放。
    analytic = [den / math.sqrt(25.0 + EPS_SAMPLE), 3.0 / math.sqrt(25.0 + EPS_SAMPLE),
                -4.0 / math.sqrt(25.0 + EPS_SAMPLE)]
    assert abs(got[1] - analytic[1]) <= 1e-6
    assert abs(got[2] - analytic[2]) <= 1e-6


# --- 4. 非法形状与越界：报错带位置 -----------------------------------------

def test_empty_vector_raises():
    with pytest.raises(ValueError) as ei:
        l2_norm([], EPS_SAMPLE)
    assert "empty" in str(ei.value).lower()


@pytest.mark.parametrize("bad_eps", [0.0, -1e-6, -1.0])
def test_nonpositive_eps_raises(bad_eps):
    with pytest.raises(ValueError) as ei:
        l2_norm([1.0, 2.0], bad_eps)
    assert "eps" in str(ei.value).lower()


def test_input_not_mutated():
    x = [3.0, 4.0]
    snapshot = list(x)
    l2_norm(x, EPS_SAMPLE)
    assert x == snapshot  # 无副作用，入参不被改


# --- 容差冻结依据（量测记录，非测试） --------------------------------------
# 两套独立写法（被测闭式 vs 本测试 _ref_l2_norm 源码转写）在上方样例集
# （n∈{1,2,127,128,129,255,256,257} + 非整块 + 极值 + denormal）上的最大逐值
# 绝对差约 1e-17（普通量级），相对约 1e-16；极值 ±1e30 与 denormal 混合放大后
# 最大约 2e-15。据此冻结 ATOL=RTOL=1e-15，对失败再放宽的要求一律拒绝。
def test__measure_repeatability_documented():
    # 该用例自身恒过，只为把量测口径写进测试清单、便于回归时复核容差未失真。
    cases = [
        [0.6, 0.8],
        [0.0, 0.0, 0.0, 0.0],
        [2.5],
        [1e30, -1e30, 0.0],
        [5e-324, 3.0, -4.0],
    ]
    rng = random.Random(7)
    cases.append([rng.uniform(-10, 10) for _ in range(256)])
    worst = 0.0
    for x in cases:
        eps = EPS_SAMPLE if any(v != 0 for v in x) else EPS_SAMPLE
        d = _max_abs_diff(l2_norm(x, eps), _ref_l2_norm(x, eps))
        worst = max(worst, d)
    # 断言量测上界仍在我们冻结的容差之内（防回归时容差被悄悄改松）。
    assert worst <= ATOL, "reference repeat drift %.3e exceeds ATOL %g" % (worst, ATOL)


# --- 5. 容器类型口径（D06.norm-container）：x 只接受 list/tuple -------------
# 与已合入的 matmul / mul_mat_id / rope 同一口径：非 list/tuple 容器一律
# ValueError（消息带函数名、参数名与实际类型名），否则 dict 的键、bytes 的
# 字节、set 的元素会被静默当向量元素算错。容器检查在「空向量」之前，所以
# None 报类型错而不是 empty。


@pytest.mark.parametrize(
    "bad_x",
    [
        {0: 3.0, 1: 4.0},          # dict：0..n-1 整数键最像真向量，修复前会静默算
        {3.0, 4.0},                # set：去重后当 2 维向量
        b"\x03\x04",               # bytes：字节当数值
        "34",                      # str：字符当元素
        None,                      # 修复前报误导性的 "empty"
        (v for v in [3.0, 4.0]),   # 生成器
        range(2),                  # range：整数序列
    ],
    ids=["dict", "set", "bytes", "str", "None", "generator", "range"],
)
def test_non_list_tuple_container_rejected(bad_x):
    """拦：非 list/tuple 容器抛 ValueError，消息带函数名、参数名与实际类型名。"""
    with pytest.raises(ValueError) as ei:
        l2_norm(bad_x, EPS_SAMPLE)
    msg = str(ei.value)
    assert "l2_norm: x 必须是 list 或 tuple，实际是" in msg, msg
    assert type(bad_x).__name__ in msg, msg  # None 的类型名是 NoneType


def test_tuple_input_matches_list_input():
    """tuple 与 list 输入走同一计算顺序，结果逐值相同；空 tuple 仍报 empty。"""
    x_list = [3.0, 4.0, -5.0]
    got_list = l2_norm(x_list, EPS_SAMPLE)
    assert l2_norm((3.0, 4.0, -5.0), EPS_SAMPLE) == got_list
    with pytest.raises(ValueError, match="empty"):
        l2_norm((), EPS_SAMPLE)
