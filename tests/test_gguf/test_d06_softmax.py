"""D06.softmax.01 专属单测：注意力 softmax 的 CPU 高精度数值参照。

覆盖 D06 专属验收（docs/engine/tasks/D.md D06 行「每卡仅一算子，极值与非整块
边界对照」+ verification.md V1「覆盖 0、1、块边界、非整倍数、极端值、非法形状」
「合法掩码负无穷单独比」「错误含首个偏差位置与最大误差」）。

参照来源（V1.1「不用被测内核生成期望」）：测试内**独立转写**的参照函数
``_ref_softmax``（按 ggml ``ggml_vec_soft_max_f32`` 流程：减 max → exp → double
求和 → 归一），与被测实现不共用任何函数；解析样例为闭式手算期望。需要 numpy
对照的项在测试函数内延迟 import，缺 numpy 时 pytest.skip 并写明原因。

容差（先量重复误差/跨实现差，再冻结，见文件顶部 ATOL/RTOL 注释）后测候选。
"""
from __future__ import annotations

import math

import pytest

from gguf.scalar.softmax import softmax

# --- 冻结限值（依据见下方 _freeze_note；不得见到失败再放宽） -----------------
# 冻结依据（V1.1）：
#   1) 参照重复误差——两套独立 f64 写法（普通 sum 与 math.fsum）在本样例集
#      （长度 1/2/31/32/33/127/128/129/256 × 各 200 随机 + 极值集）上逐元素最大
#      差 = 0.0（重复误差为 0，两写法在该良态集上逐位相同）。
#   2) 跨实现差——被测（纯 f64）vs numpy（独立实现）在本样例集上逐元素最大绝对
#      差 4.44e-16（= 1 ulp of f64），最大相对差 6.32e-16。
#   因此 f64 噪声底 ≈ 4.4e-16；取 atol=1e-12、rtol=1e-9，远高于噪声底、远低于
#   任何真实算法误差，冻结后测候选。
ATOL = 1e-12
RTOL = 1e-9

# D06「非整块边界」在本算子的口径：归约轴长度（softmax 无量化块），取 2 的幂
# 及其 ±1（31/32/33、127/128/129）与 256，覆盖块边界前后与非整倍数。
_SAMPLE_LENGTHS = [1, 2, 31, 32, 33, 127, 128, 129, 256]

_INF = float("inf")
_NINF = float("-inf")
_NAN = float("nan")


# --- 独立参照（与被测实现不共用函数；按 ggml 流程独立转写） ------------------

def _ref_softmax(logits):
    """独立参照：按 ggml_vec_soft_max_f32 流程转写，不用被测实现。"""
    if not logits:
        raise ValueError("ref: empty")
    m = logits[0]
    for v in logits[1:]:
        if not (m > v):  # 与 ggml MAX 宏一致的归约（NaN 会传播）
            m = v
    exps = [math.exp(v - m) for v in logits]
    s = math.fsum(exps)
    return [e / s for e in exps]


def _assert_close(got, want, ctx=""):
    """逐元素 |got-want| <= atol + rtol*|want|；失败带首个偏差位置与最大误差。"""
    assert len(got) == len(want), (ctx, len(got), len(want))
    max_abs = 0.0
    first_bad = None
    for i, (g, w) in enumerate(zip(got, want)):
        d = abs(g - w)
        if d > max_abs:
            max_abs = d
        if d > ATOL + RTOL * abs(w) and first_bad is None:
            first_bad = (i, g, w, d)
    assert first_bad is None, (
        f"{ctx} 首个偏差位置={first_bad[0]} got={first_bad[1]!r} "
        f"want={first_bad[2]!r} abs_err={first_bad[3]:.3e} "
        f"max_abs_err={max_abs:.3e} atol={ATOL} rtol={RTOL}"
    )
    return max_abs


def _rand_vec(n, seed):
    """固定种子的确定性随机向量（V1.2「固定随机种子」）。"""
    import random
    rng = random.Random(seed)
    return [rng.uniform(-30.0, 30.0) for _ in range(n)]


# --- 解析样例（闭式手算，最高置信度） ---------------------------------------

def test_analytic_log3_0():
    """ln3 与 0 → [0.75, 0.25]（闭式：e^ln3/(e^ln3+1)=3/4）。"""
    out = softmax([math.log(3), 0.0])
    _assert_close(out, [0.75, 0.25], "log3,0")
    assert out[0] == 0.75 and out[1] == 0.25


def test_analytic_single_element():
    """单元素 → [1.0]。"""
    assert softmax([5.0]) == [1.0]
    assert softmax([-3.5]) == [1.0]


def test_analytic_equal_values():
    """n 个相等值 → 各 1/n。"""
    for n in (1, 2, 31, 32, 33, 127, 128, 129, 256):
        out = softmax([2.0] * n)
        _assert_close(out, [1.0 / n] * n, f"equal n={n}")


def test_analytic_all_zero():
    """全零（长度 4）→ 各 0.25（相等值特例）。"""
    _assert_close(softmax([0.0, 0.0, 0.0, 0.0]), [0.25] * 4, "zeros")


def test_analytic_with_large_magnitudes_no_overflow():
    """含 ±1e30：不溢出、不出 NaN，和为 1（减 max 稳定）。"""
    out = softmax([1e30, -1e30, 0.0])
    assert all(not math.isnan(x) and not math.isinf(x) for x in out)
    _assert_close(out, [1.0, 0.0, 0.0], "1e30")
    assert abs(math.fsum(out) - 1.0) <= 1e-12


# --- 非法形状 ---------------------------------------------------------------

def test_empty_raises_value_error():
    """空列表抛 ValueError（归约轴长度 0 非法）。"""
    with pytest.raises(ValueError):
        softmax([])


# --- 输出和为 1（有限输入） -------------------------------------------------

def test_output_sums_to_one_finite():
    """有限输入下输出和为 1（f64 精确求和，容差 1e-12）。"""
    for n in _SAMPLE_LENGTHS:
        v = _rand_vec(n, seed=1000 + n)
        s = math.fsum(softmax(v))
        assert abs(s - 1.0) <= 1e-12, (n, s)


# --- 与独立参照逐值对照（随机 + 极值） -------------------------------------

@pytest.mark.parametrize("n", _SAMPLE_LENGTHS)
def test_matches_reference_random(n):
    """各长度随机向量与独立参照逐值对照（固定种子）。"""
    v = _rand_vec(n, seed=42 + n)
    _assert_close(softmax(v), _ref_softmax(v), f"random n={n}")


def test_matches_reference_extremes():
    """极值向量与独立参照对照：含 ±1e30、大整数、温度极端。"""
    cases = [
        [1e30, -1e30, 0.0],
        [0.0, 1e-9, 1e-18],           # 温度极低（差很小）
        [1e9, 1e9 + 1, 1e9 - 1],       # 大数 + 微差
        [-1e38, 0.0, 1e38],
        [700.0, 701.0, 702.0],         # exp 会溢，但减 max 后安全
    ]
    for v in cases:
        _assert_close(softmax(v), _ref_softmax(v), f"extreme {v[:3]}...")


# --- 非有限输入：逐条按 ggml C 实现推演 -------------------------------------

def test_neg_inf_mask_is_zero_others_sum_one():
    """含 −inf（掩码位）：该项为 0 且其余和为 1（合法掩码负无穷单独比）。"""
    out = softmax([1.0, 2.0, _NINF, 3.0])
    assert out[2] == 0.0
    finite_sum = math.fsum([out[0], out[1], out[3]])
    assert abs(finite_sum - 1.0) <= 1e-12
    # 与独立参照一致
    _assert_close(out, _ref_softmax([1.0, 2.0, _NINF, 3.0]), "neg_inf mask")


def test_pos_inf_propagates_nan():
    """含 +inf：max=+inf，命中项 exp(inf-inf)=NaN，NaN 传播到整个输出。"""
    out = softmax([1.0, _INF, 3.0])
    assert all(math.isnan(x) for x in out)


def test_all_neg_inf_propagates_nan():
    """全 −inf：max=-inf，exp(-inf-(-inf))=NaN，NaN 传播。"""
    out = softmax([_NINF, _NINF, _NINF])
    assert all(math.isnan(x) for x in out)


def test_nan_input_propagates_nan():
    """含 NaN：ggml MAX 归约把 NaN 带入 max，随后 NaN 传播到整个输出。"""
    out = softmax([1.0, _NAN, 3.0])
    assert all(math.isnan(x) for x in out)


# --- 非整块边界：归约轴长度边界前后 ----------------------------------------

@pytest.mark.parametrize("n", [31, 32, 33, 127, 128, 129])
def test_reduction_axis_boundaries(n):
    """归约轴长度边界（2^k 与 k±1）与独立参照一致（非整块边界对照）。"""
    v = _rand_vec(n, seed=99 + n)
    _assert_close(softmax(v), _ref_softmax(v), f"boundary n={n}")


def test_length_256_exact_length():
    """长度 256（= head_k=head_v 的实际 softmax 宽度）与独立参照逐值一致。"""
    v = _rand_vec(256, seed=2026)
    _assert_close(softmax(v), _ref_softmax(v), "len256")


# --- 容器类型拒绝（D06.route-container 追加，口径同已合入 matmul/rope） -------

# 非 list/tuple 容器样例：dict 用 0..n-1 整数键（最像真向量、修复前会静默算出
# 结果）、set 迭代出元素、bytes/range 迭代出整数、str 迭代出字符、None 与生成器
# 连 len 都不合法。消息按口径带参数名与实际类型名。
_BAD_CONTAINERS = [
    ("dict", dict(enumerate([1.0, 2.0, 3.0]))),
    ("set", {1.0, 2.0, 3.0}),
    ("bytes", b"\x01\x02\x03"),
    ("str", "123"),
    ("NoneType", None),
    ("generator", (v for v in [1.0, 2.0, 3.0])),
    ("range", range(3)),
]


@pytest.mark.parametrize(
    "kind,bad", _BAD_CONTAINERS, ids=[k for k, _ in _BAD_CONTAINERS]
)
def test_non_list_tuple_container_rejected(kind, bad):
    """非 list/tuple 容器一律 ValueError，消息带参数名与实际类型名。"""
    with pytest.raises(
        ValueError, match=rf"logits 必须是 list 或 tuple，实际是 {kind}"
    ):
        softmax(bad)


def test_tuple_input_matches_list():
    """tuple 输入与 list 输入逐值相同（容器口径接受 tuple，结果不变）。"""
    vals = [0.5, -1.25, 3.5, 2.0, 1.0]
    assert softmax(tuple(vals)) == softmax(list(vals))
