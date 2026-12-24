"""D06.activation.01 专属单测：SiLU / SwiGLU 的小尺寸 CPU 数值参照。

被测对象：``gguf/scalar/activation.py``（``silu``、``swiglu``）。
参照来源：**闭式解析样例** + **在本文件里独立转写的两套参照写法**，
两套写法都不调用被测实现，也不与被测实现共用任何函数。

覆盖 D06 专属验收（每卡仅一算子；极值与非整块边界对照）：

① 闭式解析样例：``silu(0)=0``、``silu(1)=e/(1+e)``、``silu(-1)=-1/(1+e)``；
   ``swiglu`` 用 ``gate=[0,1]``、``up=[2,3]`` 的手算值。
② ±0（含符号保留）、denormal（最小非规格化数）、±1e30、±inf、NaN、空列表。
③ 非整块边界：激活类没有量化块，边界口径取向量长度 1 / 31 / 32 / 33 /
   127 / 128 / 129（对齐常见的 32、128 通道数），每个长度都与两套参照逐值对照。
④ 非法形状与越界：``swiglu`` 两输入长度不等 → ``ValueError`` 且信息带首个越界位置；
   元素非数值 → ``TypeError`` 且信息带元素下标。
⑤ 非有限值传播：逐条按 ggml 的 C 实现推演（见 ``gguf/scalar/activation.py``
   模块 docstring 的数值口径表）。
⑥ f32 路径对照：用 ``struct`` 模拟 C 的 ``x/(1.0f+expf(-x))``（每步舍入到
   float32），确认本参照能当 f32 内核的对照基准用。

容差（**先量后冻**，数值与依据见下）：

    ATOL = 1e-15      RTOL = 1e-14        # 双精度实现 vs 两套独立写法
    F32_ATOL = 1e-30  F32_RTOL = 3e-7     # f32 路径模拟 vs 双精度参照

依据（量测脚本见交付报告；样本集与本文件 ``_sample_values()`` 完全一致，
共 1482 个输入：39 个极值/特殊值 + 长度 1/31/32/33/127/128/129 的定种子随机向量）：

- 写法 A（照源码顺序 ``x/(1+exp(-x))``）与写法 B（稳定改写，``x<=0`` 时用
  ``x*e^x/(1+e^x)``）在样本集上的最大差：绝对 ``5.551115123125783e-17``、
  相对 ``3.5980603658693768e-16``（相对差以写法 A 为基准、只在写法 A 非 0 的
  输入上统计；写法 A 在 ``x <= -709.78`` 处落到 ``-0.0``，该处只有绝对差，
  ≤ ``4e-306``，由 ATOL 兜住）。
- 参照的重复误差：同一输入连续算两次，两套写法的结果**位级一致**
  （1482 个输入 0 处不一致；NaN 用字节比较，不参与 ``==``）。
- 舍入依据：Python ``float`` 是 IEEE-754 binary64，逐元素运算顺序固定、无归约，
  ``math.exp`` 走 libm（同机重复可复现，跨机可能差最后 1 ulp）；因此容差按
  上面量到的两套写法之差再加余量冻结：``ATOL=1e-15``（约实测绝对差的 18 倍）、
  ``RTOL=1e-14``（约实测相对差的 28 倍）。
- f32 路径：``struct`` 模拟的 float32 计算与双精度参照的偏差，在 ``expf`` 不溢出的
  区间（``x > -88.7228``）最大相对偏差 ``1.3219156831944462e-07``（约 1.1 个 f32 ulp），
  故取 ``F32_RTOL=3e-7``；``x < -88.7228`` 时 ``expf`` 溢出为 ``inf``、f32 结果是
  ``-0.0``，双精度参照保留约 ``1e-42`` 的真值，绝对差 ≤ ``4e-42``，由
  ``F32_ATOL=1e-30`` 覆盖。

本文件只用标准库（``math`` / ``struct`` / ``random``），不依赖 numpy，
因此不会产生 skipped。
"""
from __future__ import annotations

import math
import random
import struct

import pytest

from gguf.scalar.activation import silu, swiglu

# --- 冻结容差（依据见模块 docstring） ---------------------------------------
ATOL = 1e-15
RTOL = 1e-14
F32_ATOL = 1e-30
F32_RTOL = 3e-7

# 量测时用过的样本集规模与容差口径（供报告核对）
SAMPLE_COUNT = 1482
MEASURED_MAX_ABS_SPREAD = 5.551115123125783e-17
MEASURED_MAX_REL_SPREAD = 3.5980603658693768e-16

# 激活类没有量化块；边界口径取这些向量长度
VECTOR_LENGTHS = (1, 31, 32, 33, 127, 128, 129)
RNG_SEED = 20261217

# 极值 / 特殊值（39 个）
SPECIAL_VALUES = (
    0.0, -0.0,
    5e-324, -5e-324,           # 最小非规格化双精度数
    1e-320, -1e-320,
    1e-300, -1e-300,
    1e30, -1e30,
    math.inf, -math.inf, math.nan,
    1.0, -1.0, 0.5, -0.5, 2.0, -2.0,
    20.0, -20.0, 40.0, -40.0, 100.0, -100.0,
    700.0, -700.0, 709.0, -709.0, 709.78, -709.78, 710.0, -710.0,
    744.0, -744.0, 745.0, -745.0,
    1e-308, -1e-308,
)


# --- 独立参照（不调用被测实现，也不与被测实现共用函数） ----------------------

def _ref_exp(value: float) -> float:
    """参照用的 exp：上溢按 IEEE 给 +inf（与 C 的 ``exp`` 一致）。"""
    try:
        return math.exp(value)
    except OverflowError:
        return math.inf


def _ref_silu_literal(value: float) -> float:
    """写法 A：照 ggml 源码顺序 ``x/(1+exp(-x))``（vec.h:1045-1048）。"""
    return value / (1.0 + _ref_exp(-value))


def _ref_silu_stable(value: float) -> float:
    """写法 B：稳定改写；``x<=0`` 用 ``x*e^x/(1+e^x)``，避免 exp 上溢丢精度。"""
    if value <= 0.0:
        exp_value = _ref_exp(value)
        return value * exp_value / (1.0 + exp_value)
    return value / (1.0 + _ref_exp(-value))


def _ref_swiglu_literal(gate, up):
    """写法 A 的 SwiGLU：``silu(gate) * up``（vec.cpp:449-452）。"""
    return [_ref_silu_literal(g) * u for g, u in zip(gate, up)]


def _ref_swiglu_stable(gate, up):
    """写法 B 的 SwiGLU。"""
    return [_ref_silu_stable(g) * u for g, u in zip(gate, up)]


def _sample_values():
    """量测与测试共用的样本集（顺序固定，便于复现实测数字）。"""
    values = list(SPECIAL_VALUES)
    rng = random.Random(RNG_SEED)
    for length in VECTOR_LENGTHS:
        for _ in range(length):
            values.append(rng.uniform(-1e3, 1e3))
            values.append(rng.uniform(-1.0, 1.0))
            values.append(
                math.copysign(10.0 ** rng.uniform(-323, 308), rng.choice((-1.0, 1.0)))
            )
    return values


def _random_vectors():
    """各边界长度的定种子随机向量（与 ``_sample_values`` 同源同序）。"""
    rng = random.Random(RNG_SEED)
    vectors = {}
    for length in VECTOR_LENGTHS:
        vectors[length] = [
            rng.uniform(-1e3, 1e3) for _ in range(length)
        ]
    return vectors


def _random_gate_up_vectors():
    """每个边界长度各一组门 / 上投影向量。"""
    rng = random.Random(RNG_SEED + 1)
    pairs = {}
    for length in VECTOR_LENGTHS:
        gate = [rng.uniform(-20.0, 20.0) for _ in range(length)]
        up = [rng.uniform(-5.0, 5.0) for _ in range(length)]
        pairs[length] = (gate, up)
    return pairs


# --- 比对工具（失败信息带首个偏差位置与最大误差） --------------------------

def _compare(actual, expected, atol: float, rtol: float, label: str) -> None:
    """逐值比对；失败时报告首个偏差位置与最大绝对/相对误差。"""
    assert len(actual) == len(expected), (
        f"{label}: 长度不一致（actual={len(actual)}, expected={len(expected)}）"
    )
    first_bad = None
    max_abs = 0.0
    max_rel = 0.0
    for index, (got, want) in enumerate(zip(actual, expected)):
        if math.isnan(got) or math.isnan(want):
            if math.isnan(got) != math.isnan(want) and first_bad is None:
                first_bad = index
            continue
        if math.isinf(got) or math.isinf(want):
            if got != want and first_bad is None:
                first_bad = index
            continue
        error = abs(got - want)
        if error > max_abs:
            max_abs = error
        if want != 0.0:
            relative = error / abs(want)
            if relative > max_rel:
                max_rel = relative
        if error > atol + rtol * abs(want) and first_bad is None:
            first_bad = index
    assert first_bad is None, (
        f"{label}: 首个偏差位置 index={first_bad}，"
        f"最大绝对误差={max_abs!r}，最大相对误差={max_rel!r}，"
        f"容差 atol={atol!r} rtol={rtol!r}"
    )


def _float32(value: float) -> float:
    """把双精度舍入到 float32（溢出按 IEEE 给 ±inf）。"""
    if math.isnan(value):
        return value
    try:
        return struct.unpack("<f", struct.pack("<f", value))[0]
    except OverflowError:
        return math.copysign(math.inf, value)


def _f32_silu(value: float) -> float:
    """模拟 C 的 ``ggml_silu_f32``：每步都舍入到 float32。"""
    x = _float32(value)
    exp_value = _float32(_ref_exp(-x))
    denominator = _float32(1.0 + exp_value)
    if math.isinf(x) and math.isinf(denominator):
        return math.nan
    if denominator == 0.0:
        return math.nan
    return _float32(x / denominator)


def _f32_exact(value: float) -> bool:
    """该双精度值能否被 float32 精确表示。"""
    return _float32(value) == value


# --- ① 闭式解析样例 --------------------------------------------------------

def test_silu_closed_form_samples():
    """silu(0)=0；silu(1)=e/(1+e)；silu(-1)=-1/(1+e)（用 math.e 常量，不走 exp 调用）。"""
    e = math.e
    assert silu([0.0])[0] == 0.0
    _compare(silu([1.0]), [e / (1.0 + e)], ATOL, RTOL, "silu(1) vs e/(1+e)")
    _compare(silu([-1.0]), [-1.0 / (1.0 + e)], ATOL, RTOL, "silu(-1) vs -1/(1+e)")
    # 已知双精度常量（独立于任何 exp 计算）
    _compare(silu([1.0]), [0.7310585786300049], ATOL, RTOL, "silu(1) vs 已知常量")


def test_swiglu_hand_computed_sample():
    """swiglu(gate=[0,1], up=[2,3]) 的手算值：0 与 3*e/(1+e)。"""
    e = math.e
    got = swiglu([0.0, 1.0], [2.0, 3.0])
    assert got[0] == 0.0
    _compare([got[1]], [3.0 * e / (1.0 + e)], ATOL, RTOL, "swiglu([0,1],[2,3])")
    _compare(got, [0.0, 3.0 * e / (1.0 + e)], ATOL, RTOL, "swiglu([0,1],[2,3]) 全量")


# --- ② 零、denormal、极值、空列表 ------------------------------------------

def test_silu_zero_sign_is_preserved():
    """±0 的符号保留（ggml 的 ``x/(1.0f+expf(-x))`` 不做符号归一）。"""
    plus = silu([0.0])[0]
    minus = silu([-0.0])[0]
    assert math.copysign(1.0, plus) == 1.0
    assert math.copysign(1.0, minus) == -1.0
    # swiglu 侧同样保留
    assert math.copysign(1.0, swiglu([-0.0], [1.0])[0]) == -1.0


def test_silu_denormal_inputs():
    """denormal：最小非规格化数的一半按「就近舍入到偶数」落到 0。"""
    min_subnormal = 5e-324
    got = silu([min_subnormal, -min_subnormal, 1e-320, -1e-320])
    assert got[0] == 0.0
    assert math.copysign(1.0, got[1]) == -1.0
    _compare(got[2:], [5e-321, -5e-321], ATOL, RTOL, "silu(denormal)")
    _compare(got, [_ref_silu_literal(v) for v in (min_subnormal, -min_subnormal, 1e-320, -1e-320)],
             ATOL, RTOL, "silu(denormal) vs 参照")


def test_silu_large_magnitude():
    """±1e30 与 exp 溢出边界：x <= -709.78 时结果为 -0.0（x/inf）。"""
    got = silu([1e30, -1e30, 700.0, -700.0, 710.0, -710.0])
    assert got[0] == 1e30
    assert got[1] == 0.0 and math.copysign(1.0, got[1]) == -1.0
    assert got[2] == 700.0
    _compare(got[3:], [_ref_silu_literal(-700.0), _ref_silu_literal(710.0), _ref_silu_literal(-710.0)],
             ATOL, RTOL, "silu(大数值) vs 参照")


def test_silu_empty_list():
    """空列表 → 空列表。"""
    assert silu([]) == []
    assert swiglu([], []) == []


# --- ③ 非整块边界：各长度向量逐值对照 --------------------------------------

def test_silu_matches_both_reference_writings_on_boundary_lengths():
    """长度 1/31/32/33/127/128/129 的随机向量与两套独立写法逐值对照。"""
    vectors = _random_vectors()
    for length in VECTOR_LENGTHS:
        values = vectors[length]
        got = silu(values)
        assert len(got) == length
        _compare(got, [_ref_silu_literal(v) for v in values], ATOL, RTOL,
                 f"silu 长度 {length} vs 写法 A")
        _compare(got, [_ref_silu_stable(v) for v in values], ATOL, RTOL,
                 f"silu 长度 {length} vs 写法 B")


def test_silu_matches_reference_on_full_sample_set():
    """整个样本集（极值 + 各长度随机）逐值对照两套独立写法。"""
    values = _sample_values()
    assert len(values) == SAMPLE_COUNT
    got = silu(values)
    _compare(got, [_ref_silu_literal(v) for v in values], ATOL, RTOL, "silu 全样本 vs 写法 A")
    _compare(got, [_ref_silu_stable(v) for v in values], ATOL, RTOL, "silu 全样本 vs 写法 B")


def test_swiglu_matches_both_reference_writings_on_boundary_lengths():
    """SwiGLU 在各边界长度上与两套独立写法逐值对照。"""
    pairs = _random_gate_up_vectors()
    for length in VECTOR_LENGTHS:
        gate, up = pairs[length]
        got = swiglu(gate, up)
        assert len(got) == length
        _compare(got, _ref_swiglu_literal(gate, up), ATOL, RTOL,
                 f"swiglu 长度 {length} vs 写法 A")
        _compare(got, _ref_swiglu_stable(gate, up), ATOL, RTOL,
                 f"swiglu 长度 {length} vs 写法 B")


# --- ④ 非法形状与越界 ------------------------------------------------------

def test_swiglu_length_mismatch_reports_first_out_of_range_position():
    """长度不等 → ValueError，信息带两个长度与首个越界位置。"""
    cases = [
        ([0.0, 1.0, 2.0], [1.0, 2.0], 2),
        ([0.0, 1.0], [1.0, 2.0, 3.0], 2),
        ([], [1.0], 0),
        ([1.0], [], 0),
    ]
    for gate, up, expected_index in cases:
        with pytest.raises(ValueError) as excinfo:
            swiglu(gate, up)
        message = str(excinfo.value)
        assert f"index={expected_index}" in message, message
        assert f"gate={len(gate)}" in message and f"up={len(up)}" in message, message


def test_swiglu_equal_length_is_accepted():
    """等长（含空）不报错。"""
    assert swiglu([1.0], [2.0]) == [2.0 * _ref_silu_literal(1.0)]
    assert swiglu([], []) == []


def test_non_numeric_element_raises_type_error_with_index():
    """元素非数值 → TypeError，信息带元素下标。"""
    with pytest.raises(TypeError) as excinfo:
        silu([1.0, "2.0"])
    assert "x[1]" in str(excinfo.value)

    with pytest.raises(TypeError) as excinfo:
        swiglu([1.0, None], [1.0, 2.0])
    assert "gate[1]" in str(excinfo.value)

    with pytest.raises(TypeError) as excinfo:
        swiglu([1.0, 2.0], [1.0, "x"])
    assert "up[1]" in str(excinfo.value)


# --- ⑤ 非有限值传播 --------------------------------------------------------

def test_silu_non_finite_propagation():
    """+inf→+inf；-inf→NaN；NaN→NaN（与 ggml 的 C 实现一致）。"""
    got = silu([math.inf, -math.inf, math.nan])
    assert math.isinf(got[0]) and got[0] > 0.0
    assert math.isnan(got[1])
    assert math.isnan(got[2])


def test_swiglu_non_finite_propagation():
    """swiglu 的非有限值传播逐条核对（含 IEEE 的 0*inf → NaN）。"""
    assert math.isinf(swiglu([math.inf], [2.0])[0])
    assert math.isnan(swiglu([math.inf], [0.0])[0])      # inf * 0 → NaN
    assert math.isnan(swiglu([-math.inf], [2.0])[0])     # silu(-inf) 已是 NaN
    assert math.isnan(swiglu([math.nan], [2.0])[0])
    assert math.isnan(swiglu([0.0], [math.inf])[0])      # 0 * inf → NaN
    assert math.isinf(swiglu([1.0], [math.inf])[0])
    assert math.isinf(swiglu([-1.0], [math.inf])[0]) and swiglu([-1.0], [math.inf])[0] < 0.0
    assert math.isnan(swiglu([1.0], [math.nan])[0])


# --- 参照自身的重复误差与两套写法的差（冻结容差的运行时复核） --------------

def test_reference_writings_agree_within_frozen_tolerance():
    """两套独立写法在样本集上的差 ≤ 冻结容差（复核冻结依据）。

    判定用合并判据 ``|A-B| <= ATOL + RTOL * max(|A|,|B|)``：
    写法 A 在 ``x <= -709.78`` 处让 ``exp`` 溢出成 ``inf``、结果落到 ``-0.0``，
    写法 B 仍保留约 ``1e-306`` 的真值——该处「相对差」无意义（分母是 0），
    只有绝对差有意义（≤ 4e-306），由 ATOL 兜住。
    """
    values = _sample_values()
    max_abs = 0.0
    max_rel = 0.0            # 只在写法 A 非 0 时统计（口径见模块 docstring）
    for value in values:
        a = _ref_silu_literal(value)
        b = _ref_silu_stable(value)
        if math.isnan(a) or math.isnan(b) or math.isinf(a) or math.isinf(b):
            assert math.isnan(a) == math.isnan(b)
            continue
        error = abs(a - b)
        max_abs = max(max_abs, error)
        if a != 0.0:
            max_rel = max(max_rel, error / abs(a))
        limit = ATOL + RTOL * max(abs(a), abs(b))
        assert error <= limit, (
            f"两套写法在 x={value!r} 处超出冻结容差："
            f"绝对差={error!r}，限制={limit!r}（写法 A={a!r}，写法 B={b!r}）"
        )
    assert max_abs <= ATOL, f"两套写法最大绝对差 {max_abs!r} 超过 ATOL={ATOL!r}"
    assert max_rel <= RTOL, f"两套写法最大相对差 {max_rel!r} 超过 RTOL={RTOL!r}"
    # 量测时的实测值（跨机可能差最后 1 ulp，故只做不严于冻结容差的核对）
    assert max_abs <= max(MEASURED_MAX_ABS_SPREAD * 4, ATOL)
    assert max_rel <= max(MEASURED_MAX_REL_SPREAD * 4, RTOL)


def test_reference_is_bitwise_repeatable():
    """参照的重复误差：同一输入算两次，两套写法都位级一致。"""
    values = _sample_values()
    for value in values:
        assert struct.pack("<d", _ref_silu_literal(value)) == struct.pack("<d", _ref_silu_literal(value))
        assert struct.pack("<d", _ref_silu_stable(value)) == struct.pack("<d", _ref_silu_stable(value))


def test_implementation_is_bitwise_repeatable():
    """被测实现的重复误差：同一输入算两次结果位级一致。"""
    values = _sample_values()
    once = silu(values)
    twice = silu(values)
    for a, b in zip(once, twice):
        assert struct.pack("<d", a) == struct.pack("<d", b)


# --- ⑥ f32 路径对照（给后面的 f32 内核用） ---------------------------------

def test_reference_matches_f32_path_within_frozen_tolerance():
    """struct 模拟的 f32 计算与本参照的偏差在冻结的 f32 容差内。"""
    rng = random.Random(RNG_SEED + 2)
    values = [
        0.0, -0.0, 1.0, -1.0, 0.5, -0.5, 2.0, -2.0, 20.0, -20.0, 40.0, -40.0,
        100.0, -100.0, 1e-30, -1e-30, 1e-38, -1e-38, 3.0e38, -3.0e38,
        700.0, -700.0, 88.0, -88.0, 89.0, -89.0, 1e30, -1e30,
    ]
    for _ in range(2000):
        values.append(_float32(rng.uniform(-100.0, 100.0)))
        values.append(_float32(rng.uniform(-1.0, 1.0)))
        values.append(_float32(math.copysign(10.0 ** rng.uniform(-38, 38), rng.choice((-1.0, 1.0)))))
    values = [v for v in values if _f32_exact(v)]

    reference = silu(values)
    f32_results = [_f32_silu(v) for v in values]
    _compare(f32_results, reference, F32_ATOL, F32_RTOL, "f32 路径 vs 双精度参照")


def test_f32_path_tail_matches_zero_within_absolute_tolerance():
    """负尾（expf 溢出区）：f32 结果是 -0.0，与双精度参照的差在绝对容差内。

    f32 里 ``expf`` 的溢出点是 ``expf(y) > FLT_MAX``，即 ``y > ln(FLT_MAX) ≈
    88.7228``；所以只有 ``x < -88.7228`` 才落到「``expf(-x)`` 溢出 → ``x/inf``
    → ``-0.0``」。``x = -88.7`` 还没溢出，f32 结果是有限的负小数
    （约 -2.67e-37），由主对照用例覆盖。
    """
    for value in (-88.8, -89.0, -100.0, -700.0, -1e30):
        f32_result = _f32_silu(value)
        reference = silu([value])[0]
        assert f32_result == 0.0 and math.copysign(1.0, f32_result) == -1.0
        assert abs(f32_result - reference) <= F32_ATOL


def test_f32_path_just_below_overflow_threshold_stays_finite():
    """x = -88.7 尚未越过 expf 溢出点，f32 结果是有限负数且贴近双精度参照。"""
    f32_result = _f32_silu(-88.7)
    reference = silu([-88.7])[0]
    assert math.isfinite(f32_result) and f32_result < 0.0
    _compare([f32_result], [reference], F32_ATOL, F32_RTOL, "f32(-88.7) vs 双精度参照")
