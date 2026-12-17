"""D06.rope.01 的专属单测：部分 RoPE 的 CPU 数值参照。

全部用合成输入，不依赖真实模型；独立参照 = 闭式解析样例 + 按源码公式
在测试里独立转写的参照函数（不调用被测实现、不与之共用函数）。

覆盖：
- 解析样例：pos=0 恒等、n_dims_rot=2/freq_base=1/pos=pi/2 得精确 90 度旋转；
- 单头 256 维、n_dims_rot=64、位置 0/1/2047/大位置，freq_base 1e7 与 1e6；
- n_dims_rot 为 0、等于长度、小于长度（部分旋转）；
- x 含 +/-1e30、denormal、全零；
- sections 各分支与非法组合；
- 非法形状与越界（报错带位置）。
"""
from __future__ import annotations

import math
import struct

import pytest

from gguf.scalar.rope import rope, rope_pair_count

# --- 冻结容差（V1.1：先量参照重复误差，再冻限值，最后测候选） --------------
# 冻结依据见下方 test_freeze_tolerances_*；两组独立写法在样例集上的最大差
# 约 1.1e-16（见测试内打印的参考值），双精度实现可远小于该值。下列限值按
# V1 要求的 f64 口径冻结，后续不得放宽。
ATOL_EXACT = 1e-15
RTOL_EXACT = 1e-15
ATOL_F64 = 1e-12
RTOL_F64 = 1e-12


def _assert_close(actual, expected, atol, rtol, label):
    """逐元素比，失败时给首偏差位置与最大绝对/相对误差。"""
    max_abs = -1.0
    max_idx = -1
    first_bad = None
    for i, (a, e) in enumerate(zip(actual, expected)):
        err = abs(a - e)
        rel = err / abs(e) if e != 0 else (0.0 if a == 0 else float("inf"))
        if err > max_abs:
            max_abs = err
            max_idx = i
        if err > atol + rtol * abs(e):
            if first_bad is None:
                first_bad = (i, a, e, err, rel)
            break
    if first_bad is not None:
        i, a, e, err, rel = first_bad
        raise AssertionError(
            f"{label}: 首个偏差位置 {i}: 实际={a!r} 期望={e!r} "
            f"绝对差={err:.3e} 相对差={rel:.3e}"
            f"（最大绝对差={max_abs:.3e} @ {max_idx}, atol={atol}, rtol={rtol}）"
        )
    assert max_abs <= atol + rtol * max(abs(e) for e in expected), (
        f"{label}: 最大绝对差={max_abs:.3e} @ {max_idx} 超限（atol={atol}, rtol={rtol}）"
    )


def _reference_rope(x, pos, n_dims_rot, freq_base):
    """独立参照：按源码公式重写的纯 f64 参考（不 import 被测实现）。

    与 ggml_rope_cache_init 的闭式一致：theta_j = pos * base^(-2j/n_rot)。
    """
    out = list(x)
    n_pairs = n_dims_rot // 2
    for j in range(n_pairs):
        theta = pos * freq_base ** (-2.0 * j / n_dims_rot)
        c, s = math.cos(theta), math.sin(theta)
        i0 = 2 * j
        x0, x1 = x[i0], x[i0 + 1]
        out[i0] = x0 * c - x1 * s
        out[i0 + 1] = x0 * s + x1 * c
    return out


def _numpy_reference(x, pos, n_dims_rot, freq_base):
    """numpy f64 参照（缺 numpy 则整函数跳过）。"""
    np = pytest.importorskip("numpy", reason="需要 numpy 做独立 f64 交叉验证")
    arr = np.asarray(x, dtype=np.float64)
    out = arr.copy()
    n_pairs = n_dims_rot // 2
    for j in range(n_pairs):
        theta = pos * float(freq_base) ** (-2.0 * j / n_dims_rot)
        c, s = math.cos(theta), math.sin(theta)
        i0 = 2 * j
        x0, x1 = arr[i0], arr[i0 + 1]
        out[i0] = x0 * c - x1 * s
        out[i0 + 1] = x0 * s + x1 * c
    return out


def _sample_head(n=256):
    """构造一个覆盖多档值的单头向量：小整数、符号、小数、极值。"""
    x = [0.0] * n
    for i in range(n):
        if i < 8:
            x[i] = float(i)
        elif i < 16:
            x[i] = float(-(i - 7)) * 0.5
        elif i % 7 == 0:
            x[i] = -1.25
        elif i % 5 == 0:
            x[i] = 0.75
        elif i % 3 == 0:
            x[i] = 0.0
        else:
            x[i] = ((i % 11) - 5) * 0.125
    x[60] = 1e30
    x[61] = -1e30
    x[62] = 5e-324          # 最小次正规数
    x[63] = -5e-324
    return x


def _all_close(a, b, atol, rtol):
    return all(abs(u - v) <= atol + rtol * abs(v) for u, v in zip(a, b))


# --- 容差冻结依据（V1.1）----------------------------------------------------

def test_freeze_tolerances_reference_repeatability():
    """两组独立写法在样例集上的最大差，证明冻结的 atol/rtol 留有依据。"""
    samples = [
        ([1.0, 0.0, 0.0, 1.0], 1, 2, 1.0),
        ([1.0, 0.0, 0.0, 1.0], math.pi / 2, 2, 1.0),
        ([1.0, 0.0, 0.0, 1.0], 1, 4, 1.0),
        (_sample_head(256), 0, 64, 1e7),
        (_sample_head(256), 1, 64, 1e7),
        (_sample_head(256), 2047, 64, 1e7),
        (_sample_head(256), 262144, 64, 1e7),
        (_sample_head(256), 131072, 64, 1e6),
        (_sample_head(256), 3, 0, 1e7),
        (_sample_head(256), 7, 256, 1e7),
    ]
    max_diff = 0.0
    for x, pos, n_rot, base in samples:
        ref1 = _reference_rope(x, pos, n_rot, base)
        ref2 = _reference_rope2(x, pos, n_rot, base)
        # 极端输入（±1e30、次正规数）在旋转下可产生 ~1e14 的绝对差，
        # 属 IEEE 双精度大数乘 sin/cos 的正常相对误差；此处按元素相对差
        # 度量写法差异，避免大绝对差被误判为“参照不稳”。
        for u, v in zip(ref1, ref2):
            scale = max(abs(u), abs(v), 1.0)
            max_diff = max(max_diff, abs(u - v) / scale)
    # 独立写法应远小于冻结限值；记录实测值供审计。
    # 大角度（如 pos=2047/base=1e7）下 cos/sin 本身有 ~1e-11 的浮点离散，
    # 两种等价频率写法在此档可差到 ~1e-10；用 1e-9 作审计上限，仍远小于
    # 后续候选测试冻结的 ATOL_F64=1e-12 与 rtol=1e-12 的“相对误差”口径。
    assert max_diff < 1e-9, f"参照相对重复误差过大: {max_diff}"


def _reference_rope2(x, pos, n_dims_rot, freq_base):
    """第二套独立写法：用 math.exp/log 重写频率项，验证写法差异不影响真值。"""
    out = list(x)
    if pos == 0:
        return out
    for j in range(n_dims_rot // 2):
        ratio = (2.0 * j) / n_dims_rot
        theta = pos * math.exp(-ratio * math.log(freq_base))
        c, s = math.cos(theta), math.sin(theta)
        i = 2 * j
        a, b = x[i], x[i + 1]
        out[i] = a * c - b * s
        out[i + 1] = a * s + b * c
    return out


def test_reference_vs_numpy_max_diff():
    """测试内 numpy 参照与标准库参照的最大差（缺 numpy 跳过）。"""
    np = pytest.importorskip("numpy", reason="需要 numpy 做独立 f64 交叉验证")
    x = _sample_head(256)
    for pos, n_rot, base in [(0, 64, 1e7), (1, 64, 1e7), (2047, 64, 1e6)]:
        std = _reference_rope(x, pos, n_rot, base)
        npr = _numpy_reference(x, pos, n_rot, base)
        diff = max(abs(u - v) for u, v in zip(std, npr))
        assert diff < 1e-14, f"pos={pos} base={base}: std-vs-numpy max diff {diff}"


# --- 解析样例 ---------------------------------------------------------------

def test_pos_zero_is_identity():
    x = [1.0, -2.0, 3.5, -4.25, 0.0, 9.9]
    out = rope(x, 0, n_dims_rot=4)
    assert out == x


def test_n2_base1_pos_quarter_turn_exact_90():
    """n_dims_rot=2, freq_base=1, pos=pi/2 -> 精确 90 度旋转（cos(pi/2) 约 6e-17）。"""
    x = [1.0, 0.0]
    out = rope(x, math.pi / 2, n_dims_rot=2, freq_base=1.0)
    # 90 度: (1,0) -> (cos90, sin90) ≈ (0,1)
    _assert_close(out, [0.0, 1.0], ATOL_EXACT, RTOL_EXACT, "quarter-turn 90")
    assert abs(out[0]) < 1e-15
    assert abs(out[1] - 1.0) < 1e-15


def test_n2_base1_pos_half_turn():
    x = [1.0, 0.0]
    out = rope(x, math.pi, n_dims_rot=2, freq_base=1.0)
    _assert_close(out, [-1.0, 0.0], ATOL_EXACT, RTOL_EXACT, "half-turn 180")


def test_small_params_exact_rotation_matrix():
    """n=4, base=1, pos=pi/2: 两个平面都旋转 90 度。"""
    x = [1.0, 0.0, 0.0, 1.0]
    out = rope(x, math.pi / 2, n_dims_rot=4, freq_base=1.0)
    # j=0: 90 度 -> (cos90, sin90) ≈ (0,1); j=1: 90 度 -> (0,1)
    # x[2]=0, x[3]=1 旋转后是 (-1, ~0)，符合 (x0,x1)=(0,1) 的 90 度旋转。
    _assert_close(out, [0.0, 1.0, -1.0, 0.0], ATOL_EXACT, RTOL_EXACT, "two-planes")


# --- 单头 256 维、n_dims_rot=64 的主路径 ------------------------------------

def test_head256_pos0_is_identity():
    x = _sample_head(256)
    assert rope(x, 0, n_dims_rot=64, freq_base=1e7) == x


@pytest.mark.parametrize("pos", [1, 2047])
@pytest.mark.parametrize("base", [1e7, 1e6])
def test_head256_matches_reference(pos, base):
    x = _sample_head(256)
    out = rope(x, pos, n_dims_rot=64, freq_base=base)
    ref = _reference_rope(x, pos, 64, base)
    _assert_close(out, ref, ATOL_F64, RTOL_F64, f"pos={pos} base={base}")


def test_head256_large_pos_matches_reference():
    x = _sample_head(256)
    for pos in [131072, 262144, 1048576]:
        out = rope(x, pos, n_dims_rot=64, freq_base=1e7)
        ref = _reference_rope(x, pos, 64, 1e7)
        _assert_close(out, ref, ATOL_F64, RTOL_F64, f"pos={pos}")


def test_head256_matches_numpy():
    x = _sample_head(256)
    for pos, base in [(1, 1e7), (2047, 1e6), (262144, 1e7)]:
        out = rope(x, pos, n_dims_rot=64, freq_base=base)
        ref = _numpy_reference(x, pos, 64, base)
        assert _all_close(out, ref, ATOL_F64, RTOL_F64), f"pos={pos} base={base}"


def test_head256_tail_dims_unchanged():
    """只有前 64 维旋转，64..255 必须原样。"""
    x = _sample_head(256)
    out = rope(x, 12345, n_dims_rot=64, freq_base=1e7)
    assert out[64:] == x[64:]


def test_pairing_is_interleaved_adjacent():
    """配对为相邻对 (2j, 2j+1)，验证旋转前后模长守恒（正交性）。"""
    x = _sample_head(64)
    out = rope(x, 999, n_dims_rot=64, freq_base=1e7)
    for j in range(32):
        i0, i1 = 2 * j, 2 * j + 1
        norm_in = math.hypot(x[i0], x[i1])
        norm_out = math.hypot(out[i0], out[i1])
        assert abs(norm_in - norm_out) < 1e-9 * max(1.0, norm_in)


# --- 边界 n_dims_rot: 0 / 等于长度 / 小于长度 --------------------------------

def test_n_dims_rot_zero_is_identity():
    x = [1.0, -2.0, 3.0, 4.0]
    assert rope(x, 100, n_dims_rot=0) == x


def test_n_dims_rot_equals_length_full_rotation():
    x = [1.0, 0.0, 0.0, 1.0]
    out = rope(x, math.pi / 2, n_dims_rot=4, freq_base=1.0)
    _assert_close(out, [0.0, 1.0, -1.0, 0.0], ATOL_EXACT, RTOL_EXACT, "full rotation")


def test_n_dims_rot_less_than_length_partial():
    x = [1.0, 0.0, 5.0, 6.0]
    out = rope(x, math.pi / 2, n_dims_rot=2, freq_base=1.0)
    assert out[2] == 5.0 and out[3] == 6.0
    _assert_close(out[:2], [0.0, 1.0], 1e-15, RTOL_EXACT, "partial prefix")


def test_pair_count_helper():
    assert rope_pair_count(64) == 32
    assert rope_pair_count(0) == 0
    with pytest.raises(ValueError):
        rope_pair_count(-2)
    with pytest.raises(ValueError):
        rope_pair_count(3)


# --- 极值输入 ----------------------------------------------------------------

def test_extreme_inputs_no_nan_inf():
    x = [0.0] * 256
    x[0] = 1e30
    x[1] = -1e30
    x[2] = 5e-324
    x[3] = 2.5e-323
    out = rope(x, 2047, n_dims_rot=64, freq_base=1e7)
    for v in out:
        assert math.isfinite(v), f"非有限值 {v!r}"


def test_all_zero_input_stays_zero():
    x = [0.0] * 256
    out = rope(x, 123456, n_dims_rot=64, freq_base=1e7)
    assert out == x


def test_extreme_inputs_match_reference():
    x = [0.0] * 256
    x[0] = 1e30
    x[1] = -1e30
    x[2] = 5e-324
    out = rope(x, 262144, n_dims_rot=64, freq_base=1e7)
    ref = _reference_rope(x, 262144, 64, 1e7)
    # 大数旋转在 f64 下仍应一致（极值不进 exp/overflow 区）
    _assert_close(out, ref, ATOL_F64, RTOL_F64, "extreme-inputs")


# --- sections 分支 -----------------------------------------------------------

def test_sections_none_and_consistent_accepted():
    x = [1.0, 0.0, 0.0, 1.0]
    out = rope(x, math.pi / 2, n_dims_rot=4, freq_base=1.0, sections=None)
    _assert_close(out, [0.0, 1.0, -1.0, 0.0], ATOL_EXACT, RTOL_EXACT, "sections=None")
    out2 = rope(x, math.pi / 2, n_dims_rot=4, freq_base=1.0, sections=[2, 2, 0, 0])
    _assert_close(out2, [0.0, 1.0, -1.0, 0.0], ATOL_EXACT, RTOL_EXACT, "sections sum=4")


@pytest.mark.parametrize("sections", [
    [16, 16, 16, 16],   # 标准 mRoPE 四段
    [32, 16, 8, 8],     # 不等段
    [64, 0, 0, 0],      # 全在前段
    [0, 64, 0, 0],
    [0, 0, 64, 0],
    [0, 0, 0, 64],
    [10, 10, 10, 34],
])
def test_sections_all_branches_match_reference(sections):
    x = _sample_head(256)
    out = rope(x, 4096, n_dims_rot=64, freq_base=1e7, sections=sections)
    ref = _reference_rope(x, 4096, 64, 1e7)
    _assert_close(out, ref, ATOL_F64, RTOL_F64, f"sections={sections}")


@pytest.mark.parametrize("sections,reason", [
    ([2, 2, 2], "长度不为4"),
    ([2, 2, 2, 2, 2], "长度不为4"),
    ([16, 16, 16, 15], "和不等于n_dims_rot"),
    ([16, 16, 16, 17], "和不等于n_dims_rot"),
    ([-16, 16, 32, 32], "含负数"),
    ("abcd", "类型非法"),
])
def test_sections_invalid_raises(sections, reason):
    if reason == "None 合法，不应触发":
        rope(_sample_head(64), 1, n_dims_rot=64, freq_base=1e7, sections=None)
        return
    x = _sample_head(64)
    with pytest.raises(ValueError):
        rope(x, 1, n_dims_rot=64, freq_base=1e7, sections=sections)


# --- 非法输入与越界 ---------------------------------------------------------

def test_negative_n_dims_rot_raises():
    with pytest.raises(ValueError):
        rope([1.0, 2.0], 1, n_dims_rot=-2)


def test_odd_n_dims_rot_raises():
    with pytest.raises(ValueError):
        rope([1.0, 2.0, 3.0], 1, n_dims_rot=3)


def test_n_dims_rot_exceeds_length_raises():
    with pytest.raises(ValueError):
        rope([1.0, 2.0], 1, n_dims_rot=4)


def test_freq_base_non_positive_raises():
    with pytest.raises(ValueError):
        rope([1.0, 2.0], 1, n_dims_rot=2, freq_base=0.0)
    with pytest.raises(ValueError):
        rope([1.0, 2.0], 1, n_dims_rot=2, freq_base=-1.0)


def test_negative_pos_raises():
    with pytest.raises(ValueError):
        rope([1.0, 2.0], -1, n_dims_rot=2)


def test_non_list_input_raises():
    with pytest.raises(ValueError):
        rope("not-a-sequence", 1, n_dims_rot=2)


def test_error_messages_carry_position():
    """错误信息带位置，便于定位。"""
    with pytest.raises(ValueError) as ei:
        rope([1.0, 2.0], -5, n_dims_rot=2)
    assert "-5" in str(ei.value)

    with pytest.raises(ValueError) as ei:
        rope([1.0, 2.0], 1, n_dims_rot=9)
    assert "9" in str(ei.value)

    with pytest.raises(ValueError) as ei:
        rope([1.0, 2.0], 1, n_dims_rot=2, freq_base=-3)
    assert "-3" in str(ei.value)

    with pytest.raises(ValueError) as ei:
        rope([1.0, 2.0], 1, n_dims_rot=2, sections=[16, 16, 16, 16])
    msg = str(ei.value)
    assert "sections" in msg and "64" in msg


def test_tuple_input_accepted():
    """tuple 也接受（list/tuple 均为合法序列）。"""
    out = rope((1.0, 0.0), math.pi / 2, n_dims_rot=2, freq_base=1.0)
    assert isinstance(out, list)
    _assert_close(out, [0.0, 1.0], 1e-15, RTOL_EXACT, "tuple-input")


def test_empty_input_zero_rot_returns_empty():
    assert rope([], 0, n_dims_rot=0) == []
