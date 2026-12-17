"""D06.rope.01 的专属单测：部分 IMROPE 的 CPU 数值参照。

全部用合成输入；独立参照 = 手算闭式样例 + 按源码公式独立转写的参照函数，
不调用被测实现。覆盖半分对、四轴位置、sections 配额、极值、边界与非法输入。
"""
from __future__ import annotations

import math

import pytest

from gguf.scalar.rope import rope

# --- 冻结容差（V1.1：先量参照重复误差，再冻限值，最后测候选） --------------
# 候选 vs 独立 f64 参照：主路径 1e-12；已核对源码语义的解析样例 1e-15。
# 1e-9 只是“两套独立写法”的参照重复性审计上限，不是候选限值；大角度档的
# cos/sin 本身有约 1e-11 级浮点离散，故审计上限取 1e-9。
ATOL_F64 = 1e-12
RTOL_F64 = 1e-12
ATOL_EXACT = 1e-15
RTOL_EXACT = 1e-15
REF_REPEAT_MAX = 1e-9


def _assert_close(actual, expected, atol, rtol, label):
    """逐元素比；失败给首个偏差位置、首偏差值与全程最大差。"""
    max_abs = 0.0
    max_idx = -1
    first_bad = None
    for i, (a, e) in enumerate(zip(actual, expected)):
        err = abs(a - e)
        if err > max_abs:
            max_abs = err
            max_idx = i
        if first_bad is None and err > atol + rtol * abs(e):
            first_bad = (i, a, e, err)
    if first_bad is not None:
        i, a, e, err = first_bad
        raise AssertionError(
            f"{label}: 首个偏差位置 {i}: 实际={a!r} 期望={e!r} "
            f"绝对差={err:.3e}（全程最大差={max_abs:.3e} @ {max_idx}, "
            f"atol={atol}, rtol={rtol}）"
        )
    assert max_abs <= atol + rtol * max(abs(e) for e in expected), (
        f"{label}: 全程最大差={max_abs:.3e} @ {max_idx} 超限"
        f"（atol={atol}, rtol={rtol}）"
    )


def _sample_head(n=256):
    """构造一个覆盖多档值的单头向量。"""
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
    x[62] = 5e-324
    x[63] = -5e-324
    return x


def _reference_half_split(x, pos, n_dims_rot, freq_base, sections=None):
    """独立参照：按 ops.cpp:6000-6040/6062-6080/6180-6200 半分对 + IMROPE 轴。"""
    out = list(x)
    n_pairs = n_dims_rot // 2
    if n_pairs == 0:
        return out
    if sections is None:
        sec = (n_pairs, 0, 0, 0)
    else:
        sec = tuple(sections)
        if len(sec) != 4 or sum(sec) != n_pairs or any(v < 0 for v in sec):
            raise ValueError("bad sections")
    if isinstance(pos, (int, float)) and not isinstance(pos, bool):
        p_t = p_h = p_w = p_e = float(pos)
    else:
        p_t, p_h, p_w, p_e = (float(v) for v in pos)
    positions = (p_t, p_h, p_w, p_e)
    for j in range(n_pairs):
        sector = j % sum(sec)
        if sector % 3 == 0 and sector < 3 * sec[0]:
            axis = 0
        elif sector % 3 == 1 and sector < 3 * sec[1]:
            axis = 1
        elif sector % 3 == 2 and sector < 3 * sec[2]:
            axis = 2
        else:
            axis = 3
        theta = positions[axis] * float(freq_base) ** (-2.0 * j / n_dims_rot)
        c, s = math.cos(theta), math.sin(theta)
        i0 = j
        i1 = j + n_pairs
        a, b = x[i0], x[i1]
        out[i0] = a * c - b * s
        out[i1] = a * s + b * c
    return out


def _reference_pairwise_product(x, pos, n_dims_rot, freq_base, sections=None):
    """第三套独立写法：预生成 cos/sin 列表，显式半分对写回。"""
    out = list(x)
    n_pairs = n_dims_rot // 2
    sec = (n_pairs, 0, 0, 0) if sections is None else tuple(sections)
    positions = (float(pos),) * 4 if isinstance(pos, (int, float)) else tuple(map(float, pos))
    cs = []
    sn = []
    for j in range(n_pairs):
        sector = j % sum(sec)
        axis = 0
        if sector % 3 == 1 and sector < 3 * sec[1]:
            axis = 1
        elif sector % 3 == 2 and sector < 3 * sec[2]:
            axis = 2
        elif not (sector % 3 == 0 and sector < 3 * sec[0]):
            axis = 3
        theta = positions[axis] * math.exp((-2.0 * j / n_dims_rot) * math.log(freq_base))
        cs.append(math.cos(theta))
        sn.append(math.sin(theta))
    for j in range(n_pairs):
        i0 = j
        i1 = j + n_pairs
        out[i0] = x[i0] * cs[j] - x[i1] * sn[j]
        out[i1] = x[i0] * sn[j] + x[i1] * cs[j]
    return out


def _all_close(a, b, atol, rtol):
    return all(abs(u - v) <= atol + rtol * abs(v) for u, v in zip(a, b))


# --- 参照重复性审计（先于候选）----------------------------------------------

def test_reference_repeatability_audit():
    """闭式 pow 写法与预计算 cos/sin 乘积表写法在样例集上的相对差须低于审计上限 1e-9。"""
    x = _sample_head(256)
    samples = [
        ([1.0, 0.0, 0.0, 1.0], 1, 4, 1.0, (2, 0, 0, 0)),
        ([1.0, 0.0, 0.0, 1.0], math.pi / 2, 4, 1.0, (2, 0, 0, 0)),
        (x, 0, 64, 1e7, (32, 0, 0, 0)),
        (x, 1, 64, 1e7, (32, 0, 0, 0)),
        (x, 2047, 64, 1e7, (11, 11, 10, 0)),
        (x, 262144, 64, 1e7, (11, 11, 10, 0)),
        (x, 131072, 64, 1e6, (11, 11, 10, 0)),
        (x, 7, 128, 1e7, (64, 0, 0, 0)),
    ]
    max_rel = 0.0
    for x, pos, n_rot, base, sec in samples:
        a = _reference_half_split(x, pos, n_rot, base, sec)
        c = _reference_pairwise_product(x, pos, n_rot, base, sec)
        for u, w in zip(a, c):
            scale = max(abs(u), abs(w), 1.0)
            max_rel = max(max_rel, abs(u - w) / scale)
    assert max_rel < REF_REPEAT_MAX, f"参照相对重复误差 {max_rel:.3e} 超过审计上限"


# --- 配对语义（半分对；能抓住相邻对错误）-----------------------------------

def test_half_split_pairing_explicit_90_deg():
    """n_dims_rot=4、base=1、pos=pi/2：两个半分对都旋转 90 度。"""
    x = [1.0, 0.0, 0.0, 1.0]
    out = rope(x, math.pi / 2, n_dims_rot=4, freq_base=1.0, sections=[2, 0, 0, 0])
    # (x0,x2)=(1,0) -> (0,1); (x1,x3)=(0,1) -> (-1,0)
    _assert_close(out, [0.0, -1.0, 1.0, 0.0], ATOL_EXACT, RTOL_EXACT, "half-split 90")


def test_adjacent_pair_would_fail_this_case():
    """拦相邻对错误：若实现按相邻对 (2j,2j+1) 旋转，输出会与半分对结果不同。

    输入 x=[1,0,0,1]、pos=pi/2、base=1、sections=[2,0,0,0] 下，半分对实现
    输出 [0,-1,1,0]；真实相邻对实现输出 [0,1,-1,0]（pair0 把 (x0,x1) 当一对
    转 90 得 (0,1)，pair1 把 (x2,x3) 当一对转 90 得 (-1,0)）。两种期望逐位
    不同，故断言 out != [0,1,-1,0] 能抓住相邻对错误。
    """
    x = [1.0, 0.0, 0.0, 1.0]
    out = rope(x, math.pi / 2, n_dims_rot=4, freq_base=1.0, sections=[2, 0, 0, 0])
    adjacent_wrong = [0.0, 1.0, -1.0, 0.0]
    assert not _all_close(out, adjacent_wrong, ATOL_EXACT, RTOL_EXACT)


def test_half_split_norm_conservation():
    """半分对旋转保持每对模长（用普通值样例，避开极值相对误差）。"""
    x = [float(i) for i in range(64)]
    out = rope(x, 999, n_dims_rot=64, freq_base=1e7, sections=[16, 16, 0, 0])
    for j in range(32):
        i0, i1 = j, j + 32
        assert abs(math.hypot(x[i0], x[i1]) - math.hypot(out[i0], out[i1])) < 1e-9


# --- 四轴位置与 sections ----------------------------------------------------

def test_scalar_pos_equals_four_axes_same_value():
    x = _sample_head(64)
    a = rope(x, 123, n_dims_rot=64, freq_base=1e7, sections=[11, 11, 10, 0])
    b = rope(x, [123, 123, 123, 123], n_dims_rot=64, freq_base=1e7, sections=[11, 11, 10, 0])
    assert a == b


def test_model_sections_11_11_10_0_accepted():
    x = _sample_head(256)
    out = rope(x, 2047, n_dims_rot=64, freq_base=1e7, sections=[11, 11, 10, 0])
    ref = _reference_half_split(x, 2047, 64, 1e7, [11, 11, 10, 0])
    _assert_close(out, ref, ATOL_F64, RTOL_F64, "model sections")


def test_four_axes_different_hand_computed():
    """sections=[1,1,0,0], base=1, pos=[pi/2, pi, 0, 0]。
    j=0 sector0 -> t 轴 90 度；j=1 sector1 -> h 轴 180 度。"""
    x = [1.0, 0.0, 0.0, 1.0]
    out = rope(x, [math.pi / 2, math.pi, 5, 9], n_dims_rot=4, freq_base=1.0, sections=[1, 1, 0, 0])
    # pair0 (x0,x2)=(1,0) 转90 -> (0,1); pair1 (x1,x3)=(0,1) 转180 -> (0,-1)
    _assert_close(out, [0.0, 0.0, 1.0, -1.0], ATOL_EXACT, RTOL_EXACT, "axis selection")


def test_four_axes_axis_selection_hand_computed():
    """sections=[1,1,0,0], n_dims_rot=4, base=1, pos=[pi/2, pi, 0, 0]。
    j=0: sector0 -> t 轴 90 度；j=1: sector1 -> h 轴 180 度。"""
    x = [1.0, 0.0, 0.0, 1.0]
    out = rope(x, [math.pi / 2, math.pi, 5, 9], n_dims_rot=4, freq_base=1.0, sections=[1, 1, 0, 0])
    # pair0 (x0,x2)=(1,0) 转90 -> (0,1); pair1 (x1,x3)=(0,1) 转180 -> (0,-1)
    _assert_close(out, [0.0, 0.0, 1.0, -1.0], ATOL_EXACT, RTOL_EXACT, "axis selection")


def test_four_axes_w_axis_hand_computed():
    """sections=[1,1,1,0], base=1, pos=[0,0,theta,0]：j=2 落 w 轴。

    n_dims_rot=6 → n_pairs=3；sector=j%3：j=0→t、j=1→h、j=2→w。只 w 轴给
    pos_w=theta，t/h 为 0 故 pair0/pair1 恒等。取 theta=pi/2，则 pair2
    (x2,x5)=(0,1) 转 90 度 → (-1,0)，输出 [x0,x1,-1,x3,x4,~0]。
    """
    x = [3.0, 4.0, 0.0, 5.0, 6.0, 1.0]
    out = rope(
        x, [0.0, 0.0, math.pi / 2, 0.0],
        n_dims_rot=6, freq_base=1.0, sections=[1, 1, 1, 0],
    )
    # pair0 (x0,x3)=(3,5) pos_t=0 恒等；pair1 (x1,x4)=(4,6) pos_h=0 恒等；
    # pair2 (x2,x5)=(0,1) pos_w=pi/2 转90 -> (0*cos-1*sin, 0*sin+1*cos)=(-1,0)
    _assert_close(out, [3.0, 4.0, -1.0, 5.0, 6.0, 0.0], ATOL_F64, RTOL_F64, "w-axis selection")


def test_four_axes_extra_axis_hand_computed():
    """sections=[1,0,1,0], base=1, pos=[0,0,0,theta]：j=1 落 extra 轴。

    n_dims_rot=4 → n_pairs=2；sector=j%2：j=0→t、j=1→h。但 sec[1]=0，
    sector1%3==1 但 1 >= 3*sec[1]=0 不满足，落 extra 轴（轴3）。只 extra
    轴给 pos_e=theta，t 轴为 0 故 pair0 恒等。取 theta=pi，pair1 (x1,x3)
    =(0,1) 转 180 度 → (0,-1)，输出 [x0,0,x2,-1]。
    """
    x = [2.0, 0.0, 7.0, 1.0]
    out = rope(
        x, [0.0, 0.0, 0.0, math.pi],
        n_dims_rot=4, freq_base=1.0, sections=[1, 0, 1, 0],
    )
    # pair0 (x0,x2)=(2,7) pos_t=0 恒等；pair1 (x1,x3)=(0,1) 落 extra 轴 pos_e=pi 转180 -> (0,-1)
    _assert_close(out, [2.0, 0.0, 7.0, -1.0], ATOL_EXACT, RTOL_EXACT, "extra-axis selection")


# --- 主路径：单头 256 维、n_dims_rot=64、模型 sections ----------------------

def test_pos_zero_identity():
    x = _sample_head(256)
    assert rope(x, 0, n_dims_rot=64, freq_base=1e7, sections=[11, 11, 10, 0]) == x


@pytest.mark.parametrize("pos", [1, 2047])
@pytest.mark.parametrize("base", [1e7, 1e6])
def test_head256_matches_reference(pos, base):
    x = _sample_head(256)
    out = rope(x, pos, n_dims_rot=64, freq_base=base, sections=[11, 11, 10, 0])
    ref = _reference_half_split(x, pos, 64, base, [11, 11, 10, 0])
    _assert_close(out, ref, ATOL_F64, RTOL_F64, f"pos={pos} base={base}")


def test_head256_large_positions_match_reference():
    x = _sample_head(256)
    for pos in [131072, 262144, 1048576]:
        out = rope(x, pos, n_dims_rot=64, freq_base=1e7, sections=[11, 11, 10, 0])
        ref = _reference_half_split(x, pos, 64, 1e7, [11, 11, 10, 0])
        _assert_close(out, ref, ATOL_F64, RTOL_F64, f"pos={pos}")


def test_head256_matches_third_reference():
    x = _sample_head(256)
    out = rope(x, 2047, n_dims_rot=64, freq_base=1e7, sections=[11, 11, 10, 0])
    ref = _reference_pairwise_product(x, 2047, 64, 1e7, [11, 11, 10, 0])
    assert _all_close(out, ref, ATOL_F64, RTOL_F64)


def test_tail_dims_unchanged():
    x = _sample_head(256)
    out = rope(x, 12345, n_dims_rot=64, freq_base=1e7, sections=[11, 11, 10, 0])
    assert out[64:] == x[64:]


# --- 边界 n_dims_rot --------------------------------------------------------

def test_n_dims_rot_zero_is_identity():
    x = [1.0, -2.0, 3.0, 4.0]
    assert rope(x, 100, n_dims_rot=0) == x


def test_n_dims_rot_equals_length():
    x = [1.0, 0.0, 0.0, 1.0]
    out = rope(x, math.pi / 2, n_dims_rot=4, freq_base=1.0, sections=[2, 0, 0, 0])
    _assert_close(out, [0.0, -1.0, 1.0, 0.0], ATOL_EXACT, RTOL_EXACT, "full rotation")


def test_n_dims_rot_less_than_length_partial():
    x = [1.0, 0.0, 5.0, 6.0]
    out = rope(x, math.pi / 2, n_dims_rot=2, freq_base=1.0, sections=[1, 0, 0, 0])
    assert out[2] == 5.0 and out[3] == 6.0
    _assert_close(out[:2], [0.0, 1.0], ATOL_EXACT, RTOL_EXACT, "partial prefix")


# --- 极值 -------------------------------------------------------------------

def test_extreme_inputs_no_nan_inf():
    x = [0.0] * 256
    x[0] = 1e30
    x[1] = -1e30
    x[2] = 5e-324
    x[3] = -5e-324
    out = rope(x, 2047, n_dims_rot=64, freq_base=1e7, sections=[11, 11, 10, 0])
    for v in out:
        assert math.isfinite(v), f"非有限值 {v!r}"


def test_all_zero_input_stays_zero():
    x = [0.0] * 256
    assert rope(x, 123456, n_dims_rot=64, freq_base=1e7, sections=[11, 11, 10, 0]) == x


def test_data_nan_propagates():
    x = [0.0] * 4
    x[0] = float("nan")
    out = rope(x, 1, n_dims_rot=4, freq_base=1e7, sections=[2, 0, 0, 0])
    assert math.isnan(out[0])


# --- 非法输入 ---------------------------------------------------------------

def test_sections_must_sum_to_n_pairs():
    x = _sample_head(64)
    for sec in ([11, 11, 11, 0], [10, 10, 10, 0], [16, 16, 16, 16], [-1, 33, 0, 0], [1, 2, 3]):
        with pytest.raises(ValueError) as ei:
            rope(x, 1, n_dims_rot=64, freq_base=1e7, sections=sec)
        assert "sections" in str(ei.value)


def test_sections_sum_must_be_half_not_full():
    """模型 sections [11,11,10,0] 的和是 32 = n_dims_rot/2，不能按 64 校验。"""
    x = _sample_head(64)
    rope(x, 1, n_dims_rot=64, freq_base=1e7, sections=[11, 11, 10, 0])
    with pytest.raises(ValueError):
        rope(x, 1, n_dims_rot=64, freq_base=1e7, sections=[11, 11, 10, 0, 0])


def test_negative_n_dims_rot_raises():
    with pytest.raises(ValueError):
        rope([1.0, 2.0], 1, n_dims_rot=-2)


def test_odd_n_dims_rot_raises():
    with pytest.raises(ValueError):
        rope([1.0, 2.0, 3.0], 1, n_dims_rot=3)


def test_n_dims_rot_exceeds_length_raises():
    with pytest.raises(ValueError):
        rope([1.0, 2.0], 1, n_dims_rot=4)


@pytest.mark.parametrize("base", [0.0, -1.0, float("nan"), float("inf")])
def test_freq_base_must_be_positive_finite(base):
    with pytest.raises(ValueError):
        rope([1.0, 2.0], 1, n_dims_rot=2, freq_base=base)


@pytest.mark.parametrize("pos", [-1, float("nan"), float("inf")])
def test_pos_must_be_nonnegative_finite(pos):
    with pytest.raises(ValueError):
        rope([1.0, 2.0], pos, n_dims_rot=2)


def test_non_list_input_raises():
    with pytest.raises(ValueError):
        rope("nope", 1, n_dims_rot=2)


def test_error_messages_carry_position():
    with pytest.raises(ValueError) as ei:
        rope([1.0, 2.0], -5, n_dims_rot=2)
    assert "-5" in str(ei.value)
    with pytest.raises(ValueError) as ei:
        rope([1.0, 2.0], 1, n_dims_rot=9)
    assert "9" in str(ei.value)
    with pytest.raises(ValueError) as ei:
        rope([1.0, 2.0], 1, n_dims_rot=2, freq_base=-3)
    assert "-3" in str(ei.value)


def test_tuple_input_accepted():
    out = rope((1.0, 0.0), math.pi / 2, n_dims_rot=2, freq_base=1.0, sections=[1, 0, 0, 0])
    assert isinstance(out, list)
    _assert_close(out, [0.0, 1.0], ATOL_EXACT, RTOL_EXACT, "tuple-input")


def test_empty_input_zero_rot_returns_empty():
    assert rope([], 0, n_dims_rot=0) == []
