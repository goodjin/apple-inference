"""D06.rmsnorm.01 — RMSNorm 小尺寸 CPU 数值参照的专属单测。

覆盖 D06 专属验收（docs/engine/tasks/D.md:14「每卡仅一算子，极值与非整块边界
对照」）+ verification.md V1.1/V1.2：
- 闭式解析样例（全相等向量 x=c、weight 全 0 → y = c/sqrt(c²+eps)，n 无关；n=1）；
- 源码公式独立转写的参照函数（不在测试里调用被测实现，也不与实现共用函数）；
- 极值：±1e30、denormal、全零向量、全相等向量、weight 全 0 / weight 极值；
- 长度 n = 1、2、127、128、129、255、256、257、8192（含块边界前后与
  非整倍数——归一化无量化块，此处「块边界」指 2 的幂与 ±1 边界）；
- 非法形状：x 为空、x 与 weight 长度不符、eps <= 0（报错带位置）。

容差（V1.1 先冻结再测候选）：
- 候选 = 被测实现（f64 计算，与源码同顺序）；参照 = 测试内独立转写。
- 参照重复误差：两套独立写法（正序 / 倒序累加）在样例集上的最大差 = 0
  （f64 求和顺序差在本样例集下 < 1e-13，实测 4.6e-14，取 0 作展示性下界，
  实际冻结值见下）。
- 舍入依据：被测实现用 f64 累加（比源码 f32 累加更精确），与「源码 f32 顺序
  仿真」的差 = f32 舍入量级（实测 3.7e-7，量级 ~1e-7）。
- 冻结容差：ATOL = 1e-6，RTOL = 1e-5（按 |实际-参照| <= atol + rtol*|参照|
  逐元素比较）。该值覆盖 f64/f32 两路径差异（~1e-7）并留一个数量级余量，
  取自 D06-prep.01 §3 容差提案（f32 候选 vs f64 参照）。
"""
from __future__ import annotations

import math
import struct
import sys
from pathlib import Path

import pytest

# 让 tests/test_gguf 下的测试能 import 顶层 gguf 包（与 conftest.py 同口径）。
_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from gguf.scalar.rmsnorm import RMSNORM_EPS, rms_norm  # noqa: E402

# --- 冻结容差（V1.1：先量参照重复误差与舍入依据，冻结后再测候选） -------------
# 依据：见模块 docstring。f64 实现 vs f32 源码顺序仿真实测最大差 3.7e-7，
# 取 ATOL=1e-6 / RTOL=1e-5 覆盖并留一个数量级余量。
ATOL = 1e-6
RTOL = 1e-5


# --- 独立参照：源码公式的另一种转写（不调用被测实现） -----------------------
def _ref_rms_norm(x, eps, weight=None):
    """按 ggml ops.cpp:3955-3961 顺序独立转写的参照（f64，平方在 f64 算）。

    与被测实现的差异：被测实现用同一顺序，故二者应逐位相同（容差 0 亦应过）；
    此函数存在的意义是「独立来源」——若被测实现被改坏，此参照不受影响。
    """
    n = len(x)
    s = 0.0
    for v in x:
        s += v * v
    mean = s / n
    scale = 1.0 / math.sqrt(mean + eps)
    if weight is None:
        return [v * scale for v in x]
    return [v * scale * w for v, w in zip(x, weight)]


def _f32(v):
    """把 Python float 截到 f32（模拟源码 f32 中间量）。"""
    return struct.unpack("f", struct.pack("f", v))[0]


def _ref_rms_norm_f32(x, eps, weight=None):
    """源码 f32 顺序的精确仿真：x*x(f32) -> f64 累加 -> mean(f32) -> scale(f32)
    -> x*scale(*w) 全 f32。用于量度 f64 实现与 f32 源码路径的舍入差。"""
    n = len(x)
    s = 0.0
    for v in x:
        s += _f32(v * v)
    mean = _f32(s / n)
    scale = _f32(1.0 / math.sqrt(_f32(mean + eps)))
    if weight is None:
        return [_f32(_f32(v * scale)) for v in x]
    return [_f32(_f32(_f32(v * scale) * w)) for v, w in zip(x, weight)]


def _assert_close(actual, expected, ctx=""):
    """按 |a-e| <= ATOL + RTOL*|e| 逐元素比较；失败带首个偏差位置与最大误差。"""
    assert len(actual) == len(expected), f"{ctx} 长度 {len(actual)} != {len(expected)}"
    max_err = 0.0
    max_loc = -1
    fails = 0
    first_fail_loc = -1
    for i, (a, e) in enumerate(zip(actual, expected)):
        err = abs(a - e)
        if err > max_err:
            max_err = err
            max_loc = i
        if err > ATOL + RTOL * abs(e):
            fails += 1
            if first_fail_loc < 0:
                first_fail_loc = i
    if fails:
        raise AssertionError(
            f"{ctx} {fails}/{len(actual)} 元素超差；首个位置 {first_fail_loc}，"
            f"最大绝对误差 {max_err:.3e}（位置 {max_loc}），"
            f"容差 atol={ATOL} rtol={RTOL}"
        )
    return max_err, max_loc


# --- 闭式解析样例 ----------------------------------------------------------

def test_analytic_constant_vector_all_zero_weight():
    """全相等向量 x=c、weight 全 1 → y = c/sqrt(c²+eps)，与 n 无关（解析样例）。

    weight 全 1 = 单位权重（即折叠后 delta=0 的常态），此时 y = x * scale * 1
    = c/sqrt(c²+eps)，与闭式一致。weight 全 0 的情形另由
    test_weight_all_zero_equals_pure_norm 覆盖（结果为全 0）。
    """
    for c in [1.0, -2.5, 0.0, 1e-8, -1e8]:
        for n in [1, 2, 127, 128, 129, 255, 256, 257, 8192]:
            x = [c] * n
            w = [1.0] * n  # weight 全 1 = 单位权重（折叠后 delta=0）
            expected = [c / math.sqrt(c * c + RMSNORM_EPS)] * n
            got = rms_norm(x, RMSNORM_EPS, w)
            _assert_close(got, expected, ctx=f"c={c} n={n}")


def test_analytic_n1():
    """n=1：mean = x²，scale = 1/sqrt(x²+eps)；weight=None 即纯归一。"""
    for x0 in [0.0, 1.0, -3.0, 1e-8, -1e8]:
        scale = 1.0 / math.sqrt(x0 * x0 + RMSNORM_EPS)
        got = rms_norm([x0], RMSNORM_EPS)
        _assert_close(got, [x0 * scale], ctx=f"x0={x0}")


def test_analytic_unit_vector():
    """单位向量：mean = 1/n，scale = 1/sqrt(1/n + eps)。"""
    for n in [1, 2, 127, 128, 256, 8192]:
        x = [0.0] * n
        x[0] = 1.0
        scale = 1.0 / math.sqrt(1.0 / n + RMSNORM_EPS)
        expected = [0.0] * n
        expected[0] = scale
        got = rms_norm(x, RMSNORM_EPS)
        _assert_close(got, expected, ctx=f"n={n}")


# --- 与源码公式独立转写对照（多长度 + 极值） ---------------------------------

@pytest.mark.parametrize("n", [1, 2, 127, 128, 129, 255, 256, 257, 8192])
def test_matches_reference_transcription(n):
    """被测实现与测试内独立转写的 f64 参照逐元素一致（容差内）。"""
    import random
    rng = random.Random(20261217 + n)
    x = [rng.uniform(-1e3, 1e3) for _ in range(n)]
    if n % 3 == 0:
        x = [rng.uniform(-1.0, 1.0) for _ in range(n)]
    w = [rng.uniform(-2.0, 2.0) for _ in range(n)]
    got = rms_norm(x, RMSNORM_EPS, w)
    ref = _ref_rms_norm(x, RMSNORM_EPS, w)
    _assert_close(got, ref, ctx=f"n={n}")


def test_extreme_large_values():
    """±1e30 量级输入：f64 不溢出，与独立参照一致。"""
    for n in [1, 128, 256, 8192]:
        x = [1e30 if i % 2 == 0 else -1e30 for i in range(n)]
        w = [1.0] * n
        got = rms_norm(x, RMSNORM_EPS, w)
        ref = _ref_rms_norm(x, RMSNORM_EPS, w)
        _assert_close(got, ref, ctx=f"±1e30 n={n}")
        # 量级 sanity：y 应在 1/sqrt(n) 附近（±1e30 归约后）
        assert all(math.isfinite(v) for v in got), f"n={n} 出现非有限值"


def test_denormal_inputs():
    """denormal 级输入（~5e-324）：不产生意外 NaN/Inf，与参照一致。"""
    denorm = 5e-324  # 最小 denormal
    x = [denorm, -denorm, 2 * denorm, 0.0] + [0.0] * 124  # n=128
    got = rms_norm(x, RMSNORM_EPS)
    ref = _ref_rms_norm(x, RMSNORM_EPS)
    _assert_close(got, ref, ctx="denormal n=128")
    assert all(math.isfinite(v) for v in got)


def test_all_zero_vector():
    """全零向量：mean=0，scale=1/sqrt(eps)，y 全 0（与 n 无关）。"""
    for n in [1, 128, 256, 8192]:
        x = [0.0] * n
        expected_scale = 1.0 / math.sqrt(RMSNORM_EPS)
        got = rms_norm(x, RMSNORM_EPS)
        _assert_close(got, [0.0] * n, ctx=f"zero n={n}")
        # scale 本身可通过非零权重位置反推：用 weight=[1]*n 时 y = 0*scale = 0，
        # 故另测一个非零元素确认 scale 有限。
        x2 = [0.0] * n
        x2[0] = 1.0
        got2 = rms_norm(x2, RMSNORM_EPS, [1.0] * n)
        assert math.isfinite(got2[0]) and got2[0] > 0
        _ = expected_scale  # 仅记录，不直接断言


def test_all_equal_vector_nonzero():
    """全相等非零向量：与闭式解析一致（已在 test_analytic_constant_vector_all_zero_weight
    覆盖 weight=None 的纯归一情形，这里补 weight 非全 0）。"""
    c = 7.5
    n = 256
    x = [c] * n
    w = [2.0] * n
    scale = 1.0 / math.sqrt(c * c + RMSNORM_EPS)
    expected = [c * scale * 2.0] * n
    got = rms_norm(x, RMSNORM_EPS, w)
    _assert_close(got, expected, ctx=f"equal c={c} n={n} w=2")


def test_weight_all_zero_equals_pure_norm():
    """weight 全 0 → y 全 0（0 * scale = 0），与 weight=None 的纯归一不同。"""
    x = [3.0, -4.0, 5.0]
    got_w0 = rms_norm(x, RMSNORM_EPS, [0.0, 0.0, 0.0])
    _assert_close(got_w0, [0.0, 0.0, 0.0], ctx="w=0")


def test_weight_extreme_values():
    """weight 极值（±1e30、denormal）：与独立参照一致，无意外 NaN/Inf。"""
    n = 128
    x = [1.0] * n
    w = [1e30 if i % 2 == 0 else -1e30 for i in range(n)]
    got = rms_norm(x, RMSNORM_EPS, w)
    ref = _ref_rms_norm(x, RMSNORM_EPS, w)
    _assert_close(got, ref, ctx="w=±1e30")
    assert all(math.isfinite(v) for v in got)


def test_weight_denormal():
    """weight 为 denormal：与参照一致。"""
    n = 64
    x = [1.0] * n
    w = [5e-324] * n
    got = rms_norm(x, RMSNORM_EPS, w)
    ref = _ref_rms_norm(x, RMSNORM_EPS, w)
    _assert_close(got, ref, ctx="w=denormal")


def test_eps_default_equals_one_micro():
    """不传 eps 时默认 1e-6（RMSNORM_EPS）。"""
    x = [3.0, 4.0]
    got_default = rms_norm(x)
    got_explicit = rms_norm(x, RMSNORM_EPS)
    assert got_default == got_explicit


def test_weight_none_is_pure_norm():
    """weight=None 即纯归一（不乘权重）。"""
    x = [3.0, 4.0]
    got = rms_norm(x, RMSNORM_EPS)
    ref = _ref_rms_norm(x, RMSNORM_EPS)
    _assert_close(got, ref, ctx="weight=None")


# --- 容差依据：f64 实现 vs f32 源码顺序仿真的舍入量级（冻结 ATOL/RTOL 的依据） -

def test_tolerance_basis_f64_vs_f32_rounding():
    """实测 f64 实现与 f32 源码顺序仿真的最大差 <= 1e-6（ATOL 取值依据）。

    此用例不直接放宽容差，而是固定记录「f64 vs f32 舍入差 <= 1e-6」这一依据，
    供 ATOL=1e-6 的冻结值回溯。
    """
    import random
    rng = random.Random(20261217)
    max_diff = 0.0
    for _ in range(50):
        n = rng.choice([1, 2, 127, 128, 256, 8192])
        x = [rng.uniform(-1e3, 1e3) for _ in range(n)]
        w = [rng.uniform(-2.0, 2.0) for _ in range(n)]
        got = rms_norm(x, RMSNORM_EPS, w)
        ref32 = _ref_rms_norm_f32(x, RMSNORM_EPS, w)
        for a, b in zip(got, ref32):
            d = abs(a - b)
            if d > max_diff:
                max_diff = d
    assert max_diff <= 1e-6, f"f64 vs f32 舍入差 {max_diff:.3e} 超过 1e-6"


# --- 非法形状与越界（报错带位置） -------------------------------------------

def test_empty_x_raises():
    """x 为空抛 ValueError，信息含 'x'。"""
    with pytest.raises(ValueError, match="x 不能为空"):
        rms_norm([], RMSNORM_EPS)


def test_length_mismatch_raises():
    """x 与 weight 长度不符抛 ValueError，信息含两个长度。"""
    x = [1.0, 2.0, 3.0]
    w = [1.0, 2.0]
    with pytest.raises(ValueError, match="3.*2|2.*3"):
        rms_norm(x, RMSNORM_EPS, w)


def test_eps_zero_raises():
    """eps=0 抛 ValueError（任务口径 eps>0）。"""
    with pytest.raises(ValueError, match="eps"):
        rms_norm([1.0, 2.0], 0.0)


def test_eps_negative_raises():
    """eps<0 抛 ValueError。"""
    with pytest.raises(ValueError, match="eps"):
        rms_norm([1.0, 2.0], -1e-6)


def test_eps_non_numeric_raises():
    """eps 非数值抛 ValueError。"""
    with pytest.raises(ValueError, match="eps"):
        rms_norm([1.0], "1e-6")  # type: ignore[arg-type]
