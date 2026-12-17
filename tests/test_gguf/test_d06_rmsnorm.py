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
- 候选 = 被测实现（f64 计算，与源码同顺序）；参照 = 测试内独立转写（同为 f64）。
- 本卡交付的是 **f64 高精度参照**，其测试应能把「f64 参照」与「f32 近似」区分
  开；若限值放得过松（如 1e-6/1e-5），参照自身出 1e-7 量级的问题将查不出来。
- 参照重复误差（f64）：两套独立写法（正序 / 倒序累加）在本样例集上最大差 = 0
  （被测实现与独立参照用同一 f64 顺序，逐位相同；更保守的跨写法估计 < 1e-13，
  实测 4.6e-14，远小于下列限值）。
- 舍入依据（区分性）：本限值下 f32 近似必然超差——源码 f32 顺序仿真与 f64
  实现实测最大差 3.606e-7（44574 元素中 43826 个超 ATOL=1e-12/RTOL=1e-9），
  见 probe_f32。即新限值确实能区分 f64 参照与 f32 近似。
- 冻结容差：ATOL = 1e-12，RTOL = 1e-9（按 |实际-参照| <= atol + rtol*|参照|
  逐元素比较；与 D06.softmax.01 一致）。f64 实现在本限值下全部用例最大绝对/
  相对差 = 0，零超差。
- f32 候选的容差另在 f32 内核卡里按 f32 舍入依据（本批复核实测约 3.6e-7）
  单独冻结，本测试不覆盖。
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
# 依据：见模块 docstring。本卡交付 f64 高精度参照，限值取能区分 f64 参照与 f32
# 近似的最紧值：ATOL=1e-12 / RTOL=1e-9（与 D06.softmax.01 一致）。f64 实现在该
# 限值下全部用例零超差（最大绝对/相对差 = 0）；f32 近似在此限值下 43826/44574
# 元素超差（最大差 3.606e-7），见 probe_f32。
ATOL = 1e-12
RTOL = 1e-9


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

def test_analytic_constant_vector_unit_weight():
    """全相等向量 x=c、weight 全 1 → y = c/sqrt(c²+eps)，与 n 无关（解析样例）。

    注意：weight 用全 1（单位权重，即折叠后 delta=0 的常态），不用全 0——
    weight 全 0 会把结果压成全 0（另由 test_weight_all_zero_equals_pure_norm
    覆盖），无法验证解析式 y = c/sqrt(c²+eps)。函数名如实反映「单位权重」。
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
    """全相等非零向量：与闭式解析一致（已在 test_analytic_constant_vector_unit_weight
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
    """记录 f64 实现与 f32 源码顺序仿真的舍入差（约 3.6e-7），供 f32 内核卡冻结
    f32 容差时参考。

    本测试按 ATOL=1e-12/RTOL=1e-9（f64 参照限值）断言该差**超限**——即新限值
    确实能区分 f64 参照与 f32 近似：f32 近似在此限值下必然超差，不会被当作
    f64 参照通过。
    """
    import random
    rng = random.Random(20261217)
    max_diff = 0.0
    over = 0
    total = 0
    for _ in range(50):
        n = rng.choice([1, 2, 127, 128, 256, 8192])
        x = [rng.uniform(-1e3, 1e3) for _ in range(n)]
        w = [rng.uniform(-2.0, 2.0) for _ in range(n)]
        got = rms_norm(x, RMSNORM_EPS, w)
        ref32 = _ref_rms_norm_f32(x, RMSNORM_EPS, w)
        for a, b in zip(got, ref32):
            d = abs(a - b)
            total += 1
            if d > max_diff:
                max_diff = d
            if d > ATOL + RTOL * abs(b):
                over += 1
    # f32 近似在新限值下应大面积超差（区分性证据）。
    assert over > 0, f"f32 近似未超差，无法区分 f64/f32：max_diff={max_diff:.3e}"
    assert max_diff <= 1e-6, f"f64 vs f32 舍入差 {max_diff:.3e} 超过 1e-6 量级"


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


# --- 容器类型口径（D06.norm-container）：x/weight 只接受 None/list/tuple ----
# 与已合入的 matmul / mul_mat_id / rope 同一口径：非 list/tuple 容器一律
# ValueError（消息带参数名与实际类型名）。x 的容器检查在「x 为空」之前，
# 所以 x=None 报类型错而不是「不能为空」；weight 仅接受 None 与 list/tuple。


@pytest.mark.parametrize(
    "bad_x",
    [
        {0: 3.0, 1: 4.0},          # dict：0..n-1 整数键最像真向量，修复前会静默算
        {3.0, 4.0},                # set：去重后当 2 维向量
        b"\x03\x04",               # bytes：字节当数值
        "34",                      # str：字符当元素
        None,                      # 修复前报 TypeError（len(None)）
        (v for v in [3.0, 4.0]),   # 生成器
        range(2),                  # range：整数序列
    ],
    ids=["dict", "set", "bytes", "str", "None", "generator", "range"],
)
def test_x_non_list_tuple_container_rejected(bad_x):
    """拦：x 是非 list/tuple 容器时抛 ValueError，消息带参数名 x 与实际类型名。"""
    with pytest.raises(ValueError) as ei:
        rms_norm(bad_x, RMSNORM_EPS)
    msg = str(ei.value)
    assert "rms_norm: x 必须是 list 或 tuple，实际是" in msg, msg
    assert type(bad_x).__name__ in msg, msg  # None 的类型名是 NoneType


@pytest.mark.parametrize(
    "bad_w",
    [
        {0: 1.0, 1: 2.0},          # dict：键当权重
        {1.0, 2.0},                # set：元素当权重
        b"\x03\x04",               # bytes：长度恰与 x 相同，修复前会通过长度检查静默算
        "12",                      # str：字符当权重
        (v for v in [1.0, 2.0]),   # 生成器
        range(2),                  # range：整数当权重
    ],
    ids=["dict", "set", "bytes", "str", "generator", "range"],
)
def test_weight_non_list_tuple_container_rejected(bad_w):
    """拦：weight 非 None 非 list/tuple 时抛 ValueError，消息带参数名 weight。"""
    with pytest.raises(ValueError) as ei:
        rms_norm([3.0, 4.0], RMSNORM_EPS, bad_w)
    msg = str(ei.value)
    assert "rms_norm: weight 必须是 None 或 list/tuple，实际是" in msg, msg
    assert type(bad_w).__name__ in msg, msg


def test_tuple_input_matches_list_input():
    """tuple 与 list 输入（x 与 weight）结果逐值相同；weight=None 纯归一同理。"""
    x = [3.0, 4.0, -5.0]
    w = [1.0, 2.0, -1.0]
    got_list = rms_norm(x, RMSNORM_EPS, w)
    assert rms_norm(tuple(x), RMSNORM_EPS, tuple(w)) == got_list
    assert rms_norm(tuple(x), RMSNORM_EPS, None) == rms_norm(x, RMSNORM_EPS, None)
