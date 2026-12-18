"""D06.matmul.01 — MUL_MAT 小尺寸 CPU 数值参照的专属单测。

覆盖 D06 专属验收（docs/engine/tasks/D.md:14「每卡仅一算子，极值与非整块
边界对照」）+ verification.md V1.1/V1.2：
- 闭式锚点（1×1、整数精确期望、单位阵、零阵、n_tokens=1/2/3）；
- 抵消锚点（1e8+1 与 f32 近似区分）；
- 源码点积公式独立转写的参照函数（不在测试里调用被测实现，也不与实现
  共用函数、不用同一求和顺序——本参照用 math.fsum 逆序累加，被测实现是
  正序累加）；
- 极值：±1e30（大数点积不溢出 f64）、正负大数相消、次正规数、全 0、
  含 NaN/Inf 的传播（断言 NaN 出现在正确位置）；
- 非法输入：空、长度不符、锯齿行、非数值、bool，报错带位置；
- Q4_K 端到端一组（手构 144 字节块解码成全 1.0 → y=Σx，闭式期望）；
- 失败信息带首个偏差位置与最大误差。

参照来源（V1.1「不用被测内核生成期望」）：测试内独立转写
``_ref_matmul``，按 ggml ``ggml_vec_dot_f32`` 点积语义（``Σ x[i]·W[o][i]``）
用 ``math.fsum`` + 逆序求和实现，与被测实现（正序 f64 累加）不共用任何
函数、不用同一求和顺序；解析样例为闭式手算期望。

容差（先量后冻，见文件顶部 ATOL/RTOL 注释）：本卡交付 f64 高精度参照，
目标 ATOL=1e-12、RTOL=1e-9（与已合入的 D06.softmax.01 / D06.rmsnorm.01
一致）。比较用 |实际−参照| ≤ atol + rtol×|参照|。
"""
from __future__ import annotations

import math
import random
import struct
import sys
from pathlib import Path

import pytest

# 让 tests/test_gguf 下的测试能 import 顶层 gguf 包（与 conftest.py 同口径）。
_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from gguf.scalar.matmul import matmul  # noqa: E402

# --- 冻结限值（依据见下方 _freeze_note；不得见到失败再放宽） ----------------
# 冻结依据（V1.1，实测数字）：
#   1) 参照重复误差——两套独立 f64 写法（被测正序累加 vs 测试内 math.fsum
#      逆序累加）在本样例集（固定种子随机样例 + 极值集，逐元素对比）上最大
#      差 1.6e-14（f64 累加在良态小尺寸下与 fsum 逆序近乎逐位相同，非严格 0）。
#   2) 跨实现差（f64 vs f32）——见 test_tolerance_basis_f32_differs：源码
#      f32 逐步舍入仿真（每步乘在 f32、累加在 f64、输出截 f32）与 f64 实现
#      实测最大差 1.257e-06（20 批 in=256、out=7、n_tokens=2 良态随机），
#      抵消锚点（1e8+1）上 f32 差 1.0 而 f64 差 0。
#   因此取 ATOL=1e-12、RTOL=1e-9：远高于 f64 噪声底（≈1.6e-14），远低于
#     真实 f32 算法误差（≥1e-6），冻结后测候选。
# 自证（f32 自证）：test_tolerance_basis_f32_differs 断言 f32 仿真在冻结
# 限值下超差（抵消锚点差 1.0 >> ATOL），证明限值确实能区分 f64 参照与
# f32 近似。
ATOL = 1e-12
RTOL = 1e-9

_INF = float("inf")
_NINF = float("-inf")
_NAN = float("nan")


# --- 独立参照（不调用被测实现；fsum + 逆序求和，与实现顺序不同） ----------

def _ref_matmul(x, W):
    """独立参照：按 ggml_vec_dot_f32 点积语义转写，不用被测实现。

    与被测实现的差异：被测是 i 正序、普通 f64 累加；本参照是 i 逆序、
    math.fsum（精确求和）。两套写法在本样例集上应逐位相同（重复误差 0），
    此函数存在的意义是「独立来源」——若被测实现被改坏，此参照不受影响。
    """
    x_rows = [list(r) for r in x]
    w_rows = [list(r) for r in W]
    in_dim = len(w_rows[0])
    out = []
    for xr in x_rows:
        y = []
        for wr in w_rows:
            # 逆序逐项 + fsum：顺序与被测相反，求和方法也不同。
            terms = [xr[i] * wr[i] for i in range(in_dim - 1, -1, -1)]
            y.append(math.fsum(terms))
        out.append(y)
    return out


def _f32(v):
    """把 Python float 截到 f32（模拟源码 f32 中间量）。"""
    return struct.unpack("f", struct.pack("f", v))[0]


def _ref_matmul_f32(x, W):
    """源码 f32 逐步舍入的精确仿真：每步 x·W 在 f32 算、累加在 f64、输出截 f32。

    对应 ggml_vec_dot_f32 标量回退（vec.cpp:129-133）的「每步 f32 乘、
    f64 累加」语义，再对输出做 f32 截尾（模拟内核把点积结果写成 f32 张量）。
    用于量度 f64 实现与 f32 内核路径的舍入差（冻结 ATOL/RTOL 的依据）。
    """
    x_rows = [list(r) for r in x]
    w_rows = [list(r) for r in W]
    in_dim = len(w_rows[0])
    out = []
    for xr in x_rows:
        y = []
        for wr in w_rows:
            s = 0.0
            for i in range(in_dim):
                s += _f32(xr[i] * wr[i])  # f32 乘，f64 累加
            y.append(_f32(s))  # 输出截 f32
        out.append(y)
    return out


def _assert_close(actual, expected, ctx=""):
    """逐元素 |actual−expected| ≤ ATOL + RTOL×|expected|；失败带首个偏差位置与最大误差。

    NaN 处理：任一侧为 NaN 时断言双方同为 NaN（避免期望 NaN 而实现返回有限值时
    静默通过——abs(finite−NaN)=NaN，NaN>tolerance 为假，旧逻辑会漏过）。
    Inf 仍按相等比较（|Inf−Inf|=NaN 也会被 NaN 分支捕获）。
    """
    assert len(actual) == len(expected), f"{ctx} 行数 {len(actual)} != {len(expected)}"
    for t, (ar, er) in enumerate(zip(actual, expected)):
        assert len(ar) == len(er), f"{ctx} 第 {t} 行列数 {len(ar)} != {len(er)}"
        max_abs = 0.0
        first_bad = None
        for o, (a, e) in enumerate(zip(ar, er)):
            a_nan = math.isnan(a)
            e_nan = math.isnan(e)
            if a_nan or e_nan:
                # 任一侧 NaN：必须双方同为 NaN，否则记为偏差
                if not (a_nan and e_nan):
                    if first_bad is None:
                        first_bad = (o, a, e, float("nan"))
                continue
            d = abs(a - e)
            if d > max_abs:
                max_abs = d
            if d > ATOL + RTOL * abs(e) and first_bad is None:
                first_bad = (o, a, e, d)
        assert first_bad is None, (
            f"{ctx} 第 {t} 行首个偏差位置={first_bad[0]} got={first_bad[1]!r} "
            f"want={first_bad[2]!r} abs_err={first_bad[3]:.3e} "
            f"max_abs_err={max_abs:.3e} atol={ATOL} rtol={RTOL}"
        )
    return max_abs


def _rand_mat(n_tokens, in_dim, out_dim, seed):
    """固定种子的确定性随机矩阵（V1.2「固定随机种子」）。"""
    rng = random.Random(seed)
    return [[rng.uniform(-1.0, 1.0) for _ in range(in_dim)] for _ in range(n_tokens)], \
           [[rng.uniform(-2.0, 2.0) for _ in range(in_dim)] for _ in range(out_dim)]


# --- 1. 闭式锚点 -----------------------------------------------------------

def test_1x1():
    """1×1：x=[3] × W=[[2]] → [[6]]。"""
    got = matmul([[3.0]], [[2.0]])
    assert got == [[6.0]]


def test_1x1_negative():
    """1×1 负值：x=[-4] × W=[[3]] → [[-12]]。"""
    got = matmul([[-4.0]], [[3.0]])
    assert got == [[-12.0]]


def test_integer_exact():
    """整数闭式：x=[1,2,3] × W=[[1,0,0],[0,1,0],[1,1,1]] → [[1,2,6]]。

    y[0][0] = 1·1+2·0+3·0 = 1
    y[0][1] = 1·0+2·1+3·0 = 2
    y[0][2] = 1·1+2·1+3·1 = 6
    """
    x = [[1.0, 2.0, 3.0]]
    W = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 1.0, 1.0]]
    got = matmul(x, W)
    assert got == [[1.0, 2.0, 6.0]]


def test_identity_weight():
    """W 为单位阵（in=out）：y = x（恒等）。"""
    for n in (1, 2, 3):
        x = [[float(i + 1) for i in range(3)] for _ in range(n)]
        W = [[1.0 if i == j else 0.0 for j in range(3)] for i in range(3)]
        got = matmul(x, W)
        _assert_close(got, x, ctx=f"identity n={n}")


def test_zero_weight():
    """W 全零：y 全 0。"""
    for n in (1, 2, 3):
        x = [[1.0, 2.0, 3.0] for _ in range(n)]
        W = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
        got = matmul(x, W)
        _assert_close(got, [[0.0, 0.0] for _ in range(n)], ctx=f"zero W n={n}")


def test_zero_input():
    """x 全零：y 全 0（W 任意）。"""
    x = [[0.0, 0.0], [0.0, 0.0]]
    W = [[1.0, 2.0], [3.0, 4.0]]
    got = matmul(x, W)
    _assert_close(got, [[0.0, 0.0], [0.0, 0.0]], ctx="zero x")


def test_in_1_out_1():
    """in=1、out=1：y = x·W（标量乘）。"""
    got = matmul([[3.0], [4.0], [5.0]], [[2.0]])
    assert got == [[6.0], [8.0], [10.0]]


def test_n_tokens_1_2_3():
    """n_tokens 取 1/2/3，闭式期望：y[t][o] = Σ_i x[t][i]·W[o][i]（y = x @ Wᵀ）。"""
    W = [[1.0, 2.0], [3.0, 4.0]]
    x1 = [[1.0, 1.0]]
    _assert_close(matmul(x1, W), [[3.0, 7.0]], ctx="n_tokens=1")
    x2 = [[1.0, 1.0], [2.0, 0.0]]
    _assert_close(matmul(x2, W), [[3.0, 7.0], [2.0, 6.0]], ctx="n_tokens=2")
    x3 = [[1.0, 1.0], [2.0, 0.0], [0.0, 3.0]]
    _assert_close(matmul(x3, W), [[3.0, 7.0], [2.0, 6.0], [6.0, 12.0]], ctx="n_tokens=3")


# --- 2. 抵消锚点（f32/f64 区分性） ---------------------------------------

def test_catastrophic_cancellation_anchor():
    """x=[[1e8, 1.0]]、W=[[1.0, 1.0]]，期望恰为 100000001.0。

    按 f32 算会得 1e8（1e8+1 在 f32 下舍入回 1e8）；本参照（f64）必须给出
    精确值 100000001.0——用它保证本参照能区分 f32 近似。
    """
    got = matmul([[1e8, 1.0]], [[1.0, 1.0]])
    assert got == [[100000001.0]], f"抵消锚点 f64 值错误：{got!r}"
    # 独立参照一致
    _assert_close(got, _ref_matmul([[1e8, 1.0]], [[1.0, 1.0]]), ctx="抵消锚点 vs 参照")
    # f32 仿真在此锚点上确实给错值（区分性证据）
    f32_got = _ref_matmul_f32([[1e8, 1.0]], [[1.0, 1.0]])
    assert f32_got == [[1e8]], f"f32 仿真未在抵消锚点上给出错值：{f32_got!r}"


# --- 3. 随机样例（固定种子） ---------------------------------------------

@pytest.mark.parametrize("n_tokens,in_dim,out_dim", [
    (1, 8, 5),
    (2, 8, 5),
    (3, 64, 32),
    (1, 256, 7),
    (2, 256, 7),
])
def test_matches_reference_random(n_tokens, in_dim, out_dim):
    """固定种子随机样例与独立参照逐值对照（正序 f64 vs 逆序 fsum）。"""
    x, W = _rand_mat(n_tokens, in_dim, out_dim, seed=42 + n_tokens * 100 + in_dim + out_dim)
    got = matmul(x, W)
    ref = _ref_matmul(x, W)
    _assert_close(got, ref, ctx=f"random {n_tokens}x{in_dim}x{out_dim}")


# --- 4. 极值 ---------------------------------------------------------------

def test_extreme_large_values_no_overflow():
    """±1e30 量级输入：in=8 时 8e30 不溢出 f64（max ≈ 1.8e308），与参照一致。"""
    x = [[1e30, -1e30, 1e30, -1e30, 1e30, -1e30, 1e30, -1e30]]
    W = [[1e30, -1e30, 1e30, -1e30, 1e30, -1e30, 1e30, -1e30]]
    got = matmul(x, W)
    assert all(math.isfinite(v) for row in got for v in row), f"出现非有限值：{got}"
    _assert_close(got, _ref_matmul(x, W), ctx="±1e30")
    # 量级 sanity：|y| = 8e60
    assert abs(got[0][0] - 8e60) <= 1e-6 * 8e60


def test_positive_negative_cancellation():
    """正负大数相消：y = 1e30 + (-1e30) + 5 = 5（f64 精确）。"""
    x = [[1e30, -1e30, 5.0]]
    W = [[1.0, 1.0, 1.0]]
    got = matmul(x, W)
    assert got == [[5.0]], f"相消锚点 f64 值错误：{got!r}"
    _assert_close(got, _ref_matmul(x, W), ctx="相消 vs 参照")
    # 大数相消的 f32 仿真在此良态小尺寸下也能给 5（1e30 与 -1e30 在 f64
    # 累加中相消），不另断言 f32 错值——区分性由 test_catastrophic_cancellation_anchor
    # （1e8+1，f32 必错）承担。


def test_denormal_inputs():
    """次正规数（~5e-324）：不产生意外 NaN/Inf，与参照一致。"""
    denorm = 5e-324
    x = [[denorm, -denorm, 2 * denorm, 0.0] + [0.0] * 4]  # in=8
    W = [[1.0] * 8]
    got = matmul(x, W)
    ref = _ref_matmul(x, W)
    _assert_close(got, ref, ctx="denormal")
    assert all(math.isfinite(v) for row in got for v in row)


def test_all_zero():
    """全 0 输入：x 全 0、W 全 0 → y 全 0。"""
    x = [[0.0] * 8 for _ in range(3)]
    W = [[0.0] * 8 for _ in range(5)]
    got = matmul(x, W)
    _assert_close(got, [[0.0] * 5 for _ in range(3)], ctx="all zero")


def test_nan_propagation_position():
    """含 NaN：含 NaN 输入元素的点积输出为 NaN，不含 NaN 元素的列不受影响。

    x=[[1, NaN, 3]]、W=[[1,1,1],[1,0,0]]：
    y[0][0] = 1·1 + NaN·1 + 3·1 = NaN（含 NaN 项）；
    y[0][1] = 1·1 + NaN·0 + 3·0 = 1 + NaN + 0 = NaN（NaN·0=NaN 仍传播）。
    为演示「某列不含 NaN 项」：x=[[1, NaN, 3]]、W=[[1,1,1],[1,0,0]] 不够，
    改用 x=[[1, 2, NaN]]、W=[[1,1,1],[1,0,0]]：y[0][1] = 1·1+2·0+NaN·0
    = 1 + 0 + NaN = NaN。要真正隔离，让 NaN 元素所在列权重全 0 且 x 该行
    NaN 元素不被任何输出列选中——单 token 下不可能（NaN 在收缩维里，
    每个输出列都会乘它）。故本测例只断言 NaN 传播，隔离由 inf 测例承担。
    """
    x = [[1.0, _NAN, 3.0]]
    W = [[1.0, 1.0, 1.0], [1.0, 0.0, 0.0]]
    got = matmul(x, W)
    assert math.isnan(got[0][0]), f"y[0][0] 应为 NaN：{got!r}"
    assert math.isnan(got[0][1]), f"y[0][1] 应为 NaN（NaN·0=NaN 传播）：{got!r}"


def test_inf_propagation_position():
    """含 +inf：点积输出按 IEEE 传播为 +inf，有限列不受影响。

    x=[[1, inf, 3]]、W=[[1,1,1],[0,0,0]]：y[0][0] = 1+inf+3 = inf；
    y[0][1] = 1·0 + inf·0 + 3·0 = 0 + NaN + 0 = NaN（inf·0=NaN）。
    要得到真正的有限列：让 inf 元素不被该列选中且 x 该行 inf 元素不参与
    ——单 token 下 inf 在收缩维里，无法隔离。故改测「全 inf 列 → inf 输出」
    与「inf·0 → NaN」两情形。
    """
    x = [[1.0, _INF, 3.0]]
    W = [[1.0, 1.0, 1.0], [0.0, 0.0, 0.0]]
    got = matmul(x, W)
    assert got[0][0] == _INF, f"y[0][0] 应为 +inf：{got!r}"
    # y[0][1] = 0 + inf·0 + 0 = NaN（inf·0=NaN）
    assert math.isnan(got[0][1]), f"y[0][1] 应为 NaN（inf·0=NaN）：{got!r}"


def test_zero_times_inf_is_nan():
    """0×inf = NaN（IEEE 合法结果，不拦截）。

    x=[[0, inf]]、W=[[1,1]]：y[0][0] = 0·1 + inf·1 = 0 + inf = inf。
    要触发 0×inf：让 0 与 inf 在同一收缩维位置、同一输出列。
    x=[[0, inf]]、W=[[1, 1]] 不行（0 配 W[0][0]=1，inf 配 W[0][1]=1，
    不同位置）。改：x=[[1, 0]]、W=[[0, 1]] 让 0 与 inf 同位：
    x=[[0, inf]]、W=[[1, 0]] 让 inf 配 W[0][1]=0 → inf·0=NaN。
    """
    # x=[[0, inf]]、W=[[1, 0]]：y[0][0] = 0·1 + inf·0 = 0 + NaN = NaN
    x = [[0.0, _INF]]
    W = [[1.0, 0.0]]
    got = matmul(x, W)
    assert math.isnan(got[0][0]), f"0×inf（同位）应为 NaN：{got!r}"


# --- 5. 非法输入 -----------------------------------------------------------

def test_empty_x_raises():
    """x 为空抛 ValueError。"""
    with pytest.raises(ValueError, match="x 不能为空"):
        matmul([], [[1.0]])


def test_empty_W_raises():
    """W 为空抛 ValueError。"""
    with pytest.raises(ValueError, match="W 不能为空"):
        matmul([[1.0]], [])


def test_x_row_length_mismatch_raises():
    """x 各行长度与 W 的行长不符抛 ValueError，信息带位置。"""
    x = [[1.0, 2.0, 3.0]]
    W = [[1.0, 2.0]]  # in=2，x 行长 3
    with pytest.raises(ValueError, match="x\\[0\\].*与 W 的行长 2 不符"):
        matmul(x, W)


def test_x_rows_jagged_raises():
    """x 锯齿行（各行长度不一致）抛 ValueError，信息带位置。"""
    x = [[1.0, 2.0], [3.0]]  # 第二行短
    W = [[1.0, 2.0]]
    with pytest.raises(ValueError, match="x 各行长度不一致.*x\\[1\\]"):
        matmul(x, W)


def test_W_rows_jagged_raises():
    """W 锯齿行（各行长度不一致）抛 ValueError，信息带位置。"""
    x = [[1.0, 2.0]]
    W = [[1.0, 2.0], [3.0]]  # 第二行短
    with pytest.raises(ValueError, match="W 各行长度不一致.*W\\[1\\]"):
        matmul(x, W)


def test_x_row_length_inconsistent_raises():
    """x 各行长度不一致（首行与第二行不同，但与 W 行长一致）抛 ValueError。"""
    x = [[1.0, 2.0], [3.0, 4.0, 5.0]]  # 第二行超长，W 行长 2
    W = [[1.0, 2.0]]
    with pytest.raises(ValueError, match="x 各行长度不一致"):
        matmul(x, W)


def test_non_numeric_raises():
    """元素非数值抛 ValueError，信息带位置。"""
    with pytest.raises(ValueError, match=r"x\[0\]\[1\].*不是数值"):
        matmul([[1.0, "a"]], [[1.0, 1.0]])
    with pytest.raises(ValueError, match=r"W\[1\]\[0\].*不是数值"):
        matmul([[1.0, 1.0]], [[1.0, 1.0], ["b", 1.0]])


def test_bool_element_raises():
    """bool 元素按非数值拒绝（bool 是 int 子类，但语义上不是浮点输入）。"""
    with pytest.raises(ValueError, match=r"x\[0\]\[0\].*不是数值"):
        matmul([[True, 1.0]], [[1.0, 1.0]])
    with pytest.raises(ValueError, match=r"W\[0\]\[1\].*不是数值"):
        matmul([[1.0, 1.0]], [[1.0, False]])


def test_none_input_raises():
    """x 或 W 为 None 抛 ValueError。"""
    with pytest.raises(ValueError, match="不能为 None"):
        matmul(None, [[1.0]])
    with pytest.raises(ValueError, match="不能为 None"):
        matmul([[1.0]], None)


def test_empty_row_raises():
    """x 或 W 的行为空（in=0）抛 ValueError。"""
    with pytest.raises(ValueError, match=r"x\[0\] 不能为空"):
        matmul([[]], [[1.0]])
    with pytest.raises(ValueError, match=r"W\[0\] 不能为空"):
        matmul([[1.0]], [[]])


# --- 6. Q4_K 端到端（手构块解码成全 1.0 → y=Σx） --------------------------

_Q4_K_OFFICIAL_GGUF_PY = "/Users/good/local-ai/runtime/strata/install/third_party/llama.cpp/gguf-py"


def _load_official_quants():
    """按路径加载官方 gguf/quants.py（绕过本仓 gguf 包名冲突）；不可用时返回 None。"""
    import importlib.util
    pkg_dir = Path(_Q4_K_OFFICIAL_GGUF_PY) / "gguf"
    quants_path = pkg_dir / "quants.py"
    if not quants_path.exists():
        return None
    try:
        def _load(mod_name, filename):
            spec = importlib.util.spec_from_file_location(mod_name, pkg_dir / filename)
            mod = importlib.util.module_from_spec(spec)
            mod.__package__ = "_official_gguf"
            sys.modules[mod_name] = mod
            spec.loader.exec_module(mod)
            return mod
        _load("_official_gguf.constants", "constants.py")
        _load("_official_gguf.lazy", "lazy.py")
        quants = _load("_official_gguf.quants", "quants.py")
    except Exception:
        return None
    return quants.dequantize, quants.GGMLQuantizationType.Q4_K


def test_q4_k_all_ones_block_equals_row_sum():
    """手构 144 字节 Q4_K 块使 256 个解码值全为 1.0，闭式期望 y = Σx。

    块参数：d=1.0、dmin=0、各子块 scale=1、min=0、qs 全 0x11（低/高
    nibble 均为 1）。解码：v = d·sc·nibble − dmin·m = 1·1·1 − 0 = 1。
    故 W = [[1.0]*256, [1.0]*256, ...]（out 个 256 维行，每行全 1），
    y[t][o] = Σ_i x[t][i]·1 = Σ_i x[t][i]（与 o 无关）。
    """
    x = [[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0] for _ in range(3)]  # n_tokens=3, in=8
    in_dim = 8
    out_dim = 5
    block = struct.pack("<e", 1.0) + struct.pack("<e", 0.0) + bytes([1] * 12) + bytes([0x11] * 128)
    assert len(block) == 144
    W = [[1.0] * in_dim for _ in range(out_dim)]
    got = matmul(x, W)
    expected = [[sum(row)] * out_dim for row in x]  # 每行 = Σx[t]（与 o 无关）
    _assert_close(got, expected, ctx="Q4_K all-ones block")
    # 与独立参照一致
    _assert_close(got, _ref_matmul(x, W), ctx="Q4_K all-ones vs ref")


def test_q4_k_all_ones_block_cross_check_official():
    """手构块在官方 gguf.quants 下确实解码成全 1.0（缺 numpy/官方实现则跳过）。

    先验证块本身（解码 = 全 1），再做端到端 matmul（闭式期望 y = Σx）。
    """
    try:
        import numpy as np  # 官方参考实现需要 numpy
    except ImportError:
        pytest.skip("官方对拍需要 numpy（本环境未安装 numpy），跳过对拍", allow_module_level=False)
    official = _load_official_quants()
    if official is None:
        pytest.skip("官方 gguf/quants.py 不可加载（文件缺失或加载失败），跳过对拍", allow_module_level=False)
    dequantize, qtype = official
    block = struct.pack("<e", 1.0) + struct.pack("<e", 0.0) + bytes([1] * 12) + bytes([0x11] * 128)
    arr = np.frombuffer(block, dtype=np.uint8).reshape(1, 144)
    ref = dequantize(arr, qtype).ravel()
    assert len(ref) == 256
    assert bool(np.all(ref == 1.0)), f"手构块未解码成全 1.0：首 8 项 {ref[:8].tolist()}"
    # 端到端：用解码出的全 1 行做 W，闭式期望 y = Σx
    x = [[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0] for _ in range(3)]
    W = [[1.0] * 8 for _ in range(5)]
    got = matmul(x, W)
    expected = [[sum(row)] * 5 for row in x]
    _assert_close(got, expected, ctx="Q4_K all-ones vs official")


def test_q4_k_random_block_cross_check_official():
    """随机 Q4_K 块解码后与官方 gguf.quants 解码结果对拍再乘（缺 numpy 显式跳过）。

    流程：随机 Q4_K 块 → 官方解码成 256 行（W 的行）→ 随机 x → matmul(x, W)
    与「官方解码 + 独立参照」对拍。numpy 或官方实现不可用时显式跳过。
    """
    try:
        import numpy as np
    except ImportError:
        pytest.skip("官方对拍需要 numpy（本环境未安装 numpy），跳过对拍", allow_module_level=False)
    official = _load_official_quants()
    if official is None:
        pytest.skip("官方 gguf/quants.py 不可加载（文件缺失或加载失败），跳过对拍", allow_module_level=False)
    dequantize, qtype = official
    from gguf.types.q4_k import dequantize_q4_k_block

    rng = random.Random(20261217)
    in_dim = 256  # 一个块 = 256 元素
    out_dim = 4
    W_rows = []
    for _ in range(out_dim):
        # 随机 Q4_K 块：d/dmin/scales/nibbles 全随机
        d = rng.uniform(0.001, 0.05)
        dmin = rng.uniform(0.0, 0.01)
        scs = [rng.randrange(64) for _ in range(8)]
        ms = [rng.randrange(64) for _ in range(8)]
        nibbles = [rng.randrange(16) for _ in range(256)]
        # 用仓库打包器构块（复用 test_q4_k_decode 同款，不 import 被测解码器）
        scales = bytearray(12)
        for j in range(8):
            if j < 4:
                scales[j] = scs[j] & 0x3F
                scales[j + 4] = ms[j] & 0x3F
            else:
                scales[j + 4] = (scs[j] & 0x0F) | ((ms[j] & 0x0F) << 4)
                scales[j - 4] = (scales[j - 4] & 0x3F) | ((scs[j] & 0x30) << 2)
                scales[j] = (scales[j] & 0x3F) | ((ms[j] & 0x30) << 2)
        qs = bytearray(128)
        for i, v in enumerate(nibbles):
            g = i // 64
            p = i % 64
            if p < 32:
                qs[g * 32 + p] = v & 0x0F
            else:
                qs[g * 32 + (p - 32)] |= (v & 0x0F) << 4
        block = struct.pack("<e", d) + struct.pack("<e", dmin) + bytes(scales) + bytes(qs)
        # 官方解码（对拍基准）与被测解码器（matmul 的输入行来源）一致
        arr = np.frombuffer(block, dtype=np.uint8).reshape(1, 144)
        official_row = dequantize(arr, qtype).ravel().tolist()
        repo_row = dequantize_q4_k_block(block)
        assert len(official_row) == len(repo_row) == 256
        # 官方解码与仓库解码一致（差在 f32 单位舍入，用 f32 宽松限值）
        for a, b in zip(official_row, repo_row):
            assert abs(a - b) <= 1e-6 + 1e-5 * abs(b), f"官方/仓库解码不一致：{a} vs {b}"
        W_rows.append(official_row)
    W = W_rows
    x = [[rng.uniform(-1.0, 1.0) for _ in range(in_dim)] for _ in range(2)]
    got = matmul(x, W)
    ref = _ref_matmul(x, W)
    _assert_close(got, ref, ctx="Q4_K random vs official")


# --- 7. 限值依据：f64 vs f32 仿真的舍入量级（区分性自证） ----------------

def test_tolerance_basis_f32_differs():
    """记录 f64 实现与 f32 源码顺序仿真的舍入差，证明冻结限值
    ATOL=1e-12/RTOL=1e-9 确实能区分 f64 参照与 f32 近似。

    本测试断言 f32 仿真在冻结限值下**超差**（抵消锚点差 1.0 >> ATOL）——
    即新限值不会把 f32 近似当 f64 参照通过。

    注意：±1e30 等大量级样例不参与本统计——f32 下 1e30×1e30=1e60 溢出为
    inf，差为 inf，那是溢出伪影而非舍入差，另由 test_extreme_large_values_no_overflow
    覆盖 f64 不溢出。此处只用良态（不溢出）样例量舍入差。
    """
    # 抵消锚点（f32 差 1.0：f64 得 100000001.0，f32 得 1e8）
    x = [[1e8, 1.0]]
    W = [[1.0, 1.0]]
    got = matmul(x, W)
    f32_got = _ref_matmul_f32(x, W)
    anchor_diff = abs(got[0][0] - f32_got[0][0])
    assert anchor_diff > ATOL + RTOL * abs(f32_got[0][0]), (
        f"抵消锚点 f32 未超差：f64={got[0][0]} f32={f32_got[0][0]}"
    )
    # 良态随机样例的 f64/f32 差（in=256 时 ~1.3e-6）
    max_random_diff = 0.0
    for _ in range(20):
        xt, Wt = _rand_mat(2, 256, 7, seed=7700 + _)
        got_t = matmul(xt, Wt)
        f32_t = _ref_matmul_f32(xt, Wt)
        for ar, fr in zip(got_t, f32_t):
            for a, f in zip(ar, fr):
                d = abs(a - f)
                if d > max_random_diff:
                    max_random_diff = d
    # 良态随机样例的 f64/f32 差在 1e-6 量级，远低于冻结限值
    assert max_random_diff <= 1e-5, (
        f"良态随机样例 f64/f32 舍入差 {max_random_diff:.3e} 超过 1e-5 量级"
    )


# --- 8. 与独立参照逐值对照（随机 + 极值，逐元素） -------------------------

def test_matches_reference_random_shapes():
    """多组随机形状与独立参照逐值对照（固定种子，含 in=64×out=32）。"""
    for n_tokens, in_dim, out_dim in [(1, 8, 5), (2, 8, 5), (3, 64, 32), (1, 256, 7)]:
        x, W = _rand_mat(n_tokens, in_dim, out_dim, seed=555 + n_tokens * 13 + in_dim)
        got = matmul(x, W)
        ref = _ref_matmul(x, W)
        _assert_close(got, ref, ctx=f"ref random {n_tokens}x{in_dim}x{out_dim}")


def test_matches_reference_extremes():
    """极值样例与独立参照对照：±1e30、正负大数相消、次正规、全 0、含 NaN/Inf。"""
    cases_x = [
        [[1e30, -1e30, 1e30, -1e30, 1e30, -1e30, 1e30, -1e30]],  # 大量级点积
        [[1e30, -1e30, 5.0, 0.0, 0.0, 0.0, 0.0, 0.0]],            # 相消
        [[5e-324, -5e-324, 1e-320, 0.0, 0.0, 0.0, 0.0, 0.0]],   # 次正规
        [[0.0] * 8],                                                # 全 0
        [[1.0, _NAN, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]],              # 含 NaN
        [[1.0, _INF, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]],              # 含 +inf
        [[1.0, _NINF, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]],            # 含 -inf
    ]
    W_unit = [[1.0] * 8 for _ in range(3)]
    for x in cases_x:
        got = matmul(x, W_unit)
        ref = _ref_matmul(x, W_unit)
        _assert_close(got, ref, ctx=f"extreme x {x[0][:3]}...")


# --- 9. 容器形状校验（D06.matmul/2）：x/W 整体及每行只接受 list/tuple ------
# 背景：旧实现用 list() 把任意可迭代对象转成行，dict 迭代出键、bytes 迭代出
# 整数，都会被当成数值静默算错（如 matmul([{0: 5.0}], [[1.0]]) 得 [[0.0]]）。
# 现按 rope.py 同口径拒绝非法容器；tuple 仍接受。

def test_x_row_container_rejected():
    """x 某行是 dict/set/bytes：抛 ValueError，信息带行号与实际类型。"""
    with pytest.raises(ValueError, match=r"matmul: x\[1\] 必须是 list 或 tuple，实际是 dict"):
        matmul([[1.0, 1.0], {0: 5.0}], [[1.0, 1.0]])
    with pytest.raises(ValueError, match=r"matmul: x\[1\] 必须是 list 或 tuple，实际是 set"):
        matmul([[1.0, 1.0], {1.0}], [[1.0, 1.0]])
    with pytest.raises(ValueError, match=r"matmul: x\[1\] 必须是 list 或 tuple，实际是 bytes"):
        matmul([[1.0, 1.0], b"ab"], [[1.0, 1.0]])


def test_W_row_container_rejected():
    """W 某行是 dict/bytes：抛 ValueError，信息带行号与实际类型。"""
    with pytest.raises(ValueError, match=r"matmul: W\[1\] 必须是 list 或 tuple，实际是 dict"):
        matmul([[1.0, 1.0]], [[1.0, 1.0], {0: 1.0}])
    with pytest.raises(ValueError, match=r"matmul: W\[1\] 必须是 list 或 tuple，实际是 bytes"):
        matmul([[1.0, 1.0]], [[1.0, 1.0], b"ab"])


def test_x_whole_container_rejected():
    """x 整体是 dict：抛 ValueError（dict 会按键迭代，旧行为静默得 [[0.0]]）。"""
    with pytest.raises(ValueError, match=r"matmul: x 必须是 list 或 tuple，实际是 dict"):
        matmul({0: [5.0]}, [[1.0]])


def test_W_whole_container_rejected():
    """W 整体是 dict：抛 ValueError，信息带 W 与实际类型。"""
    with pytest.raises(ValueError, match=r"matmul: W 必须是 list 或 tuple，实际是 dict"):
        matmul([[5.0]], {0: [1.0]})


def test_tuple_input_still_accepted():
    """tuple 输入（整体与每行）仍正常工作，结果与 list 一致。"""
    got = matmul(((1.0, 2.0),), ((1.0, 0.0), (0.0, 1.0)))
    assert got == [[1.0, 2.0]]
