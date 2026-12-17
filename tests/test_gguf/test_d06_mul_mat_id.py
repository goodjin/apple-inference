"""D06.mul_mat_id.01 — MUL_MAT_ID（MoE 专家分散矩阵乘）参照的专属单测。

覆盖 D06.mul_mat_id.01 任务书的接口与行为细则。期望独立性：所有锚点的
期望值都是手算逐字写死或由权重形态（单位阵、倍数阵、置换阵）性质直读，
**不调用 mul_mat_id、也不调用 matmul 生成期望**；``gguf.scalar.matmul``
只出现在最后的交叉对拍里作次级检查（不能替代独立锚点）。第二参照
``_ref_mul_mat_id`` 在测试内独立转写，用逆序累加，与被测实现（复用
matmul 的正序 f64 累加）不共用函数、不用同一求和顺序。

容差：交叉对拍用 ATOL=1e-12、RTOL=1e-9（与已合入的 D06.matmul.01
一致）；手算/结构锚点全为 f64 可精确表示的值，用精确相等。
"""
from __future__ import annotations

import math
import random
import sys
from pathlib import Path

import pytest

# 让 tests/test_gguf 下的测试能 import 顶层 gguf 包（与 conftest.py 同口径）。
_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from gguf.scalar.matmul import matmul  # noqa: E402
from gguf.scalar.mul_mat_id import mul_mat_id  # noqa: E402

ATOL = 1e-12
RTOL = 1e-9

_INF = float("inf")
_NAN = float("nan")


def _close(actual, expected) -> bool:
    """|实际−期望| ≤ atol + rtol·|期望|，且长度一致。"""
    if len(actual) != len(expected):
        return False
    return all(
        abs(a - e) <= ATOL + RTOL * abs(e) for a, e in zip(actual, expected)
    )


def _ref_mul_mat_id(x, w, ids):
    """独立参照（仅用于有限值的交叉对拍）：逆序累加，与被测实现不同序。

    与被测实现不共用任何函数；被测实现复用 matmul（i 从 0 到 in-1 正序
    f64 累加），这里 i 从 in-1 到 0 逆序累加。
    """
    out = []
    for t, x_row in enumerate(x):
        rows = []
        for eid in ids[t]:
            w_mat = w[eid]
            rows.append(
                [
                    _ref_dot(x_row, w_row)
                    for w_row in w_mat
                ]
            )
        out.append(rows)
    return out


def _ref_dot(x_row, w_row):
    s = 0.0
    for i in reversed(range(len(x_row))):
        s += x_row[i] * w_row[i]
    return s


# --- 1. 手算锚点（期望逐字写死） ---------------------------------------------


def test_hand_anchor_small_case():
    """拦：取错专家、w 行/列转置混淆、按专家号分组而不是按 token、输出形状错。"""
    x = [
        [1.0, 2.0, 3.0],
        [0.0, 1.0, 2.0],
    ]
    w = [
        [[1.0, 0.0, 1.0], [2.0, 1.0, 0.0]],  # 专家 0（out=2, in=3）
        [[0.0, 1.0, 1.0], [1.0, 1.0, 0.0]],  # 专家 1
        [[1.0, 1.0, 0.0], [0.0, 0.0, 1.0]],  # 专家 2
        [[1.0, 0.0, 0.0], [1.0, 1.0, 1.0]],  # 专家 3
    ]
    ids = [
        [1, 3],
        [0, 2],
    ]
    # 逐字手算 y[t][k][o] = Σ_i x[t][i]·w[ids[t][k]][o][i]：
    #   t0k0 专家1: o0 = 1·0+2·1+3·1 = 5；o1 = 1·1+2·1+3·0 = 3
    #   t0k1 专家3: o0 = 1·1+2·0+3·0 = 1；o1 = 1·1+2·1+3·1 = 6
    #   t1k0 专家0: o0 = 0·1+1·0+2·1 = 2；o1 = 0·2+1·1+2·0 = 1
    #   t1k1 专家2: o0 = 0·1+1·1+2·0 = 1；o1 = 0·0+1·0+2·1 = 2
    expected = [
        [[5.0, 3.0], [1.0, 6.0]],
        [[2.0, 1.0], [1.0, 2.0]],
    ]
    assert mul_mat_id(x, w, ids) == expected


def test_hand_anchor_binary_exact_fractional():
    """拦：把 int 输入当窄精度截断、乘加算错（0.5/0.25 在 f64 下精确）。"""
    x = [[0.5, 0.25]]
    w = [[[1.0, 2.0], [4.0, 8.0]]]  # 单专家，out=2, in=2
    ids = [[0, 0]]  # 重复 id：两行都必须出现
    #   t0k0 专家0: o0 = 0.5·1 + 0.25·2 = 1.0；o1 = 0.5·4 + 0.25·8 = 4.0
    #   t0k1 专家0: 同上（重复 id → 重复行）
    assert mul_mat_id(x, w, ids) == [[[1.0, 4.0], [1.0, 4.0]]]


# --- 2. 结构性锚点（期望由权重形态直读） -------------------------------------


def _scaled_identity_weights(n_expert, dim):
    """第 e 个专家是 (e+1) 倍单位阵：输出行 = (ids+1)·x，可直接读出。"""
    return [
        [
            [(e + 1) * (1.0 if o == i else 0.0) for i in range(dim)]
            for o in range(dim)
        ]
        for e in range(n_expert)
    ]


def test_structural_scaled_identity_n_used_1():
    """拦：忽略 ids、永远用专家 0（这里 ids[0][0]=1，输出必须是 2x）。"""
    x = [[1.0, 2.0, 3.0]]
    w = _scaled_identity_weights(4, 3)
    assert mul_mat_id(x, w, [[1]]) == [[[2.0, 4.0, 6.0]]]


def test_structural_scaled_identity_n_used_equals_n_expert():
    """拦：把 ids 排序（这里给逆序 ids）或按专家号重排输出行。"""
    x = [[1.0, 2.0, 3.0]]
    w = _scaled_identity_weights(4, 3)
    ids = [[3, 2, 1, 0]]  # n_used = n_expert，故意逆序
    expected = [
        [[4.0, 8.0, 12.0], [3.0, 6.0, 9.0], [2.0, 4.0, 6.0], [1.0, 2.0, 3.0]]
    ]
    assert mul_mat_id(x, w, ids) == expected


def test_structural_scaled_identity_n_used_gt_n_expert():
    """拦：去重 / set 化 ids（n_used>n_expert 必须靠重复 id 凑出）。"""
    x = [[1.0, 2.0, 3.0]]
    w = _scaled_identity_weights(4, 3)
    ids = [[3, 3, 0, 3, 0]]  # n_used=5 > n_expert=4
    expected = [
        [
            [4.0, 8.0, 12.0],
            [4.0, 8.0, 12.0],
            [1.0, 2.0, 3.0],
            [4.0, 8.0, 12.0],
            [1.0, 2.0, 3.0],
        ]
    ]
    assert mul_mat_id(x, w, ids) == expected


def test_structural_permutation_catches_transpose():
    """拦：把 w 当 [in][out] 用（转置错）——单位阵区分不了转置，用置换阵。"""
    x = [[1.0, 2.0, 3.0]]
    w = [
        [[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]],  # 行循环上移的置换阵
        [[2.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 2.0]],  # 2 倍单位阵
    ]
    ids = [[0, 1]]
    # 专家0: o0 = x[1]=2；o1 = x[2]=3；o2 = x[0]=1（转置会得 [0,2,3]）
    # 专家1: 2x
    assert mul_mat_id(x, w, ids) == [[[2.0, 3.0, 1.0], [2.0, 4.0, 6.0]]]


# --- 3. 顺序与重复 ------------------------------------------------------------


def _one_hot_experts():
    x = [[1.0, 1.0]]
    w = [
        [[1.0, 1.0], [1.0, 1.0]],        # 专家 0：全 1 → 行 [2, 2]
        [[0.0, 0.0], [0.0, 0.0]],        # 专家 1：全 0 → 行 [0, 0]
        [[10.0, 20.0], [30.0, 40.0]],    # 专家 2 → 行 [30, 70]
    ]
    return x, w


def test_id_order_swaps_output_rows():
    """拦：把 ids 排序后再取（[[2,0]] 与 [[0,2]] 的输出必须整行互换）。"""
    x, w = _one_hot_experts()
    y_a = mul_mat_id(x, w, [[2, 0]])
    y_b = mul_mat_id(x, w, [[0, 2]])
    assert y_a == [[[30.0, 70.0], [2.0, 2.0]]]
    assert y_b == [[[2.0, 2.0], [30.0, 70.0]]]


def test_duplicate_ids_duplicate_rows():
    """拦：对 ids 去重（重复 id 必须产出完全相同的两行）。"""
    x, w = _one_hot_experts()
    assert mul_mat_id(x, w, [[2, 2]]) == [[[30.0, 70.0], [30.0, 70.0]]]


# --- 4. 边界 ------------------------------------------------------------------


def test_n_tokens_zero_returns_empty():
    """拦：把 n_tokens=0 当非法输入，或错返回 [[]]（顶层必须是空表）。"""
    w = [[[1.0]]]
    assert mul_mat_id([], w, []) == []


def test_n_tokens_one():
    """拦：按多 token 假设写循环（错用别的 token 的 ids 行）。"""
    x = [[1.0, 1.0]]
    w = [
        [[1.0, 2.0], [3.0, 4.0]],
        [[5.0, 6.0], [7.0, 8.0]],
    ]
    ids = [[0, 1]]
    # t0k0 专家0: [1+2, 3+4] = [3, 7]；t0k1 专家1: [5+6, 7+8] = [11, 15]
    assert mul_mat_id(x, w, ids) == [[[3.0, 7.0], [11.0, 15.0]]]


def test_n_used_zero_returns_empty_rows():
    """拦：把 n_used=0 当错误，或给每个 token 返回 [[]] 而非 []。"""
    x = [[1.0, 2.0], [3.0, 4.0]]
    w = [[[1.0, 1.0]]]
    assert mul_mat_id(x, w, [[], []]) == [[], []]


def test_in_one_out_one():
    """拦：收缩维 in 与输出维 out 混淆（in=1、out=1 的最小形状）。"""
    x = [[2.0], [3.0]]
    w = [[[10.0]], [[20.0]]]
    ids = [[1], [0]]
    # t0 专家1: 2·20 = 40；t1 专家0: 3·10 = 30
    assert mul_mat_id(x, w, ids) == [[[40.0]], [[30.0]]]


def test_out_one_in_two():
    """拦：out=1 时把权重行错当列（转置混淆在非方阵下必现）。"""
    x = [[1.0, 1.0]]
    w = [[[1.0, 2.0]], [[3.0, 4.0]]]
    ids = [[0, 1]]
    # t0k0 专家0: 1+2 = 3；t0k1 专家1: 3+4 = 7
    assert mul_mat_id(x, w, ids) == [[[3.0], [7.0]]]


# --- 5. 非法输入（一律 ValueError 且消息带位置） ------------------------------


def test_id_negative_raises_with_position():
    """拦：负 id 被当成 Python 负索引回绕取末位专家。"""
    w = [[[1.0]], [[2.0]], [[3.0]]]  # n_expert = 3
    with pytest.raises(ValueError, match=r"ids\[0\]\[1\] = -1 越界.*n_expert = 3"):
        mul_mat_id([[1.0]], w, [[0, -1]])


def test_id_at_n_expert_raises():
    """拦：越界判断写成 > 而不是 >=（id = n_expert 必须拒绝）。"""
    w = [[[1.0]], [[2.0]], [[3.0]]]  # n_expert = 3
    with pytest.raises(ValueError, match=r"ids\[0\]\[0\] = 3 越界.*n_expert = 3"):
        mul_mat_id([[1.0]], w, [[3]])


def test_id_float_str_bool_raise_with_position():
    """拦：bool 当 int（bool 是 int 子类）/浮点 id 被静默截断。"""
    w = [[[1.0]], [[2.0]]]
    cases = [
        (1.5, "float"),
        ("1", "str"),
        (True, "bool"),
    ]
    for bad, typ in cases:
        with pytest.raises(ValueError, match=rf"ids\[0\]\[0\].*{typ}"):
            mul_mat_id([[1.0]], w, [[bad]])


def test_inconsistent_id_counts_raise_with_token_index():
    """拦：把各 token 的 id 个数当成一致（漏检 t=1 少一个 id）。"""
    w = [[[1.0]], [[2.0]]]
    with pytest.raises(ValueError, match=r"ids\[1\]"):
        mul_mat_id([[1.0], [1.0]], w, [[0, 1], [0]])


def test_ids_token_count_mismatch_raises():
    """拦：ids 与 x 的 token 数不一致被静默接受（错位截断或越界）。"""
    w = [[[1.0, 1.0]]]
    with pytest.raises(ValueError, match="token 数"):
        mul_mat_id([[1.0, 1.0]], w, [])


def test_malformed_ids_raise():
    """拦：ids 是扁平列表（每个“token”成了 int）或非 list/tuple 容器时被当成合法输入。"""
    w = [[[1.0, 1.0]]]
    with pytest.raises(ValueError, match=r"ids\[0\] 必须是 list 或 tuple"):
        mul_mat_id([[1.0, 1.0]], w, [0])


def test_x_element_str_or_bool_raise_with_position():
    """拦：bool 元素当数值（bool 是 int 子类）/ str 元素静默参与计算。"""
    w = [[[1.0, 1.0]]]
    with pytest.raises(ValueError, match=r"x\[0\]\[1\].*str"):
        mul_mat_id([[1.0, "2"]], w, [[0]])
    with pytest.raises(ValueError, match=r"x\[0\]\[0\].*bool"):
        mul_mat_id([[True, 2.0]], w, [[0]])


def test_w_element_str_or_bool_raise_with_position():
    """拦：专家权重元素非法时被静默跳过（沿用 matmul 的元素校验口径）。"""
    with pytest.raises(ValueError, match=r"w\[0\]\[0\]\[1\].*str"):
        mul_mat_id([[1.0, 2.0]], [[[1.0, "a"]]], [[0]])
    with pytest.raises(ValueError, match=r"w\[0\]\[0\]\[0\].*bool"):
        mul_mat_id([[1.0, 2.0]], [[[True, 1.0]]], [[0]])


# --- 6. NaN/Inf 传播 -----------------------------------------------------------


def test_nan_inf_propagate_by_ieee():
    """拦：把 NaN/Inf 过滤成 0、跳过所在行，或把 0×inf 当 0。"""
    w = [
        [[1.0, _INF], [0.0, 1.0]],
        [[_NAN, 1.0], [2.0, 0.0]],
    ]
    x = [[0.0, 1.0], [1.0, 2.0]]
    ids = [[0, 1], [1, 0]]
    y = mul_mat_id(x, w, ids)
    # t0k0 专家0: o0 = 0·1 + 1·inf = inf；o1 = 0·0 + 1·1 = 1
    assert y[0][0][0] == _INF and y[0][0][1] == 1.0
    # t0k1 专家1: o0 = 0·nan + 1·1 = nan；o1 = 0·2 + 1·0 = 0
    assert math.isnan(y[0][1][0]) and y[0][1][1] == 0.0
    # t1k0 专家1: o0 = 1·nan + 2·1 = nan；o1 = 1·2 + 2·0 = 2
    assert math.isnan(y[1][0][0]) and y[1][0][1] == 2.0
    # t1k1 专家0: o0 = 1·1 + 2·inf = inf；o1 = 1·0 + 2·1 = 2
    assert y[1][1][0] == _INF and y[1][1][1] == 2.0
    # 0×inf 必须 = NaN（不是 0）：x 的 0 位乘到 w 的 inf 位。
    y2 = mul_mat_id([[0.0, 1.0]], [[[_INF, 1.0], [0.0, 1.0]]], [[0]])
    assert math.isnan(y2[0][0][0]) and y2[0][0][1] == 1.0


# --- 7. 与 matmul 的交叉对拍（次级检查，不替代独立锚点） -----------------------


def test_cross_check_with_matmul_and_independent_ref():
    """拦：实现与 matmul 语义漂移、复用 matmul 时取错专家切片。

    次级检查：matmul 是已合入的 MUL_MAT 参照（逐 (t,k) 对照）；
    _ref_mul_mat_id 是求和顺序独立的第二参照（有限值）。
    """
    rng = random.Random(20261217)
    n_tokens, in_dim, out_dim, n_expert, n_used = 3, 5, 4, 6, 3
    x = [
        [rng.uniform(-2.0, 2.0) for _ in range(in_dim)] for _ in range(n_tokens)
    ]
    w = [
        [
            [rng.uniform(-2.0, 2.0) for _ in range(in_dim)]
            for _ in range(out_dim)
        ]
        for _ in range(n_expert)
    ]
    ids = [
        [rng.randrange(n_expert) for _ in range(n_used)] for _ in range(n_tokens)
    ]
    y = mul_mat_id(x, w, ids)
    ref = _ref_mul_mat_id(x, w, ids)
    assert len(y) == n_tokens
    for t in range(n_tokens):
        assert len(y[t]) == n_used
        for k in range(n_used):
            assert len(y[t][k]) == out_dim
            assert _close(y[t][k], matmul([x[t]], w[ids[t][k]])[0])
            assert _close(y[t][k], ref[t][k])


def test_cross_check_min_shapes_with_matmul():
    """拦：in=1、out=1、n_used=1 这类最小形状与 matmul 语义不一致。"""
    rng = random.Random(20260617)
    x = [[rng.uniform(-1.0, 1.0)]]
    w = [[[rng.uniform(-1.0, 1.0)]], [[rng.uniform(-1.0, 1.0)]]]
    ids = [[1, 0]]
    y = mul_mat_id(x, w, ids)
    for k, eid in enumerate(ids[0]):
        assert _close(y[0][k], matmul([x[0]], w[eid])[0])


# --- 8. 容器类型拒绝（D06.mul_mat_id/2 复核追加） ------------------------------


def test_container_row_of_x_rejected():
    """拦：x 的某行是 dict/set/bytes 时被静默当数据行算出错误结果。"""
    w = [[[1.0]]]
    # dict 行：迭代出键（0: 5.0 → 键 0），元素校验拦不住 int 键。
    with pytest.raises(ValueError, match=r"x\[0\] 必须是 list 或 tuple，实际是 dict"):
        mul_mat_id([{0: 5.0}], w, [[0]])
    # set 行：迭代出元素。
    with pytest.raises(ValueError, match=r"x\[0\] 必须是 list 或 tuple，实际是 set"):
        mul_mat_id([{5.0}], w, [[0]])
    # bytes 行：迭代出整数。
    with pytest.raises(ValueError, match=r"x\[0\] 必须是 list 或 tuple，实际是 bytes"):
        mul_mat_id([b"ab"], w, [[0]])


def test_container_in_w_rejected():
    """拦：w 的某个专家或专家的某行是 dict 时被静默当权重用。"""
    with pytest.raises(ValueError, match=r"w\[1\] 必须是 list 或 tuple，实际是 dict"):
        mul_mat_id([[1.0]], [[[1.0]], {0: 1.0}], [[0]])
    with pytest.raises(ValueError, match=r"w\[1\]\[0\] 必须是 list 或 tuple，实际是 dict"):
        mul_mat_id([[1.0]], [[[1.0]], [{0: 1.0}]], [[0]])


def test_container_top_level_rejected():
    """拦：x/w/ids 整体是 dict 时被静默迭代出键当 token/专家用。"""
    with pytest.raises(ValueError, match=r"^mul_mat_id: x 必须是 list 或 tuple，实际是 dict"):
        mul_mat_id({0: [1.0]}, [[[1.0]]], [[0]])
    with pytest.raises(ValueError, match=r"^mul_mat_id: w 必须是 list 或 tuple，实际是 dict"):
        mul_mat_id([[1.0]], {0: [1.0]}, [[0]])
    with pytest.raises(ValueError, match=r"^mul_mat_id: ids 必须是 list 或 tuple，实际是 dict"):
        mul_mat_id([[1.0]], [[[1.0]]], {0: [0]})


def test_tuple_inputs_accepted():
    """拦：容器收严后把 tuple 也误拒（口径是 list/tuple 都接受）。"""
    x = ((1.0, 2.0),)
    w = (((1.0, 2.0),), ((3.0, 4.0),))
    ids = ((1, 0),)
    # t0k0 专家1: 1·3+2·4 = 11；t0k1 专家0: 1·1+2·2 = 5
    assert mul_mat_id(x, w, ids) == [[[11.0], [5.0]]]


def test_n_used_zero_validates_x_str_element():
    """拦：n_used=0 跳过 x 的元素校验（输入合法性不该取决于 n_used）。"""
    with pytest.raises(ValueError, match=r"x\[0\]\[0\].*str"):
        mul_mat_id([["a"]], [[[1.0]]], [[]])


def test_n_used_zero_validates_x_bool_element():
    """拦：n_used=0 时 bool 元素被静默放行（bool 是 int 子类，须显式拒绝）。"""
    with pytest.raises(ValueError, match=r"x\[0\]\[0\].*bool"):
        mul_mat_id([[True]], [[[1.0]]], [[]])
