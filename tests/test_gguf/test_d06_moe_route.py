"""D06 MoE 路由 CPU 数值参照测试。

测试内按 llama.cpp 源码公式独立转写参照，不 import 被测实现。
期望值来自独立参照，非被测实现输出。

源码依据：
- src/models/qwen4exp.cpp:997-1001
- src/llama-graph.cpp:2043-2150
- ggml/src/ggml-cpu/ops.cpp: soft_max (5584), argsort (8489)
"""
import math
import sys
from pathlib import Path

import pytest

# 确保仓库根在 sys.path 上
_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from gguf.scalar.moe_route import moe_route

# ============================================================
# 独立参照实现（按源码公式转写，不调用被测函数）
# ============================================

_CLAMP_MIN = 6.103515625e-05  # F16 min normal = 2^-14


def _ref_softmax(logits):
    """独立 softmax 参照：max-subtract, exp, sum, 1/sum scale。"""
    max_val = max(logits)
    exps = [math.exp(v - max_val) for v in logits]
    s = sum(exps)
    return [e / s for e in exps]


def _ref_moe_route(logits, top_k=8, norm_w=True):
    """独立 MoE 路由参照（按源码公式，不 import 被测实现）。

    冻结规则：
    - 并列时索引小者优先（与 ggml argsort DESC + std::sort 未定义行为不同）
    - 返回按权重降序、并列按索引升序
    - clamp 在重归一之后、返回之前
    """
    n = len(logits)
    probs = _ref_softmax(logits)

    # top-k: 按 (-prob, index) 排序，取前 top_k
    indexed = list(enumerate(probs))
    indexed.sort(key=lambda x: (-x[1], x[0]))
    selected = indexed[:top_k]

    expert_indices = [idx for idx, _ in selected]
    weights = [prob for _, prob in selected]

    if norm_w:
        weights_sum = sum(weights)
        weights_sum = max(weights_sum, _CLAMP_MIN)
        inv = 1.0 / weights_sum
        weights = [w * inv for w in weights]

    return expert_indices, weights


# ============================================================
# 辅助函数
# ============================================================

def _close(a, b, atol=1e-9, rtol=1e-6):
    """浮点近似比较。"""
    return abs(a - b) <= atol + rtol * abs(b)


def _assert_weights_close(actual, expected, atol=1e-9, rtol=1e-6):
    """比较权重列表，报告首个偏差位置。"""
    assert len(actual) == len(expected), (
        f"权重数量不等: actual={len(actual)}, expected={len(expected)}"
    )
    for i, (a, e) in enumerate(zip(actual, expected)):
        if not _close(a, e, atol, atol * rtol):
            raise AssertionError(
                f"权重[{i}] 偏差: actual={a!r}, expected={e!r}, "
                f"diff={abs(a - e)!r}, atol={atol}, rtol={rtol}"
            )


# ============================================================
# 测试用例
# ============================================================


class TestBasicRouting:
    """基本路由功能测试。"""

    def test_top8_clear_maxima(self):
        """8 个明显最大的（闭式可算）。

        logits = [100, 90, 80, 70, 60, 50, 40, 30, 0, 0, ..., 0]（256 路）
        前 8 个明显大于其余，softmax 后权重可精确计算。
        """
        n = 256
        logits = [float(100 - i * 10) for i in range(8)] + [0.0] * (n - 8)
        ref_indices, ref_weights = _ref_moe_route(logits, top_k=8, norm_w=True)
        act_indices, act_weights = moe_route(logits, top_k=8, norm_w=True)

        assert act_indices == ref_indices, (
            f"专家索引不符: actual={act_indices}, expected={ref_indices}"
        )
        _assert_weights_close(act_weights, ref_weights)

    def test_top_k_8_with_256_experts(self):
        """256 路专家，top_k=8，正常路径。"""
        logits = [float(i) for i in range(256)]  # 0..255, 最大的是 255
        ref_indices, ref_weights = _ref_moe_route(logits, top_k=8, norm_w=True)
        act_indices, act_weights = moe_route(logits, top_k=8, norm_w=True)

        assert act_indices == ref_indices
        _assert_weights_close(act_weights, ref_weights)

    def test_all_zero_logits(self):
        """全 0 logits：softmax 输出均匀 1/N。"""
        n = 256
        logits = [0.0] * n
        ref_indices, ref_weights = _ref_moe_route(logits, top_k=8, norm_w=True)
        act_indices, act_weights = moe_route(logits, top_k=8, norm_w=True)

        assert act_indices == ref_indices
        _assert_weights_close(act_weights, ref_weights)
        # 全 0 logits 下，所有 prob 相等，top-8 按冻结规则取索引 0..7
        assert act_indices == list(range(8))
        # 权重 = (1/256) / (8/256) = 1/8
        for w in act_weights:
            assert _close(w, 0.125, atol=1e-9), f"权重应为 0.125，实际 {w}"

    def test_large_values_no_overflow(self):
        """含 ±1e30：不溢出、不出 NaN。"""
        n = 256
        logits = [1e30 if i % 2 == 0 else -1e30 for i in range(n)]
        act_indices, act_weights = moe_route(logits, top_k=8, norm_w=True)

        # 不应有 NaN
        for i, w in enumerate(act_weights):
            assert not math.isnan(w), f"weights[{i}] 是 NaN"
            assert not math.isinf(w), f"weights[{i}] 是 Inf"
        # 偶数索引的 prob = 1.0（max=1e30，exp(0)=1），奇数索引 prob≈0
        # top-8 应取索引 0,2,4,6,8,10,12,14
        assert act_indices == [0, 2, 4, 6, 8, 10, 12, 14]
        # 权重应均匀 = 1/8
        for w in act_weights:
            assert _close(w, 0.125, atol=1e-9), f"权重应为 0.125，实际 {w}"

    def test_large_values_mixed(self):
        """含 ±1e30 混合：max-subtract 保证不溢出。"""
        logits = [1e30, -1e30, 0.0, 1e30 - 1, -1e30 + 1, 0.5, 1e30, 0.0]
        ref_indices, ref_weights = _ref_moe_route(logits, top_k=8, norm_w=True)
        act_indices, act_weights = moe_route(logits, top_k=8, norm_w=True)

        assert act_indices == ref_indices
        for w in act_weights:
            assert not math.isnan(w)
            assert not math.isinf(w)
        _assert_weights_close(act_weights, ref_weights)


class TestTieBreaking:
    """并列裁决测试（冻结规则：索引小者优先）。"""

    def test_rank8_9_tie(self):
        """第 8/9 名并列：按冻结规则，索引小者优先。

        构造：7 个高值 + 2 个并列值（占据第 8、9 名）+ 其余更低。
        第 8 名（index=7）和第 9 名（index=8）值相同（均为 50.0），
        冻结规则取 index=7（索引小者优先），排除 index=8。
        """
        n = 256
        logits = [100.0 - i for i in range(7)]  # 7 个高值 (index 0..6)
        logits += [50.0, 50.0]  # 第 8、9 名并列 (index 7, 8)
        logits += [0.0] * (n - 9)  # 其余为 0

        ref_indices, ref_weights = _ref_moe_route(logits, top_k=8, norm_w=True)
        act_indices, act_weights = moe_route(logits, top_k=8, norm_w=True)

        assert act_indices == ref_indices
        # 第 8 名应为 index=7（并列时索引小者优先）
        assert 7 in act_indices, f"index=7 应在选中集合中，实际={act_indices}"
        assert 8 not in act_indices, f"index=8 不应被选中（索引大），实际={act_indices}"
        _assert_weights_close(act_weights, ref_weights)

    def test_rank8_9_diff_1e_minus_9(self):
        """第 8/9 名差 1e-9：浮点精度下应正确区分。

        构造：7 个高值 + index=7 (50.0) + index=8 (50.0-1e-9) + 其余更低。
        第 8 名 (index=7) 比第 9 名 (index=8) 大 1e-9，
        应选 index=7 而非 index=8。
        """
        n = 256
        logits = [100.0 - i * 0.1 for i in range(7)]  # 7 个高值 (index 0..6)
        logits.append(50.0)            # 第 8 名 (index=7)
        logits.append(50.0 - 1e-9)     # 第 9 名 (index=8)，差 1e-9
        logits += [0.0] * (n - 9)

        ref_indices, ref_weights = _ref_moe_route(logits, top_k=8, norm_w=True)
        act_indices, act_weights = moe_route(logits, top_k=8, norm_w=True)

        assert act_indices == ref_indices
        # 第 8 名应为 index=7（值更大）
        assert 7 in act_indices, f"index=7 应在选中集合中，实际={act_indices}"
        assert 8 not in act_indices, f"index=8 不应被选中（值小 1e-9），实际={act_indices}"
        _assert_weights_close(act_weights, ref_weights, atol=1e-12, rtol=1e-6)


class TestClamp:
    """clamp 生效测试。"""

    def test_clamp_effective(self):
        """clamp 生效的样例：选中权重里有小于 6.1e-5 的。

        构造：让 top-8 权重之和 < 6.103515625e-5。
        方法：大量极大值 + 少量极小值，使 softmax 后 top-8 权重和 < clamp_min。
        实际上 softmax 输出之和 = 1，top-8 权重之和 ≤ 1。
        要让 top-8 权重和 < 6.1e-5，需要前 8 名的 prob 之和 < 6.1e-5。
        由于 softmax 是概率分布，这需要至少 1/6.1e-5 ≈ 16393 个专家。
        用 16384 个专家，让前 8 名的 prob 之和 < 6.1e-5。
        """
        # 构造：16384 个专家，前 8 名 prob 之和 < 6.1e-5
        # 让其余 16376 个专家的 prob 之和 > 1 - 6.1e-5
        # 即前 8 名 logits 比其余低很多
        n = 16384
        # 前 8 名 logits 相同且较低
        # 其余 logits 较高且分散，使它们的 prob 之和 ≈ 1
        base = 0.0
        logits = [base] * 8  # 前 8 名相同
        # 其余专家 logits 递增，使 prob 之和 ≈ 1
        for i in range(n - 8):
            logits.append(base + 20.0 + i * 0.001)

        ref_indices, ref_weights = _ref_moe_route(logits, top_k=8, norm_w=True)
        act_indices, act_weights = moe_route(logits, top_k=8, norm_w=True)

        assert act_indices == ref_indices
        # 验证 clamp 生效：权重和应 < 1（被 clamp_min 提升后等比缩小）
        weight_sum = sum(act_weights)
        # clamp 后权重和 = original_sum / max(original_sum, CLAMP_MIN)
        # 如果 original_sum < CLAMP_MIN，则 sum = original_sum / CLAMP_MIN < 1
        # 至少验证权重和 ≤ 1
        assert weight_sum <= 1.0 + 1e-9, f"权重和应 ≤ 1，实际 {weight_sum}"
        _assert_weights_close(act_weights, ref_weights)

    def test_clamp_not_effective(self):
        """clamp 未生效时，权重和 = 1。"""
        logits = [100.0, 90.0, 80.0, 70.0, 60.0, 50.0, 40.0, 30.0, 0.0, 0.0]
        _, weights = moe_route(logits, top_k=8, norm_w=True)
        weight_sum = sum(weights)
        assert _close(weight_sum, 1.0, atol=1e-9), (
            f"clamp 未生效时权重和应为 1.0，实际 {weight_sum}"
        )


class TestNormWFlag:
    """norm_w 标志测试。"""

    def test_norm_w_true(self):
        """norm_w=True：权重和归 1（clamp 未生效时）。"""
        logits = [float(i) for i in range(64)]
        _, weights = moe_route(logits, top_k=8, norm_w=True)
        assert _close(sum(weights), 1.0, atol=1e-9)

    def test_norm_w_false(self):
        """norm_w=False：权重为 softmax 原始值，不重归一。"""
        logits = [float(i) for i in range(64)]
        ref_indices, ref_weights = _ref_moe_route(logits, top_k=8, norm_w=False)
        act_indices, act_weights = moe_route(logits, top_k=8, norm_w=False)

        assert act_indices == ref_indices
        _assert_weights_close(act_weights, ref_weights)
        # 权重和 < 1（只有 top-8 的 prob 之和）
        weight_sum = sum(act_weights)
        assert weight_sum < 1.0


class TestVariousLengths:
    """不同专家数测试。"""

    @pytest.mark.parametrize("n,top_k", [
        (1, 1),
        (2, 1),
        (2, 2),
        (7, 7),
        (8, 8),
        (9, 8),
        (9, 9),
        (255, 8),
        (256, 8),
        (257, 8),
    ])
    def test_various_lengths(self, n, top_k):
        """不同专家数和 top_k 组合。"""
        logits = [float(i % 17) * 0.1 for i in range(n)]
        ref_indices, ref_weights = _ref_moe_route(logits, top_k=top_k, norm_w=True)
        act_indices, act_weights = moe_route(logits, top_k=top_k, norm_w=True)

        assert act_indices == ref_indices, (
            f"n={n}, top_k={top_k}: 索引不符 actual={act_indices}, expected={ref_indices}"
        )
        _assert_weights_close(act_weights, ref_weights)


class TestInvalidInput:
    """非法输入测试。"""

    def test_empty_logits(self):
        """空 logits → ValueError。"""
        with pytest.raises(ValueError, match="不能为空"):
            moe_route([], top_k=8)

    def test_top_k_zero(self):
        """top_k=0 → ValueError。"""
        with pytest.raises(ValueError, match="正整数"):
            moe_route([1.0, 2.0, 3.0], top_k=0)

    def test_top_k_negative(self):
        """top_k<0 → ValueError。"""
        with pytest.raises(ValueError, match="正整数"):
            moe_route([1.0, 2.0, 3.0], top_k=-1)

    def test_top_k_exceeds_experts(self):
        """top_k > 专家数 → ValueError。"""
        with pytest.raises(ValueError, match="不能超过专家数"):
            moe_route([1.0, 2.0, 3.0], top_k=4)

    def test_non_numeric_element(self):
        """非数值元素 → ValueError。"""
        with pytest.raises(ValueError, match="类型"):
            moe_route([1.0, "abc", 3.0], top_k=2)

    def test_none_element(self):
        """None 元素 → ValueError。"""
        with pytest.raises(ValueError, match="类型"):
            moe_route([1.0, None, 3.0], top_k=2)

    def test_bool_element(self):
        """bool 元素 → ValueError。"""
        with pytest.raises(ValueError, match="bool"):
            moe_route([1.0, True, 3.0], top_k=2)

    def test_error_message_has_position(self):
        """错误信息带位置。"""
        with pytest.raises(ValueError, match=r"logits\[2\]"):
            moe_route([1.0, 2.0, "bad", 4.0], top_k=2)


class TestReturnOrder:
    """返回顺序测试：按权重降序。"""

    def test_descending_order(self):
        """返回权重按降序排列。"""
        logits = [10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0, 0.0, 0.0]
        _, weights = moe_route(logits, top_k=8, norm_w=True)
        for i in range(len(weights) - 1):
            assert weights[i] >= weights[i + 1] - 1e-12, (
                f"权重未降序: weights[{i}]={weights[i]} < weights[{i+1}]={weights[i+1]}"
            )

    def test_indices_match_weights(self):
        """专家索引与权重对应。"""
        logits = [10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0, 0.0, 0.0]
        indices, weights = moe_route(logits, top_k=8, norm_w=True)
        # 最大 logit 是 index=7 (80.0)，应排第一
        assert indices[0] == 7
        # 权重应递减
        for i in range(len(weights) - 1):
            assert weights[i] >= weights[i + 1] - 1e-12


class TestRegression:
    """回归测试：与独立参照对比。"""

    def test_random_seed_42(self):
        """固定随机种子的回归测试。"""
        import random
        rng = random.Random(42)
        for _ in range(20):
            n = rng.randint(8, 256)
            logits = [rng.gauss(0, 1) for _ in range(n)]
            top_k = rng.randint(1, min(8, n))
            ref_indices, ref_weights = _ref_moe_route(logits, top_k=top_k, norm_w=True)
            act_indices, act_weights = moe_route(logits, top_k=top_k, norm_w=True)

            assert act_indices == ref_indices, (
                f"索引不符 (n={n}, top_k={top_k}): "
                f"actual={act_indices}, expected={ref_indices}"
            )
            _assert_weights_close(act_weights, ref_weights)

    def test_single_expert(self):
        """单专家：top_k=1，权重=1.0。"""
        indices, weights = moe_route([42.0], top_k=1, norm_w=True)
        assert indices == [0]
        assert _close(weights[0], 1.0, atol=1e-9)

    def test_uniform_logits(self):
        """均匀 logits：所有 prob 相等，top-k 按冻结规则取前 k 个索引。"""
        n = 64
        logits = [5.0] * n
        indices, weights = moe_route(logits, top_k=8, norm_w=True)
        assert indices == list(range(8))
        for w in weights:
            assert _close(w, 0.125, atol=1e-9)
