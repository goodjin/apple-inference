"""D06.softmax.01 的 numpy 交叉对照（缺 numpy 则整文件跳过）。

与主测试 test_d06_softmax.py 分开：主测试只用标准库（gate a 要求无 skipped）；
本文件是「对照项」——需要 numpy 的交叉验证，延迟 import，缺 numpy 时整文件
skip（pytest.importorskip），不阻塞核心门禁。

容差与主测试一致（ATOL=1e-12、RTOL=1e-9，依据见 test_d06_softmax.py 顶部
「冻结依据」注释）。
"""
from __future__ import annotations

import math

import pytest

from gguf.scalar.softmax import softmax

np = pytest.importorskip(
    "numpy", reason="numpy 不可用，跳过 D06.softmax.01 的 numpy 交叉对照（非实现问题）"
)

ATOL = 1e-12
RTOL = 1e-9
_SAMPLE_LENGTHS = [1, 2, 31, 32, 33, 127, 128, 129, 256]


def _rand_vec(n, seed):
    import random
    rng = random.Random(seed)
    return [rng.uniform(-30.0, 30.0) for _ in range(n)]


def _assert_close(got, want, ctx=""):
    assert len(got) == len(want), (ctx, len(got), len(want))
    for i, (g, w) in enumerate(zip(got, want)):
        d = abs(g - w)
        assert d <= ATOL + RTOL * abs(w), (ctx, i, g, w, d)


@pytest.mark.parametrize("n", _SAMPLE_LENGTHS)
def test_matches_numpy_all_lengths(n):
    """各长度随机向量与 numpy 独立实现逐值对照（固定种子）。"""
    v = _rand_vec(n, seed=7 + n)
    arr = np.array(v, dtype=np.float64)
    ref = np.exp(arr - arr.max())
    ref = ref / ref.sum()
    _assert_close(softmax(v), ref.tolist(), f"numpy n={n}")


def test_matches_numpy_extremes():
    """极值向量与 numpy 对照：±1e30 不溢出、和为 1。"""
    v = [1e30, -1e30, 0.0]
    arr = np.array(v, dtype=np.float64)
    ref = np.exp(arr - arr.max())
    ref = ref / ref.sum()
    _assert_close(softmax(v), ref.tolist(), "numpy 1e30")
    assert abs(math.fsum(softmax(v)) - 1.0) <= 1e-12


def test_matches_numpy_neg_inf_mask():
    """含 −inf 掩码位与 numpy 对照（该项为 0、其余和为 1）。"""
    v = [1.0, 2.0, float("-inf"), 3.0]
    arr = np.array(v, dtype=np.float64)
    ref = np.exp(arr - arr.max())
    ref = ref / ref.sum()
    out = softmax(v)
    _assert_close(out, ref.tolist(), "numpy neg_inf")
    assert out[2] == 0.0
