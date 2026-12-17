"""标量小算子（卡 D06）的高精度 CPU 参照：L2 归一。

布局：``gguf/scalar/`` 是命名空间目录，每个算子一个模块文件（本文件是
l2norm），由 rmsnorm 卡提供 ``gguf/scalar/__init__.py`` 合成正式包。

本文件只放 L2 归一这一个纯函数：输入输出都是 ``list[float]``（Python
``float`` 即 IEEE 双精度），只用标准库实现，给后续的低精度内核做对照参照。
GGUF 结构 / 类型 / 绑定相关的逻辑在 ``gguf.spec`` 与 ``gguf.types`` 里，不
在这里重复实现。
"""
from __future__ import annotations

import math


def l2_norm(x, eps):
    """L2 归一（GDN 的 q/k 用）：``y = x / sqrt(sum(x_i^2) + eps)``。

    对应 llama.cpp 的 ``build_gdn_l2_norm``（``src/models/models.h``）：
    ``scale(rms_norm(x, eps/n), 1/sqrt(n))``，展开后恰为上面的闭式（``n`` 为
    向量长度）。这里直接用闭式，避免中间量在 fp32 内核上的舍入累积。

    参数：
      x   : list[float] —— 待归一向量（单个 head 维，长度 >= 1）。
      eps : float        —— 加到平方和上的小正数，防止除零；源码取值为模型
            的层 RMS eps（``LLM_KV_ATTENTION_LAYERNORM_RMS_EPS``）。

    非有限输入（NaN / Inf）或 eps=NaN 不做拦截，按 IEEE 754 直接传播（结果
    为 NaN），与 D06.activation.01 对非有限值的处理口径一致。

    返回：
      list[float] —— 与 x 等长的归一结果。

    失败：
      x 不是 list/tuple -> ValueError（信息带实际类型名；dict/set/bytes/str/
        None/生成器/range 等一律拒绝——否则迭代会把 dict 的键、bytes 的
        字节静默当向量元素算错。检查顺序：容器 → 空向量 → eps，None 报的
        是类型错而不是 empty）。
      x 为空        -> ValueError（信息带 "empty"）。
      eps <= 0      -> ValueError（信息带 "eps must be positive"）。
      不修改入参；无副作用。
    """
    if not isinstance(x, (list, tuple)):
        raise ValueError(
            "l2_norm: x 必须是 list 或 tuple，实际是 %s" % (type(x).__name__,)
        )
    if not x:
        raise ValueError("l2_norm: input vector is empty (len(x) must be >= 1)")
    if eps <= 0.0:
        raise ValueError(
            "l2_norm: eps must be positive (got eps=%r)" % (eps,)
        )

    sum_sq = 0.0
    for v in x:
        sum_sq += v * v
    inv = 1.0 / math.sqrt(sum_sq + eps)
    return [v * inv for v in x]
