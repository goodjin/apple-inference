"""gguf.scalar — 逐元素 / 逐归约标量算子的 CPU 数值参照（卡 D06）。

D06 按操作分卡，每卡实现一类算子的**小尺寸 CPU 高精度参照**，供后续 f32 / f16
内核对拍。本包汇总当前实例已交付的算子模块：

- ``rmsnorm``   — RMSNorm（权重按 delta 存、引擎加 1）。
  （matmul / rope / activation / softmax / l2norm / moe_route / hc 由各自实例
  单独立卡，各自提供模块，不在本包汇总。）

每个算子模块只依赖标准库：输入输出均为 ``list[float]``（Python float 即 IEEE-754
双精度），不引入 numpy 等新依赖，与 ``gguf/`` 既有只读视图口径一致。
"""
from __future__ import annotations

from .rmsnorm import RMSNORM_EPS, rms_norm
from .mul_mat_id import mul_mat_id

__all__ = [
    "rms_norm",
    "RMSNORM_EPS",
    "mul_mat_id",
]
