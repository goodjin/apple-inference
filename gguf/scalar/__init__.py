"""gguf.scalar — 逐元素 / 逐归约标量算子的 CPU 数值参照（卡 D06）。

每种算子一个模块，提供小尺寸 CPU 高精度参照，供后续 f32 / f16 内核对拍：
- ``rmsnorm``   — RMSNorm（权重按 delta 存、引擎加 1）。

当前只实现 D06 实例要求的算子；其余（matmul / rope / activation / softmax /
l2norm / moe_route / hc）按 D06-prep.01 §3 拆分建议各自单独立卡，互不影响。

只依赖标准库：输入输出都是 ``list[float]``（Python float 即 IEEE-754 双精度），
不引入 numpy 等新依赖，与 ``gguf/`` 既有只读视图一致。
"""
from __future__ import annotations

from .rmsnorm import RMSNORM_EPS, rms_norm

__all__ = [
    "rms_norm",
    "RMSNORM_EPS",
]
