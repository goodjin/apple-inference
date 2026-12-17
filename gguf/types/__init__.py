"""gguf.types — 量化张量的 CPU 解码（卡 D02）。

每种 GGML 量化类型一个模块，提供该类型的**块布局常量**与**反量化（dequantize）
函数：把量化字节按块解成 float32 值。解码只依赖标准库（``struct`` 解 fp16 标度、
``array`` 读 int8 / nibble 拆分查表），不引入 numpy 等新依赖，与 ``gguf/`` 既有
只读视图一致。

模块与命名对照权威源 llama.cpp ``ggml/src/ggml-quants.c`` 的
``dequantize_row_q8_0`` / ``dequantize_row_iq4_nl`` 等逐字段一致（只读对照，
见各模块 docstring）。

当前实现 D02 类型卡要求的两种类型：
- ``q8_0``   — Q8_0（类型码 8）：每块 32 元素 / 34 字节，线性 ``v = qs[i] * d``；
- ``iq4_nl`` — IQ4_NL（类型码 20）：每块 32 元素 / 18 字节，4-bit 非线性查表
  ``y[j] = d * LUT[qs[j] & 0xf]``、``y[j+16] = d * LUT[qs[j] >> 4]``（LUT 16 项，
  ggml-common.h:1120-1122）。
后续类型卡按需增补，互不影响。
"""
from __future__ import annotations

from .q8_0 import (
    Q8_0_BLOCK_SIZE,
    Q8_0_BLOCK_ELEMS,
    Q8_0_TYPE_ID,
    dequantize_row_q8_0,
)
from .iq4_nl import (
    IQ4_NL_BLOCK_SIZE,
    IQ4_NL_BLOCK_ELEMS,
    IQ4_NL_TYPE_ID,
    dequantize_row_iq4_nl,
)

__all__ = [
    "Q8_0_BLOCK_SIZE",
    "Q8_0_BLOCK_ELEMS",
    "Q8_0_TYPE_ID",
    "dequantize_row_q8_0",
    "IQ4_NL_BLOCK_SIZE",
    "IQ4_NL_BLOCK_ELEMS",
    "IQ4_NL_TYPE_ID",
    "dequantize_row_iq4_nl",
]
