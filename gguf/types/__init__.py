"""gguf.types — 量化张量的 CPU 解码（卡 D02）。

每种 GGML 量化类型一个模块，提供该类型的**块布局常量**与**反量化（dequantize）
函数：把量化字节按块解成 float32 值。解码只依赖标准库（``struct`` 解 fp16 标度、
``array`` 读 int8 / nibble 拆分查表），不引入 numpy 等新依赖，与 ``gguf/`` 既有
只读视图一致。

模块与命名对照权威源 llama.cpp ``ggml/src/ggml-quants.c`` 的
``dequantize_row_q8_0`` / ``dequantize_row_iq4_nl`` 等逐字段一致（只读对照，
见各模块 docstring）。

当前实现的类型（随类型卡增补，以下如实列举）：
- ``q8_0``   — Q8_0（类型码 8）：每块 32 元素 / 34 字节，线性 ``v = qs[i] * d``；
- ``q4_k``   — Q4_K（类型码 12）：K-quant 块，含 scales/mins 与 4-bit nibble 下标；
- ``iq4_nl`` — IQ4_NL（类型码 20）：每块 32 元素 / 18 字节，4-bit 非线性查表
  ``y[j] = d * LUT[qs[j] & 0xf]``、``y[j+16] = d * LUT[qs[j] >> 4]``（LUT 16 项，
  ggml-common.h:1120-1122）；
- ``bf16``   — BF16（类型码 30）：每块 1 元素 / 2 字节，无块结构、无缩放，
  位型直接是 IEEE-754 binary32 的高 16 位，解码为 ``(uint32)bits << 16`` 拼成
  float32（ggml-impl.h:604-613 的 ``ggml_compute_bf16_to_fp32``，逐字照做；
  NaN/±0/±inf/次正规数由位型决定，代码不做任何分支）。
- ``q4_1``   — Q4_1（类型码 3）：每块 32 元素 / 20 字节（fp16 d + fp16 m + 16 字节
  nibble），线性乘加 ``y[j] = (qs[j] & 0xF)·d + m``、``y[j+16] = (qs[j] >> 4)·d + m``。
后续类型卡按需增补，互不影响。
"""
from __future__ import annotations

from .q4_k import (
    Q4_K_BLOCK_SIZE,
    Q4_K_BLOCK_BYTES,
    dequantize_q4_k_block,
    dequantize_q4_k,
    dequantize_q4_k_tensor,
    q4_k_num_blocks,
    q4_k_nbytes,
)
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
from .bf16 import (
    BF16_BLOCK_SIZE,
    BF16_BLOCK_ELEMS,
    BF16_TYPE_ID,
    dequantize_row_bf16,
)
from .q4_1 import (
    Q4_1_BLOCK_SIZE,
    Q4_1_BLOCK_ELEMS,
    Q4_1_TYPE_ID,
    dequantize_row_q4_1,
)

__all__ = [
    "Q4_K_BLOCK_SIZE",
    "Q4_K_BLOCK_BYTES",
    "dequantize_q4_k_block",
    "dequantize_q4_k",
    "dequantize_q4_k_tensor",
    "q4_k_num_blocks",
    "q4_k_nbytes",
    "Q8_0_BLOCK_SIZE",
    "Q8_0_BLOCK_ELEMS",
    "Q8_0_TYPE_ID",
    "dequantize_row_q8_0",
    "IQ4_NL_BLOCK_SIZE",
    "IQ4_NL_BLOCK_ELEMS",
    "IQ4_NL_TYPE_ID",
    "dequantize_row_iq4_nl",
    "BF16_BLOCK_SIZE",
    "BF16_BLOCK_ELEMS",
    "BF16_TYPE_ID",
    "dequantize_row_bf16",
    "Q4_1_BLOCK_SIZE",
    "Q4_1_BLOCK_ELEMS",
    "Q4_1_TYPE_ID",
    "dequantize_row_q4_1",
]
