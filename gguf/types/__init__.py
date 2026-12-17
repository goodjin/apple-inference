"""gguf.types — 量化张量的 CPU 解码（卡 D02）。

每种 GGML 量化类型一个模块，提供该类型的**块布局常量**与**反量化（dequantize）
函数：把量化字节按块解成 float32 语义、双精度承载的值（``list[float]``）。解码只依赖标准库
（``struct`` 解 fp16 标度），不引入第三方依赖，与 ``gguf/`` 既有只读视图一致。

模块与命名对照权威源 llama.cpp ``ggml/src/ggml-quants.c`` 的
``dequantize_row_*`` 逐字段一致（只读对照，见各模块 docstring）。

当前实现 D02 类型卡要求的 **Q4_K**；后续类型卡按需增补，互不影响。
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

__all__ = [
    "Q4_K_BLOCK_SIZE",
    "Q4_K_BLOCK_BYTES",
    "dequantize_q4_k_block",
    "dequantize_q4_k",
    "dequantize_q4_k_tensor",
    "q4_k_num_blocks",
    "q4_k_nbytes",
]
