"""Q8_0 量化块的 CPU 解码（卡 D02）。

Q8_0 块布局（对照权威源 llama.cpp ``ggml/src/ggml-quants.c`` ``dequantize_row_q8_0``
与其 ``block_q8_0`` 定义，ggml-common.h 的 ``static_assert(sizeof(block_q8_0)==34)``）：

    每块 32 个元素、34 字节：
      - 字节 [0:2]  —— ``ggml_half``（IEEE-754 binary16，小端）标度 ``d``
      - 字节 [2:34] —— ``int8_t qs[32]``，32 个量化整数值

反量化（与权威源逐字对应）::

    const float d = GGML_FP16_TO_FP32(x[i].d);
    for j in range(32):
        y[i*32 + j] = qs[j] * d        # int8 × float32 -> float32

步长（stride）= 34 字节/块，与 D01 块表 ``_BLOCK_TABLE[8] = (32, 34)`` 交叉一致。

本模块只解码（dequantize），不实现量化（quantize）；只读字节、不落盘、不联网。
仅依赖标准库：``struct`` 解 fp16 标度，``array`` 批量读 int8，避免引入 numpy。
"""
from __future__ import annotations

import struct
from array import array
from typing import List

# --- 块布局常量（与 D01 块表 _BLOCK_TABLE[8]=(32,34) 交叉一致） -------------
Q8_0_TYPE_ID = 8          # GGML 类型码：Q8_0
Q8_0_BLOCK_ELEMS = 32     # 每块元素数 QK8_0
Q8_0_BLOCK_SIZE = 34      # 每块字节数 sizeof(block_q8_0) = 2(half) + 32(int8)
_HALF = struct.Struct("<e")  # 小端 IEEE-754 binary16


def dequantize_row_q8_0(data: bytes, n: int) -> List[float]:
    """把 Q8_0 量化字节反量化成 float32 列表。

    参数：
        data — 起始处的量化字节流（``n`` 个元素对应的 Q8_0 块数据）。
        n    — 要解码的元素个数（不是字节数）。

    返回：
        length-``n`` 的 ``list[float]``，第 i 个元素 = ``qs[i] * d``（d 为所在
        32 元素块的 fp16 标度解码值）。

    失败方式：
        ``data`` 不足以覆盖 ``n`` 个元素所需字节时抛 ``ValueError``（带缺多少字节）。

    副作用：无（纯计算，不读写文件、不联网）。

    非整块形状的说明（如实声明）：
        权威源 ``dequantize_row_q8_0`` 以 ``assert(k % QK8_0 == 0)`` 为前提，
        即只定义「元素数为 32 整数倍」的情形；尾部不足一块的部分在参考实现里
        是未定义行为。本实现按最忠实且可用的口径处理：对 ``n`` 个完整块正常解码，
        若末尾存在不足 32 的残余元素，则用该残余块的标度 ``d`` 解码**实际存在**
        的那些 int8 值（读到残余块实际可用的字节为止），不越界读取、不臆造缺失值。
        因此当 ``n`` 不是 32 的整数倍时，返回值仍为 length ``n``，但末块只覆盖
        输入中真实存在的元素——这是与参考实现契约的偏离点，调用方应知悉。
    """
    if n < 0:
        raise ValueError(f"Q8_0: 元素个数 n={n} 不能为负")
    if n == 0:
        return []

    n_blocks = (n + Q8_0_BLOCK_ELEMS - 1) // Q8_0_BLOCK_ELEMS  # 向上取整，覆盖末块残余
    need = n_blocks * Q8_0_BLOCK_SIZE
    if len(data) < need:
        raise ValueError(
            f"Q8_0: 字节不足以解码 {n} 个元素（含末块残余）——需要 {need} 字节，"
            f"仅 {len(data)} 字节（缺 {need - len(data)}）"
        )

    out: List[float] = []
    for b in range(n_blocks):
        base = b * Q8_0_BLOCK_SIZE
        d = _HALF.unpack_from(data, base)[0]        # 块标度：fp16 -> float32
        qs = array("b")
        qs.frombytes(data[base + 2: base + Q8_0_BLOCK_SIZE])  # 32 个 int8
        # 末块可能不足 32 个元素：只产出实际落在 n 内的那些。
        elem_start = b * Q8_0_BLOCK_ELEMS
        take = min(Q8_0_BLOCK_ELEMS, n - elem_start)
        out.extend(q * d for q in qs[:take])
    return out
