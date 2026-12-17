"""IQ4_NL 量化块的 CPU 解码（卡 D02）。

权威源（本机本地源码树，已逐行核对）：
``/Users/good/local-ai/runtime/strata/install/third_party/llama.cpp/ggml/src/ggml-quants.c``
的 ``dequantize_row_iq4_nl``，第 2725–2741 行。下方 C 片段为**意译**：仅签名处
略去 ``GGML_RESTRICT`` 限定符，函数体为原文::

    void dequantize_row_iq4_nl(const block_iq4_nl * x, float * y, int64_t k) {
        assert(k % QK4_NL == 0);
        const int64_t nb = k / QK4_NL;
        for (int i = 0; i < nb; i++) {
            const uint8_t * qs = x[i].qs;
            const float d = GGML_FP16_TO_FP32(x[i].d);
            for (int j = 0; j < QK4_NL/2; ++j) {
                y[j+       0] = d * kvalues_iq4nl[qs[j] & 0xf];
                y[j+QK4_NL/2] = d * kvalues_iq4nl[qs[j] >>  4];
            }
            y  += QK4_NL;
            qs += QK4_NL/2;
        }
    }

IQ4_NL 块布局（ggml-common.h:447-452；QK4_NL=32，字节数由该处 static_assert
固定）：

    每块 32 个元素、18 字节：
      - 字节 [0:2]  —— ``ggml_half``（IEEE-754 binary16，小端）标度 ``d``
      - 字节 [2:18] —— ``uint8_t qs[16]``，16 个字节，每字节装 2 个 4-bit nibble

反量化（与权威源逐字对应）：非线性查表，LUT ``kvalues_iq4nl`` 16 项
（ggml-common.h:1120-1122）::

    [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113]

    y[j]    = d * LUT[qs[j] & 0xf]   （前 16 个元素 ← 各字节**低** nibble）
    y[j+16] = d * LUT[qs[j] >> 4]    （后 16 个元素 ← 各字节**高** nibble）

与 Q8_0 的关键差别：Q8_0 每元素 1 字节线性量化；IQ4_NL 每元素 4 bit，经 16 项
非线性表映射，同一字节内低 nibble 对应前半（元素 0–15）、高 nibble 对应后半
（元素 16–31）。官方 gguf-py（同源码树 ``gguf-py/gguf/quants.py`` 的
``IQ4_NL.dequantize_blocks``）的 nibble 顺序与本口径一致。

步长（stride）= 18 字节/块，与 D01 块表 ``_BLOCK_TABLE[20] = (32, 18)`` 交叉一致。

浮点精度说明：``d`` 是 fp16 解出的精确值，LUT 是 7-bit 以内整数，
``d * LUT[..]`` 的乘积有效位 ≤ 18 位，IEEE-754 binary32/binary64 均可精确表示，
本实现的 double 乘法与参考 C 实现的 float 乘法逐位相同（无舍入差异）。

本模块只解码（dequantize），不实现量化（quantize）；只读字节、不落盘、不联网。
仅依赖标准库：``struct`` 解 fp16 标度，nibble 拆分与查表用纯 Python。
"""
from __future__ import annotations

import struct
from typing import List

# --- 块布局常量（与 D01 块表 _BLOCK_TABLE[20]=(32,18) 交叉一致） -------------
IQ4_NL_TYPE_ID = 20        # GGML 类型码：IQ4_NL
IQ4_NL_BLOCK_ELEMS = 32    # 每块元素数 QK4_NL
IQ4_NL_BLOCK_SIZE = 18     # 每块字节数 sizeof(block_iq4_nl) = 2(half) + 16(uint8)
_HALF = struct.Struct("<e")  # 小端 IEEE-754 binary16

# --- 权威源 LUT（ggml-common.h:1120-1122，kvalues_iq4nl，16 项，int8） --------
_LUT = (-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113)


def dequantize_row_iq4_nl(data: bytes, n: int) -> List[float]:
    """把 IQ4_NL 量化字节反量化成 float32 列表。

    参数：
        data — 起始处的量化字节流（``n`` 个元素对应的 IQ4_NL 块数据）。
        n    — 要解码的元素个数（不是字节数）。

    返回：
        length-``n`` 的 ``list[float]``：第 ``i`` 个元素 = ``d * LUT[nibble]``，
        其中 ``d`` 为所在 32 元素块的 fp16 标度解码值；元素 ``i``（块内偏移
        ``p = i % 32``）取字节 ``qs[p]``（``p < 16``）的低 nibble，或字节
        ``qs[p - 16]``（``p >= 16``）的高 nibble，查 16 项非线性表。

    失败方式：
        ``n`` 为负、或 ``data`` 不足以覆盖 ``n`` 个元素所需字节时抛
        ``ValueError``，信息带首个出问题的位置（越界的 ``n`` 本身 / 首个缺字节的
        块序号与缺口字节数）。

    副作用：无（纯计算，不读写文件、不联网）。

    非整块形状的说明（与 ``q8_0.dequantize_row_q8_0`` 同一口径，如实声明）：
        权威源 ``dequantize_row_iq4_nl`` 以 ``assert(k % QK4_NL == 0)`` 为前提，
        只定义「元素数为 32 整数倍」的情形；尾部不足一块的部分在参考实现里是
        未定义行为。本实现按下述口径处理，与参考契约有一处偏离，调用方应知悉：

        - 字节完整性优先：解码 ``n`` 个元素需要 ``ceil(n/32)`` 个**完整**块字节
          （每块 18 字节，含末块）。只要 ``data`` 含这些字节，末块就按整块
          18 字节读入，不存在「只读末块部分字节」的分支。
        - 元素数可非整块：当 ``n`` 不是 32 的整数倍时，最后一个整块的 18 字节仍
          必须齐全，只是只产出实际落在 ``n`` 内的那些元素（先取低 nibble 的前半、
          再取高 nibble 的后半），其余 nibble 被忽略，返回值长度为 ``n``。
        - 字节不足即拒绝：若 ``data`` 连末块的 18 字节都不够，直接抛
          ``ValueError``（见失败方式），不会去读「残余可用字节」——那种容错不存在；
          超出所需的尾部多余字节按 Q8_0 同口径忽略，不单独拒绝。
    """
    if n < 0:
        raise ValueError(f"IQ4_NL: 元素个数 n={n} 不能为负")
    if n == 0:
        return []

    n_blocks = (n + IQ4_NL_BLOCK_ELEMS - 1) // IQ4_NL_BLOCK_ELEMS  # 向上取整，覆盖末块残余
    need = n_blocks * IQ4_NL_BLOCK_SIZE
    if len(data) < need:
        first_bad = min(n_blocks - 1, len(data) // IQ4_NL_BLOCK_SIZE)
        raise ValueError(
            f"IQ4_NL: 字节不足以解码 {n} 个元素（含末块残余）——需要 {need} 字节，"
            f"仅 {len(data)} 字节（缺 {need - len(data)}，"
            f"首个出问题的块序号 {first_bad}）"
        )

    half_elems = IQ4_NL_BLOCK_ELEMS // 2  # 16：块内前半（低 nibble）/ 后半（高 nibble）
    out: List[float] = []
    for b in range(n_blocks):
        base = b * IQ4_NL_BLOCK_SIZE
        d = _HALF.unpack_from(data, base)[0]   # 块标度：fp16 -> float32
        qs = data[base + 2: base + IQ4_NL_BLOCK_SIZE]  # 16 字节 nibble 载荷
        # 末块可能落在 n 的边界之外（元素数非 32 整数倍）：只产出实际落在 n 内
        # 的那些元素；块字节仍齐全（上方已校验），此处只裁剪元素数。元素顺序与
        # 权威源一致：前半 = 低 nibble（qs[j] & 0xf），后半 = 高 nibble（qs[j] >> 4）。
        elem_start = b * IQ4_NL_BLOCK_ELEMS
        take = min(IQ4_NL_BLOCK_ELEMS, n - elem_start)
        take_lo = min(half_elems, take)
        for j in range(take_lo):
            out.append(d * _LUT[qs[j] & 0xF])
        for j in range(take - take_lo):
            out.append(d * _LUT[qs[j] >> 4])
    return out
