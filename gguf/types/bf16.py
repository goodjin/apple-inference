"""BF16 量化块的 CPU 解码（卡 D02）。

权威源（本机本地源码树，已逐行核对）：

``ggml/src/ggml.c`` 的 ``ggml_bf16_to_fp32_row``，第 482-487 行::

    void ggml_bf16_to_fp32_row(const ggml_bf16_t * x, float * y, int64_t n) {
        int i = 0;
        for (; i < n; ++i) {
            y[i] = GGML_BF16_TO_FP32(x[i]);
        }
    }

其标量转换在 ``ggml/src/ggml-impl.h`` 的 ``ggml_compute_bf16_to_fp32``，
第 604-613 行，C 片段为**原文**（仅去掉 ``static inline``）::

    static inline float ggml_compute_bf16_to_fp32(ggml_bf16_t h) {
        union {
            float f;
            uint32_t i;
        } u;
        u.i = (uint32_t)h.bits << 16;
        return u.f;
    }

宏在第 639 行 ``#define GGML_BF16_TO_FP32(x) ggml_compute_bf16_to_fp32(x)``，
``ggml_bf16_to_fp32``（ggml.c:459-462）只是它的公开包装（注释
"it just left shifts"）。

``ggml_bf16_t`` 定义在 ``ggml/include/ggml.h:377``::

    typedef struct { uint16_t bits; } ggml_bf16_t;

即 BF16 是 IEEE-754 binary32（float32）的**高 16 位**：``bits`` 直接
左移 16 位就是对应的 float32 位型，无舍入、无规范化、无特殊分支。

**特殊值的处理完全由 IEEE-754 位型决定，C 代码不做任何分支，本实现
同样不做**：

- NaN：``bits`` 的指数域全 1 且尾数域非 0，左移后仍是 NaN；尾数最高位
  （bit22）为 1 时是 quiet NaN，为 0 时是 signaling NaN——与 C 一致地
  原样透传，不静默、不改 quiet 位（对比反方向 ``ggml_compute_fp32_to_bf16``
  在 ggml-impl.h:615-625 才有「force to quiet」``| 64`` 的处理，解码侧没有）。
  Python 侧 ``struct.unpack("<f", ...)`` 也按 IEEE-754 还原 NaN（CPython
  可能改写 payload 的最低有效位，但 NaN-ness 与符号位不变）。
- ±0：``0x0000`` → ``+0.0``、``0x8000`` → ``-0.0``，符号位随位型透传。
- ±inf：``0x7F80`` → ``+inf``、``0xFF80`` → ``-inf``。
- 次正规数：指数域为 0 且尾数非 0，左移后仍是 binary32 的次正规数，
  按最近偶舍入可精确表示（值 < 2^-126），无下溢、无刷零。

BF16 的步长（stride）= 1 元素 / 2 字节，与 D01 块表 ``_BLOCK_TABLE[30]
= (1, 2)`` 交叉一致。GGML 类型码为 30（``ggml/src/ggml.c`` 的
``type_traits[GGML_TYPE_BF16]``，第 886-893 行）::

    [GGML_TYPE_BF16] = {
        .type_name   = "bf16",
        .blck_size   = 1,
        .type_size   = sizeof(ggml_bf16_t),   // = 2
        .is_quantized = false,
        .to_float    = (ggml_to_float_t) ggml_bf16_to_fp32_row,
        ...
    }

``is_quantized = false``：BF16 是**浮点**类型而非量化类型，本模块仍按
D02 类型卡的既有口径提供「块布局常量 + 反量化函数」，与其余类型卡同轨。

官方 gguf-py（同源码树 ``gguf-py/gguf/quants.py:213-216`` 的
``BF16.dequantize_blocks``）与本实现一致::

    return (blocks.view(np.int16).astype(np.int32) << 16).view(np.float32)

**无舍入**：解码是位型拼接，任何「截断而非四舍五入」的说法都是相对
``float32 → BF16`` 的量化方向而言；``float32`` 值 1.0000001（位型
0x3F800001）解出的 BF16 位型是 ``0x3F80``，其值为 1.0——因为 1.0000001
的 float32 表示尾数最低位本来就在 BF16 丢掉的位上，这是量化方向截断的
结果，解码侧只是照实拼回 0x3F800000 = 1.0。

浮点精度说明：float32 的位型拼装在 binary64（Python ``float``）下是**精确**
的——float32 只有 24 位有效位，binary64 有 53 位；本实现返回的
``list[float]`` 每个元素都是精确的 float32 值，不存在 float32 算术的
二次舍入。docstring 统一按 D02 其余类型卡的口径写「float32 语义、双精度
承载」。

本模块只解码（dequantize），不实现量化（quantize）；只读字节、不落盘、不联网。
仅依赖标准库：``struct`` 解 16 位位型，不做任何算术换算。
"""
from __future__ import annotations

import struct
from typing import List

# --- 块布局常量（与 D01 块表 _BLOCK_TABLE[30]=(1,2) 交叉一致） -------------
BF16_TYPE_ID = 30       # GGML 类型码：GGML_TYPE_BF16
BF16_BLOCK_ELEMS = 1    # 每块元素数 blck_size = 1（BF16 是标量浮点，无块结构）
BF16_BLOCK_SIZE = 2     # 每块字节数 type_size = sizeof(ggml_bf16_t) = 2
_BF16 = struct.Struct("<H")  # 小端 16 位位型（ggml_bf16_t.bits 为原生字节序，GGUF 全小端）


def dequantize_row_bf16(data: bytes, n: int) -> List[float]:
    """把 BF16 字节反量化成 float32 列表。

    参数：
        data — 起始处的 BF16 字节流（``n`` 个元素对应的 BF16 位型数据）。
        n    — 要解码的元素个数（不是字节数）。

    返回：
        length-``n`` 的 ``list[float]``：第 ``i`` 个元素 = 第 ``i`` 个 16 位
        位型按 IEEE-754 binary32 高 16 位还原出的值（float32 语义、双精度
        承载，值与 C 实现 ``ggml_bf16_to_fp32_row`` 的 float32 结果相等）。

    失败方式：
        ``n`` 为负、或 ``data`` 不足以覆盖 ``n`` 个元素所需字节（``n*2``）
        时抛 ``ValueError``，信息带位置（``n`` 本身 / 首个缺字节的元素序号
        与缺口字节数，与 ``q8_0`` / ``iq4_nl`` 同口径）。

    副作用：无（纯计算，不读写文件、不联网）。

    形状说明：
        ``blck_size = 1``，故不存在「整块元素数」的概念，``n`` 就是元素数、
        ``n*2`` 就是所需字节数；``n`` 可以为任意非负整数。``n == 0`` 照
        D02 既有类型卡约定返回 ``[]``（此时不校验 ``data``，与 ``q8_0`` /
        ``iq4_nl`` 一致）。``data`` 恰为 ``n*2`` 字节或含多余尾巴字节均可；
        尾部多余字节照 Q8_0 / IQ4_NL 同口径忽略，不单独拒绝。
    """
    if n < 0:
        raise ValueError(f"BF16: 元素个数 n={n} 不能为负")
    if n == 0:
        return []

    need = n * BF16_BLOCK_SIZE  # = n * 2，BF16_BLOCK_ELEMS == 1，无需向上取整
    if len(data) < need:
        first_bad = len(data) // BF16_BLOCK_SIZE
        raise ValueError(
            f"BF16: 字节不足以解码 {n} 个元素——需要 {need} 字节，"
            f"仅 {len(data)} 字节（缺 {need - len(data)}，"
            f"首个出问题的元素序号 {first_bad}）"
        )

    # 与权威源逐字对应：u.i = (uint32_t)bits << 16; 不做任何分支。
    # struct.pack 把 16 位位型塞进 uint32 的低 16 位、高 16 位补 0，
    # unpack("<f") 即按 IEEE-754 还原 float32（NaN/±0/±inf/次正规数随之生效）。
    return [
        # 逐元素：读 16 位位型 → 左移 16 位拼成 float32 位型 → 还原
        struct.unpack("<f", struct.pack("<I", bits << 16))[0]
        for (bits,) in _BF16.iter_unpack(data[:need])
    ]
