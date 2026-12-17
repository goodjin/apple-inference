"""Q4_1 量化块的 CPU 解码（卡 D02）。

权威源（本机本地源码树，已逐行核对）：
``/Users/good/local-ai/runtime/strata/install/third_party/llama.cpp/ggml/src/ggml-quants.c``
的 ``dequantize_row_q4_1``，第 479–497 行（函数体原文，仅排版缩进按本文件惯例调整）::

    void dequantize_row_q4_1(const block_q4_1 * GGML_RESTRICT x, float * GGML_RESTRICT y, int64_t k) {
        static const int qk = QK4_1;
        assert(k % qk == 0);
        const int nb = k / qk;
        for (int i = 0; i < nb; i++) {
            const float d = GGML_FP16_TO_FP32(x[i].d);
            const float m = GGML_FP16_TO_FP32(x[i].m);
            for (int j = 0; j < qk/2; ++j) {
                const int x0 = (x[i].qs[j] & 0x0F);
                const int x1 = (x[i].qs[j] >>   4);
                y[i*qk + j + 0   ] = x0*d + m;
                y[i*qk + j + qk/2] = x1*d + m;
            }
        }
    }

Q4_1 块布局（与该源 ``block_q4_1`` 定义一致；ggml-common.h:202 起的
``typedef struct``，字段在 203-210：union 内 d/m 在 205-206、qs 在 210，
结构体收尾 211，QK4_1=32 由
该文件 201 行 ``#define QK4_1 32`` 给出，字节数另由 212 行
``static_assert(sizeof(block_q4_1)==2*sizeof(ggml_half)+QK4_1/2)`` 固定；
ggml.c:701-707 的 type_traits 同口径：blck_size=QK4_1、type_size=sizeof(block_q4_1)）：

    每块 32 个元素、20 字节：
      - 字节 [0:2]  —— ``ggml_half``（IEEE-754 binary16，小端）标度 ``d``（delta）
      - 字节 [2:4]  —— ``ggml_half``（IEEE-754 binary16，小端）下限 ``m``（min）
      - 字节 [4:20] —— ``uint8_t qs[16]``，16 个字节，每字节装 2 个 4-bit nibble

反量化（与权威源逐字对应；注意 Q4_1 与 Q4_0 的差别是多了加法 ``+ m``）::

    y[j]    = (qs[j] & 0xF)·d + m   （前 16 个元素 ← 各字节**低** nibble）
    y[j+16] = (qs[j] >> 4)·d + m    （后 16 个元素 ← 各字节**高** nibble）

同一字节内低 nibble 对应前半（元素 0–15）、高 nibble 对应后半（元素 16–31），
与 IQ4_NL 的 nibble 顺序相同；差别在 Q4_1 是线性映射（整数×d 再加 m），不走
非线性查表。官方 gguf-py（同源码树 ``gguf-py/gguf/quants.py`` 的
``Q4_1.dequantize_blocks``）的 nibble 顺序与本口径一致。

步长（stride）= 20 字节/块，与 D01 块表 ``_BLOCK_TABLE[3] = (32, 20)`` 交叉一致。

浮点精度说明（float32 语义、双精度承载）：返回的 ``list[float]`` 元素语义上是
参考实现的 float32 乘加结果，但由 Python 的双精度 float 承载。``x0*d + m`` 在
C 端按 float32 计算含两次舍入，双精度与 float32 的结果在最坏情况下可差
±1 个 float32 ulp（相对 ~1.2e-7），本实现不做 float32 收尾舍入；调用方需要
与 C 端逐位一致时应自行按 float32 语义比对（官方对拍限值见测试文件）。

本模块只解码（dequantize），不实现量化（quantize）；只读字节、不落盘、不联网。
仅依赖标准库：``struct`` 解 fp16 标度/下限，nibble 拆分与乘加用纯 Python。
"""
from __future__ import annotations

import struct
from typing import List

# --- 块布局常量（与 D01 块表 _BLOCK_TABLE[3]=(32,20) 交叉一致） ---------------
Q4_1_TYPE_ID = 3          # GGML 类型码：Q4_1
Q4_1_BLOCK_ELEMS = 32     # 每块元素数 QK4_1（ggml-common.h:201）
Q4_1_BLOCK_SIZE = 20      # 每块字节数 sizeof(block_q4_1) = 2(half d) + 2(half m) + 16(uint8)
_HALF2 = struct.Struct("<2e")  # 一次解出块头的 d 与 m（各 2 字节，小端）


def dequantize_row_q4_1(data: bytes, n: int) -> List[float]:
    """把 Q4_1 量化字节反量化成 float32 列表（双精度承载）。

    参数：
        data — 起始处的量化字节流（``n`` 个元素对应的 Q4_1 块数据）。
        n    — 要解码的元素个数（不是字节数）。

    返回：
        length-``n`` 的 ``list[float]``：第 ``i`` 个元素 = ``nibble·d + m``，
        其中 ``d``、``m`` 为所在 32 元素块的两个 fp16 头（delta / min）解码值；
        元素 ``i``（块内偏移 ``p = i % 32``）取字节 ``qs[p]``（``p < 16``）的
        低 nibble，或字节 ``qs[p - 16]``（``p >= 16``）的高 nibble。

    失败方式：
        ``n`` 为负、或 ``data`` 不足以覆盖 ``n`` 个元素所需字节时抛
        ``ValueError``，信息带首个出问题的位置（越界的 ``n`` 本身 / 首个缺字节的
        块序号与缺口字节数）。

    副作用：无（纯计算，不读写文件、不联网）。

    非整块形状的说明（与 ``q8_0.dequantize_row_q8_0`` 同一口径，如实声明）：
        权威源 ``dequantize_row_q4_1`` 以 ``assert(k % QK4_1 == 0)`` 为前提，只
        定义「元素数为 32 整数倍」的情形；尾部不足一块的部分在参考实现里是
        未定义行为。本实现按下述口径处理，与参考契约有一处偏离，调用方应知悉：

        - 字节完整性优先：解码 ``n`` 个元素需要 ``ceil(n/32)`` 个**完整**块字节
          （每块 20 字节，含末块）。只要 ``data`` 含这些字节，末块就按整块
          20 字节读入，不存在「只读末块部分字节」的分支。
        - 元素数可非整块：当 ``n`` 不是 32 的整数倍时，最后一个整块的 20 字节仍
          必须齐全，只是只产出实际落在 ``n`` 内的那些元素（先取低 nibble 的前半、
          再取高 nibble 的后半），其余 nibble 被忽略，返回值长度为 ``n``。
        - 字节不足即拒绝：若 ``data`` 连末块的 20 字节都不够，直接抛
          ``ValueError``（见失败方式），不会去读「残余可用字节」——那种容错不存在；
          超出所需的尾部多余字节按 Q8_0 / IQ4_NL 同口径忽略，不单独拒绝。
    """
    if n < 0:
        raise ValueError(f"Q4_1: 元素个数 n={n} 不能为负")
    if n == 0:
        return []

    n_blocks = (n + Q4_1_BLOCK_ELEMS - 1) // Q4_1_BLOCK_ELEMS  # 向上取整，覆盖末块残余
    need = n_blocks * Q4_1_BLOCK_SIZE
    if len(data) < need:
        first_bad = min(n_blocks - 1, len(data) // Q4_1_BLOCK_SIZE)
        raise ValueError(
            f"Q4_1: 字节不足以解码 {n} 个元素（含末块残余）——需要 {need} 字节，"
            f"仅 {len(data)} 字节（缺 {need - len(data)}，"
            f"首个出问题的块序号 {first_bad}）"
        )

    half_elems = Q4_1_BLOCK_ELEMS // 2  # 16：块内前半（低 nibble）/ 后半（高 nibble）
    out: List[float] = []
    for b in range(n_blocks):
        base = b * Q4_1_BLOCK_SIZE
        d, m = _HALF2.unpack_from(data, base)  # 块头：fp16 delta d 与 min m
        qs = data[base + 4: base + Q4_1_BLOCK_SIZE]  # 16 字节 nibble 载荷
        # 末块可能落在 n 的边界之外（元素数非 32 整数倍）：只产出实际落在 n 内
        # 的那些元素；块字节仍齐全（上方已校验），此处只裁剪元素数。元素顺序与
        # 权威源一致：前半 = 低 nibble（qs[j] & 0xF），后半 = 高 nibble（qs[j] >> 4）。
        elem_start = b * Q4_1_BLOCK_ELEMS
        take = min(Q4_1_BLOCK_ELEMS, n - elem_start)
        take_lo = min(half_elems, take)
        for j in range(take_lo):
            out.append((qs[j] & 0xF) * d + m)
        for j in range(take - take_lo):
            out.append((qs[j] >> 4) * d + m)
    return out
