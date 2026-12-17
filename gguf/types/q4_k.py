"""Q4_K CPU 解码（卡 D02 之 Q4_K 类型卡）。

权威源（本机本地源码树，已逐行核对）：
``/Users/good/local-ai/runtime/strata/install/third_party/llama.cpp/ggml/src/ggml-quants.c``
``dequantize_row_q4_K``（第 1529-1551 行）与 ``get_scale_min_k4``（第 880 行）。

块长 256 元素 / 144 字节（``QK_K=256``，``block_q4_K`` 布局，与
``gguf/spec.py`` 的 (256, 144) 块表一致）。反量化循环（逐字对照源码 1539-1549）：

    int is = 0;
    for (int j = 0; j < QK_K; j += 64) {        // 4 个 64 元素大组
        get_scale_min_k4(is + 0, scales, &sc, &m);  // d1 = d*sc, m1 = min*m
        get_scale_min_k4(is + 1, scales, &sc, &m);  // d2 = d*sc, m2 = min*m
        for l in 0..32:  y = d1 * (q[l] & 0xF) - m1;   // 前 32 元素取低 nibble
        for l in 0..32:  y = d2 * (q[l] >> 4)   - m2;   // 后 32 元素取高 nibble
        q += 32; is += 2;
    }

即：每个 64 元素大组里，``q[0:32]`` 的低 nibble 共用刻度 scales[is]，
高 nibble 共用刻度 scales[is+1]；``q`` 每次前进 32 字节、``is`` 前进 2。

``get_scale_min_k4`` 位布局（源码 880-890）：scales[12] 拆 8 个 6-bit
值，``j<4`` 时 sc=scales[j]&0x3F、m=scales[j+4]&0x3F；``j>=4`` 时
sc=(scales[j+4]&0x0F)|((scales[j-4]>>6)<<4)、m=(scales[j+4]>>4)|((scales[j]>>6)<<4)。

只做 CPU 解码：输入是张量原始字节（``TensorReader.read_block`` 给出的
定长块），输出 float32 值的 ``list[float]``（Python 双精度承载；与 C 参考
实现的差异在 float32 单位舍入量级，测试以 ``atol + rtol×|参照|`` 口径覆盖）。
不读文件、不联网、不装第三方依赖；仅依赖标准库（``struct`` 解 fp16 标度）。
"""
from __future__ import annotations

import struct
from typing import List

from ..spec import Q4_K_BLOCK_BYTES, Q4_K_BLOCK_SIZE

__all__ = [
    "Q4_K_BLOCK_SIZE",
    "Q4_K_BLOCK_BYTES",
    "dequantize_q4_k_block",
    "dequantize_q4_k",
    "dequantize_q4_k_tensor",
    "q4_k_num_blocks",
    "q4_k_nbytes",
]

_HALF = struct.Struct("<e")  # 小端 IEEE-754 binary16（fp16 标度 d / dmin）


def _unpack_scales(scales) -> tuple[list, list]:
    """拆 ``scales[12]`` 为 (8 个 6-bit 刻度, 8 个 6-bit 极小值)。

    对照 ggml-quants.c ``get_scale_min_k4`` 的位布局。
    """
    sc: list = []
    m: list = []
    for j in range(8):
        if j < 4:
            sc.append(scales[j] & 0x3F)
            m.append(scales[j + 4] & 0x3F)
        else:
            sc.append((scales[j + 4] & 0x0F) | ((scales[j - 4] >> 6) << 4))
            m.append((scales[j + 4] >> 4) | ((scales[j] >> 6) << 4))
    return sc, m


def dequantize_q4_k_block(block: bytes) -> List[float]:
    """解一个 Q4_K 块（144 字节）到 256 个 float32 值。

    参数：
        block — 长度 144 的 Q4_K 块字节（``TensorReader.read_block`` 的返回）。

    返回：长度 256 的 ``list[float]``。

    失败方式：长度不符抛 ``ValueError``；刻度/nibble 布局按 ggml 规范，
    不做范围校验（量化值域由转换器保证）。
    """
    if len(block) != Q4_K_BLOCK_BYTES:
        raise ValueError(
            f"Q4_K 块需要 {Q4_K_BLOCK_BYTES} 字节，实得 {len(block)} 字节"
        )
    d = _HALF.unpack(block[0:2])[0]
    dmin = _HALF.unpack(block[2:4])[0]
    sc, m = _unpack_scales(block[4:16])

    out: List[float] = []
    # 逐字对照源码 1539-1549：4 个 64 元素大组，is 从 0 起每次 +2。
    # 每组 q[0:32] 低 nibble 用 scales[is]，高 nibble 用 scales[is+1]；
    # q 每次前进 32 字节。qs 从块内第 16 字节起（前 4 字节 d/dmin + 12 字节 scales）。
    qs = block[16:144]
    is_idx = 0
    for _ in range(0, Q4_K_BLOCK_SIZE, 64):
        q = qs[is_idx // 2 * 32: is_idx // 2 * 32 + 32]
        d1 = d * sc[is_idx]
        m1 = dmin * m[is_idx]
        d2 = d * sc[is_idx + 1]
        m2 = dmin * m[is_idx + 1]
        for i in range(32):
            out.append(d1 * (q[i] & 0x0F) - m1)
        for i in range(32):
            out.append(d2 * (q[i] >> 4) - m2)
        is_idx += 2
    return out


def q4_k_num_blocks(numel: int) -> int:
    """元素数 -> 块数（向上取整，非整块语义见 ``q4_k_nbytes``）。"""
    return (int(numel) + Q4_K_BLOCK_SIZE - 1) // Q4_K_BLOCK_SIZE


def q4_k_nbytes(numel: int) -> int:
    """元素数 -> 该类型张量字节数（与 D01 块表交叉断言用）。

    非整块形状按 GGUF 语义向上取整到整块（``tensor_nbytes`` 同款），
    解码侧对尾块不足 256 元素的部分按零填充处理（见 ``dequantize_q4_k``）。
    """
    return q4_k_num_blocks(numel) * Q4_K_BLOCK_BYTES


def dequantize_q4_k(blocks: bytes) -> List[float]:
    """解连续多块 Q4_K 字节到 float32 值列表。

    参数：
        blocks — 长度为 ``144 * n_blocks`` 的字节（``TensorReader.read_block``
                 一次读 ``n_blocks`` 块的返回）。

    返回：长度 ``n_blocks * 256`` 的 ``list[float]``。调用方按张量元素数
    切片取自己需要的部分（尾块零填充在解码结果里，切掉即真实值）。

    失败方式：长度不是 144 的整数倍抛 ``ValueError``。
    """
    if len(blocks) % Q4_K_BLOCK_BYTES != 0:
        raise ValueError(
            f"Q4_K 字节数 {len(blocks)} 不是块长 {Q4_K_BLOCK_BYTES} 的整数倍"
        )
    n = len(blocks) // Q4_K_BLOCK_BYTES
    out: List[float] = []
    for i in range(n):
        out.extend(
            dequantize_q4_k_block(
                blocks[i * Q4_K_BLOCK_BYTES:(i + 1) * Q4_K_BLOCK_BYTES]
            )
        )
    return out


def dequantize_q4_k_tensor(reader, entry, *, numel: int | None = None) -> List[float]:
    """按 ``TensorReader`` 解整个 Q4_K 张量为 float32 值列表。

    参数：
        reader — ``gguf.view.TensorReader``（绑定某个视图）。
        entry  — 类型为 Q4_K 的 ``TensorEntry``。
        numel  — 期望元素数；不给则取 ``entry.numel``（dims 连乘）。
                 多分片视图（无字节读取）不支持，须用单分片 ``GgufView``。

    返回：长度 ``numel`` 的 ``list[float]``（按 GGUF 语义，尾块零填充被切掉）。

    失败方式：类型不是 Q4_K 抛 ``ValueError``；字节不足（截断）由
    ``TensorReader`` 抛 ``GgufOffsetOverflowError``。
    """
    if entry.type != "Q4_K":
        raise ValueError(
            f"张量 {entry.name} 类型是 {entry.type}，不是 Q4_K，拒绝解码"
        )
    n = entry.numel if numel is None else int(numel)
    n_blocks = q4_k_num_blocks(n)
    raw = reader.read_block(entry, 0, n_blocks * Q4_K_BLOCK_BYTES)
    full = dequantize_q4_k(raw)
    return full[:n]
