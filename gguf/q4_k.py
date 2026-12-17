"""Q4_K CPU 解码（卡 D02 之 Q4_K 类型卡）。

权威公式对照：本机 llama.cpp ``ggml/src/ggml-quants.c`` 的
``dequantize_row_q4_K``（只读参考其公式，逐字段照实现，不凭记忆）：

- 块长 256 元素 / 144 字节（``QK_K=256``，``block_q4_K`` 布局，与
  ``gguf/spec.py`` 的 (256, 144) 块表一致）；
- ``d`` / ``dmin`` 是 half 标度，作用于 6-bit 量化的块内缩放索引；
- ``scales[12]`` 拆成 8 个 6-bit 值：低 4 位在 ``scales[j] & 0x3F``（j<8），
  高 2 位在第 9、10 字节的 bit6/bit7；
- 每子块 32 元素：``scale = d * sc[m]``，``min = dmin * m[m]``，
  ``w = scale * nibble - min``，nibble 取 ``qs`` 的 4-bit 两个一组；
- ``qs`` 前 128 字节用子块 0..3 的刻度，后 128 字节用子块 4..7。

只做 CPU 解码：输入是张量原始字节（``TensorReader.read_block`` 给出的
定长块），输出 float32。不读文件、不联网、不装依赖（标准库 ``struct``
解 half，复用 ``gguf/view.py`` 的 mmap 只读视图）。
"""
from __future__ import annotations

import numpy as np

from .spec import Q4_K_BLOCK_BYTES, Q4_K_BLOCK_SIZE

__all__ = [
    "Q4_K_BLOCK_SIZE",
    "Q4_K_BLOCK_BYTES",
    "dequantize_q4_k_block",
    "dequantize_q4_k",
    "dequantize_q4_k_tensor",
    "q4_k_num_blocks",
    "q4_k_nbytes",
]


def _half_to_float(arr: np.ndarray) -> np.ndarray:
    """half（f16）字节 -> float32，走 numpy 原生转换。"""
    return arr.view(np.float16).astype(np.float32)


def _unpack_scales(scales: bytes) -> tuple[np.ndarray, np.ndarray]:
    """拆 ``scales[12]`` 为 (8 个 6-bit 刻度, 8 个 6-bit 极小值)。

    对照 ggml-quants.c ``get_scale_min_k4`` 的位布局。
    """
    sc = np.empty(8, dtype=np.uint8)
    m = np.empty(8, dtype=np.uint8)
    for j in range(8):
        if j < 4:
            sc[j] = scales[j] & 0x3F
            m[j] = scales[j + 4] & 0x3F
        else:
            sc[j] = (scales[j + 4] & 0x0F) | ((scales[j - 4] >> 6) << 4)
            m[j] = (scales[j + 4] >> 4) | ((scales[j] >> 6) << 4)
    return sc.astype(np.float32), m.astype(np.float32)


def dequantize_q4_k_block(block: bytes) -> np.ndarray:
    """解一个 Q4_K 块（144 字节）到 256 个 float32。

    参数：
        block — 长度 144 的 Q4_K 块字节（``TensorReader.read_block`` 的返回）。

    返回：float32 ndarray，长度 256。

    失败方式：长度不符抛 ``ValueError``；刻度/nibble 布局按 ggml 规范，
    不做范围校验（量化值域由转换器保证）。
    """
    if len(block) != Q4_K_BLOCK_BYTES:
        raise ValueError(
            f"Q4_K 块需要 {Q4_K_BLOCK_BYTES} 字节，实得 {len(block)} 字节"
        )
    b = np.frombuffer(block, dtype=np.uint8)
    d = _half_to_float(b[0:2])[0]
    dmin = _half_to_float(b[2:4])[0]
    sc, m = _unpack_scales(bytes(b[4:16]))

    out = np.empty(Q4_K_BLOCK_SIZE, dtype=np.float32)
    # qs 从块内第 16 字节起（前 4 字节是 d/dmin，接下来 12 字节是 scales）。
    # qs[0:128] 按 64 字节一段切成两半：前半用子块 0..3 的刻度，后半用子块 4..7。
    # 每段内子块 k 占 16 字节 = 32 个 4-bit nibble（低 nibble 在前）。
    qs = b[16:144]
    for half in range(2):
        base = half * 64
        for sub in range(4):
            idx = half * 4 + sub
            scale = d * sc[idx]
            minv = dmin * m[idx]
            q = qs[base + sub * 16: base + sub * 16 + 16]
            lo = (q & 0x0F).astype(np.float32)
            hi = (q >> 4).astype(np.float32)
            nib = np.empty(32, dtype=np.float32)
            nib[0::2] = lo
            nib[1::2] = hi
            out[idx * 32:(idx + 1) * 32] = scale * nib - minv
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


def dequantize_q4_k(blocks: bytes) -> np.ndarray:
    """解连续多块 Q4_K 字节到 float32 数组。

    参数：
        blocks — 长度为 ``144 * n_blocks`` 的字节（``TensorReader.read_block``
                 一次读 ``n_blocks`` 块的返回）。

    返回：float32 ndarray，长度 ``n_blocks * 256``。调用方按张量元素数
    切片取自己需要的部分（尾块零填充在解码结果里，切掉即真实值）。

    失败方式：长度不是 144 的整数倍抛 ``ValueError``。
    """
    if len(blocks) % Q4_K_BLOCK_BYTES != 0:
        raise ValueError(
            f"Q4_K 字节数 {len(blocks)} 不是块长 {Q4_K_BLOCK_BYTES} 的整数倍"
        )
    n = len(blocks) // Q4_K_BLOCK_BYTES
    out = np.empty(n * Q4_K_BLOCK_SIZE, dtype=np.float32)
    for i in range(n):
        out[i * Q4_K_BLOCK_SIZE:(i + 1) * Q4_K_BLOCK_SIZE] = dequantize_q4_k_block(
            blocks[i * Q4_K_BLOCK_BYTES:(i + 1) * Q4_K_BLOCK_BYTES]
        )
    return out


def dequantize_q4_k_tensor(reader, entry, *, numel: int | None = None) -> np.ndarray:
    """按 ``TensorReader`` 解整个 Q4_K 张量为 float32。

    参数：
        reader — ``gguf.view.TensorReader``（绑定某个视图）。
        entry  — 类型为 Q4_K 的 ``TensorEntry``。
        numel  — 期望元素数；不给则取 ``entry.numel``（dims 连乘）。
                 多分片视图（无字节读取）不支持，须用单分片 ``GgufView``。

    返回：float32 ndarray，长度 ``numel``（按 GGUF 语义，尾块零填充被切掉）。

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
