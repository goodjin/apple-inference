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
定长块），输出 float32。不读文件、不联网、不装依赖（numpy 为仓库已装依赖）。
"""
from __future__ import annotations

import numpy as np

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


def _half_to_float(arr: np.ndarray) -> np.ndarray:
    """half（f16）字节 -> float32，走 numpy 原生转换。"""
    return arr.view(np.float16).astype(np.float32)


def _scale_min(is_idx: int, sc, m):
    """取第 is_idx（0..7）个 6-bit 刻度/极小值（源码 get_scale_min_k4 的 Python 对应）。

    sc/m 是 ``_unpack_scales`` 返回的 float32 数组，这里只按下标取，
   位布局已在 ``_unpack_scales`` 里按源码 880-890 拆好。
    """
    return float(sc[is_idx]), float(m[is_idx])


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
    # 逐字对照源码 1539-1549：4 个 64 元素大组，is 从 0 起每次 +2。
    # 每组 q[0:32] 低 nibble 用 scales[is]，高 nibble 用 scales[is+1]；
    # q 每次前进 32 字节。qs 从块内第 16 字节起（前 4 字节 d/dmin + 12 字节 scales）。
    qs = b[16:144]
    is_idx = 0
    for j in range(0, Q4_K_BLOCK_SIZE, 64):
        q = qs[is_idx // 2 * 32: is_idx // 2 * 32 + 32]
        sc_lo, m_lo = _scale_min(is_idx, sc, m)
        sc_hi, m_hi = _scale_min(is_idx + 1, sc, m)
        d1 = d * sc_lo
        m1 = dmin * m_lo
        d2 = d * sc_hi
        m2 = dmin * m_hi
        lo = (q & 0x0F).astype(np.float32)
        hi = (q >> 4).astype(np.float32)
        out[j:j + 32] = d1 * lo - m1
        out[j + 32:j + 64] = d2 * hi - m2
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
