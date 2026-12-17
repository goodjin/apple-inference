"""GGUF / GGML 类型表与张量字节估算（卡 D01）。

常量与 B02 证据（.runs/B02-modelmap/gguf_header.py）保持一致：
GGUF magic/version、GGUF 值类型码、GGML 量化类型码，以及按类型估算
张量字节数所需的 (block_size, type_size) 表。这张表同时用于解析期
判断偏移是否溢出（无需读权重即可知道每个张量该占多少字节）。

只做最小实现：标准库 ``struct``，不引入新依赖。
"""
from __future__ import annotations

import struct

# GGUF 文件头四个字节与小端版本。
GGUF_MAGIC = b"GGUF"
GGUF_VERSION = 3

# GGUF 值类型码 -> (名字, 定长标量字节数；-1=变长字符串, -2=数组)。
VALUE_TYPES = {
    0: ("u8", 1), 1: ("i8", 1), 2: ("u16", 2), 3: ("i16", 2),
    4: ("u32", 4), 5: ("i32", 4), 6: ("f32", 4), 7: ("bool", 1),
    8: ("str", -1), 9: ("arr", -2), 10: ("u64", 8), 11: ("i64", 8),
    12: ("f64", 8),
}

# GGML 类型码 -> 名字（覆盖 Qwen4 主模型与 MTP sidecar 出现的全部类型）。
GGML_TYPES = {
    0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 4: "Q4_2", 5: "Q4_3",
    6: "Q5_0", 7: "Q5_1", 8: "Q8_0", 9: "Q8_1", 10: "Q2_K", 11: "Q3_K",
    12: "Q4_K", 13: "Q5_K", 14: "Q6_K", 15: "Q8_K", 16: "IQ2_XXS",
    17: "IQ2_XS", 18: "IQ3_XXS", 19: "IQ1_S", 20: "IQ4_NL", 21: "IQ3_S",
    22: "IQ2_S", 23: "IQ4_XS", 24: "I8", 25: "I16", 26: "I32",
    27: "I64", 28: "F64", 29: "IQ1_M", 30: "BF16",
}

# GGML 类型码 -> (blck_size, type_size_in_bytes)，逐项对照权威源
# llama.cpp ggml/src/ggml.c type_traits[].blck_size/.type_size（其字节数又
# 由 ggml-common.h 各 block 的 static_assert 固定）。用于按张量维度估算字节
# 数，判断 offset+size 是否越过文件末尾。复核记录（block_size, type_size）：
#   F32/I8/I16/I32/I64/F64/F16/BF16 均 blck=1，type_size=sizeof(对应标量)。
#   Q4_0(32,18) Q4_1(32,20) Q5_0(32,22) Q5_1(32,24) Q8_0(32,34)（32 元素块，
#   half 标度 + nibble/字节载荷，见 ggml-common.h QK4_0=32 等）。
#   Q2_K(256,84) Q3_K(256,110) Q4_K(256,144) Q5_K(256,176) Q6_K(256,210)
#   （QK_K=256 超块；Q4_K=half+K_SCALE_SIZE(12)+QK_K/2=144）。
#   IQ4_NL(32,18)：QK4_NL=32，block_iq4_nl=half(2)+qs[QK4_NL/2](16)=18。
#   IQ4_XS(256,136)：QK_K=256，block_iq4_xs=half(2)+u16(2)+QK_K/64(4)+QK_K/2(128)=136。
# 仅登记两模型实际出现的类型；未知类型返回 None（溢出检查标注"未校验"）。

# --- K 系量化超块尺寸（D02 类型卡用，对照 ggml-common.h / ggml-quants.c）----
# QK_K=256 是所有 K 系量化（Q2_K..Q6_K）的超块长度。
QK_K = 256

# Q4_K 块布局（ggml-common.h block_q4_K，144 字节）：
#   d     : half  块主刻度（2 字节）
#   dmin  : half  块次刻度（2 字节）
#   scales: u8[12] 8 个子块各 6-bit 刻度 + 6-bit 极小值
#   qs    : u8[128] 4-bit 两个一组的量化值
Q4_K_TYPE_ID = 12
Q4_K_BLOCK_SIZE = 256
Q4_K_BLOCK_BYTES = 144

# Q4_0（QK4_0=32）块布局：d: half + qs: u8[16]，共 18 字节。
Q4_0_TYPE_ID = 2
Q4_0_BLOCK_SIZE = 32
Q4_0_BLOCK_BYTES = 18

_BLOCK_TABLE = {
    0: (1, 4),      # F32
    1: (1, 2),      # F16
    2: (32, 18),    # Q4_0
    3: (32, 20),    # Q4_1
    6: (32, 22),    # Q5_0
    7: (32, 24),    # Q5_1
    8: (32, 34),    # Q8_0
    10: (256, 84),  # Q2_K
    11: (256, 110),  # Q3_K
    12: (256, 144),  # Q4_K
    13: (256, 176),  # Q5_K
    14: (256, 210),  # Q6_K
    20: (32, 18),    # IQ4_NL
    23: (256, 136),  # IQ4_XS
    24: (1, 1),     # I8
    25: (1, 2),     # I16
    26: (1, 4),     # I32
    27: (1, 8),     # I64
    28: (1, 8),     # F64
    30: (1, 2),     # BF16
}


def type_name(type_id: int) -> str:
    """GGML 类型码 -> 名字；未知则原样返回 ``?{id}``。"""
    return GGML_TYPES.get(type_id, f"?{type_id}")


def tensor_nbytes(dims, type_id: int):
    """按 GGML 已知类型估算张量字节数。

    参数：
        dims    — 各维大小（GGUF 中的 ne[0..n-1]，元素个 = 各维连乘）。
        type_id — GGML 类型码。

    返回：估算字节数 ``int``；该类型未在估算表中登记时返回 ``None``
    （表示"类型已知、但字节数未知"），调用方据此把溢出检查标注为
    "未校验"而非误判通过。
    """
    block = _BLOCK_TABLE.get(type_id)
    if block is None:
        return None
    block_size, type_size = block
    n = 1
    for d in dims:
        n *= int(d)
    if n == 0:
        return 0
    return (n + block_size - 1) // block_size * type_size


def read_u32(buf: bytes, off: int):
    """从 buf[off:] 读一个小端 u32，返回 (值, 新偏移)。"""
    return struct.unpack_from("<I", buf, off)[0], off + 4


def read_u64(buf: bytes, off: int):
    """从 buf[off:] 读一个小端 u64，返回 (值, 新偏移)。"""
    return struct.unpack_from("<Q", buf, off)[0], off + 8
