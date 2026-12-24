"""合成 GGUF 构造器（卡 D03 测试用，纯标准库）。

在测试目录内手工拼 GGUF v3 小端字节：头 + KV + 张量目录（空张量表）。
KV 里写入 ``tokenizer.ggml.*`` 所需的表（tokens / merges / model / 特殊符号 /
chat_template），让 ``tokenizer.Vocab`` 能装载，且不依赖真实模型、不读权重。
"""
from __future__ import annotations

import struct
from pathlib import Path
from typing import Dict, List, Optional, Sequence

# GGUF 值类型码
T_U32, T_BOOL, T_STR, T_ARR_STR, T_I32 = 4, 7, 8, 9, 5


def kv_string(key: str, value: str) -> bytes:
    kb = key.encode("utf-8")
    vb = value.encode("utf-8")
    return struct.pack("<Q", len(kb)) + kb + struct.pack("<I", T_STR) + struct.pack("<Q", len(vb)) + vb


def kv_u32(key: str, value: int) -> bytes:
    kb = key.encode("utf-8")
    return struct.pack("<Q", len(kb)) + kb + struct.pack("<I", T_U32) + struct.pack("<I", value)


def kv_bool(key: str, value: bool) -> bytes:
    kb = key.encode("utf-8")
    return struct.pack("<Q", len(kb)) + kb + struct.pack("<I", T_BOOL) + struct.pack("<B", 1 if value else 0)


def kv_arr_str(key: str, values: Sequence[str]) -> bytes:
    kb = key.encode("utf-8")
    out = bytearray()
    out += struct.pack("<Q", len(kb)) + kb
    out += struct.pack("<I", T_ARR_STR)
    out += struct.pack("<I", T_STR)          # 元素类型
    out += struct.pack("<Q", len(values))
    for s in values:
        sb = s.encode("utf-8")
        out += struct.pack("<Q", len(sb)) + sb
    return bytes(out)


def byte_level_vocab() -> List[str]:
    """GPT-2 字节级字母表的 256 个 token（索引即 id）。"""
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("\xa1"), ord("\xac") + 1))
        + list(range(ord("\xae"), ord("\xff") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return [chr(c) for c in cs]


def build_tokenizer_gguf(
    path: Path,
    *,
    tokens: Optional[List[str]] = None,
    merges: Optional[List[str]] = None,
    model: str = "gpt2",
    add_bos: bool = False,
    add_eos: bool = False,
    bos_id: Optional[int] = None,
    eos_id: Optional[int] = None,
    unk_id: Optional[int] = None,
    chat_template: Optional[str] = None,
    extra_tensors: int = 0,
) -> Path:
    """写出一个只含 tokenizer KV（空张量目录）的合成 GGUF，返回其路径。

    ``tokens`` / ``merges`` 缺省时用 ``byte_level_vocab()``（256 个字节级 token）
    与空合并表；这样纯 ASCII/中文文本走单字节 token 即可，单测无需真实 merges。
    """
    tokens = byte_level_vocab() if tokens is None else list(tokens)
    merges = [] if merges is None else list(merges)

    # 实际写入的 KV 条数（add_bos/add_eos 各恒写；bos/eos/unk/chat 视参数）。
    n_kv = 5  # tokens + merges + model + add_bos + add_eos
    if bos_id is not None:
        n_kv += 1
    if eos_id is not None:
        n_kv += 1
    if unk_id is not None:
        n_kv += 1
    if chat_template is not None:
        n_kv += 1

    kv = bytearray()
    kv += kv_arr_str("tokenizer.ggml.tokens", tokens)
    kv += kv_arr_str("tokenizer.ggml.merges", merges)
    kv += kv_string("tokenizer.ggml.model", model)
    kv += kv_bool("tokenizer.ggml.add_bos_token", add_bos)
    kv += kv_bool("tokenizer.ggml.add_eos_token", add_eos)
    if bos_id is not None:
        kv += kv_u32("tokenizer.ggml.bos_token_id", bos_id)
    if eos_id is not None:
        kv += kv_u32("tokenizer.ggml.eos_token_id", eos_id)
    if unk_id is not None:
        kv += kv_u32("tokenizer.ggml.unk_token_id", unk_id)
    if chat_template is not None:
        kv += kv_string("tokenizer.chat_template", chat_template)

    buf = bytearray()
    buf += b"GGUF"
    buf += struct.pack("<I", 3)                 # version
    buf += struct.pack("<Q", extra_tensors)     # tensor_count
    buf += struct.pack("<Q", n_kv)              # kv_count
    buf += kv
    # 无张量，目录到此结束。

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(bytes(buf))
    return path
