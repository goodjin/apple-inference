"""合成 GGUF 文件构造器（卡 D01 测试用，纯标准库）。

只在测试目录内使用，按 GGUF v3 小端布局手工拼字节：头 + KV + 张量目录，
可选追加若干数据字节，或按指定长度截断以构造"被截"的坏文件。
不依赖任何真实模型，保证单测不联网、不读权重、可复现。
"""
from __future__ import annotations

import struct
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

# GGUF 值类型码
T_U32, T_I32, T_STR, T_ARR_STR, T_BOOL, T_F32 = 4, 5, 8, 9, 7, 6
# GGML 类型码
GGML = {"F32": 0, "F16": 1, "F8_0": 8, "Q4_0": 2, "Q4_K": 12, "Q8_0": 8, "BF16": 30}


def _kv_bytes(key: str, value, vtype: int) -> bytes:
    kb = key.encode("utf-8")
    out = bytearray()
    out += struct.pack("<Q", len(kb)) + kb
    out += struct.pack("<I", vtype)
    if vtype == T_U32:
        out += struct.pack("<I", value)
    elif vtype == T_I32:
        out += struct.pack("<i", value)
    elif vtype == T_BOOL:
        out += struct.pack("<B", 1 if value else 0)
    elif vtype == T_F32:
        out += struct.pack("<f", value)
    elif vtype == T_STR:
        vb = value.encode("utf-8")
        out += struct.pack("<Q", len(vb)) + vb
    elif vtype == T_ARR_STR:
        out += struct.pack("<I", T_STR)
        out += struct.pack("<Q", len(value))
        for s in value:
            sb = s.encode("utf-8")
            out += struct.pack("<Q", len(sb)) + sb
    else:
        raise ValueError(f"test builder: unsupported kv type {vtype}")
    return bytes(out)


def _tensor_entry(name: str, dims: List[int], type_name: str, offset: int) -> bytes:
    nb = name.encode("utf-8")
    out = bytearray()
    out += struct.pack("<Q", len(nb)) + nb
    out += struct.pack("<I", len(dims))
    for dm in dims:
        out += struct.pack("<Q", dm)
    out += struct.pack("<I", GGML[type_name])
    out += struct.pack("<Q", offset)
    return bytes(out)


def build_gguf(
    path: Path,
    tensors: Iterable[Tuple[str, List[int], str, int]],
    kv: Optional[Dict[str, object]] = None,
    *,
    magic: bytes = b"GGUF",
    version: int = 3,
    n_tensors_field: Optional[int] = None,
    n_kv_field: Optional[int] = None,
    split_no: Optional[int] = None,
    split_count: Optional[int] = None,
    extra_tail: bytes = b"",
    truncate_to: Optional[int] = None,
) -> Path:
    """写出一个合成 GGUF 文件，返回其路径。

    tensors 每项为 (name, dims, type_name, offset)。
    n_tensors_field / n_kv_field 允许与实际条目数不一致，用于构造"头声明数
    与正文不符"的截断文件。truncate_to 给出时把文件截到该字节数。
    """
    kv = dict(kv or {})
    if split_count is not None:
        kv["split.count"] = split_count
        kv["split.no"] = split_no if split_no is not None else 0

    tensors = list(tensors)
    buf = bytearray()
    buf += magic
    buf += struct.pack("<I", version)
    buf += struct.pack("<Q", n_tensors_field if n_tensors_field is not None else len(tensors))
    buf += struct.pack("<Q", n_kv_field if n_kv_field is not None else len(kv))
    for k, v in kv.items():
        if isinstance(v, int) and not isinstance(v, bool):
            vt = T_U32
        elif isinstance(v, bool):
            vt = T_BOOL
        elif isinstance(v, list):
            vt = T_ARR_STR
        else:
            vt = T_STR
        buf += _kv_bytes(k, v, vt)
    for (name, dims, tn, off) in tensors:
        buf += _tensor_entry(name, dims, tn, off)
    # 默认补足够尾部，使声明的张量都能落在文件内（offset+nbytes）。
    # 正常解析用例不必手工算 tail；只有显式要构造溢出/截断时才用 truncate_to。
    if truncate_to is None:
        from gguf.spec import tensor_nbytes as _tn
        header_end = len(buf)  # 头+KV+张量目录结束处，即数据区起点
        max_end = 0
        for (name, dims, tn, off) in tensors:
            nb = _tn(dims, GGML[tn])
            if nb is not None:
                max_end = max(max_end, off + nb)
        need = header_end + max_end
        if need > len(buf):
            buf += b"\x00" * (need - len(buf))
    buf += extra_tail
    data = bytes(buf)
    if truncate_to is not None:
        data = data[:truncate_to]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path
