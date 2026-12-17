"""GGUF 单文件只读视图与分片合并（卡 D01）。

设计要点：
- 解析只读一次文件头 + KV + 张量目录，不触碰权重数据块。
- 拒绝四类非法输入并抛出**带定位信息**的错误（见 ``errors``）：
  截断 / 重复张量名 / 超长字段 / 偏移溢出。
- 分片模型：用 GGUF 自带的 ``split.count`` / ``split.no`` KV 作为分片成员
  判定，逐分片建 ``GgufView``，再由 ``build_sharded_view`` 合并成
  ``ShardedGgufView``（张量目录含分片归属）。
- 提供 ``TensorReader``：按需 mmap 只读字节块，不加载整张量。

公共入口：
    GgufView                 — 单分片只读视图。
    build_sharded_view(...)  — 多分片 / 多文件合并视图（主模型 + mtp sidecar 各一）。
"""
from __future__ import annotations

import mmap
import os
import struct
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from .errors import (
    GgufDuplicateTensorError,
    GgufFieldTooLargeError,
    GgufFormatError,
    GgufOffsetOverflowError,
    GgufTruncatedError,
)
from .spec import (
    GGML_TYPES,
    GGUF_MAGIC,
    GGUF_VERSION,
    VALUE_TYPES,
    tensor_nbytes,
    type_name,
)

# 解析期安全上限：超过即视为"超长字段"拒绝（防御损坏 / 构造攻击）。
MAX_STRING_BYTES = 4 * 1024 * 1024          # 单个字符串/键名最多 4 MiB
MAX_ARRAY_ELEMENTS = 50_000_000             # 数组最多 5000 万元素
MAX_ARRAY_BYTES = 512 * 1024 * 1024         # 数组最多 512 MiB 定长负载
MAX_N_DIMS = 8                              # GGML 张量最多 8 维


class _Reader:
    """只在文件元数据区顺序前进的只读游标。

    每次读都先校验剩余字节是否够，不够即抛 ``GgufTruncatedError`` 并带上
    文件偏移位置；所有读取都带 ``context`` 让错误信息可定位到字段/张量。
    """

    def __init__(self, mm, size: int, fname: str):
        self._mm = mm
        self._size = size
        self._fname = fname
        self.pos = 0

    def read(self, n: int, context: str) -> bytes:
        if n < 0:
            raise GgufFormatError(f"{self._fname}: 非法读取长度 {n} @ {self.pos} ({context})")
        end = self.pos + n
        if end > self._size:
            raise GgufTruncatedError(
                f"{self._fname}: 读取越界（头/键值/张量目录被截断）@ {self.pos} "
                f"需要 {n} 字节，文件仅剩 {self._size - self.pos} 字节（{context}）"
            )
        data = self._mm[self.pos:end]
        self.pos = end
        return data

    def u32(self, context: str) -> int:
        return struct.unpack("<I", self.read(4, context))[0]

    def u64(self, context: str) -> int:
        return struct.unpack("<Q", self.read(8, context))[0]


@dataclass
class TensorEntry:
    """张量目录里的一条只读记录（名字/类型/形状/偏移/分片归属）。"""

    name: str
    dims: List[int]                 # ne[0..n-1]
    type_id: int
    type: str                       # 类型名，如 "Q4_K"
    offset: int                     # 该张量在本分片数据区内的起始字节偏移
    nbytes: Optional[int]           # 估算字节数；类型未知时为 None
    shard: Optional[str] = None     # 分片文件名（合并视图里回填）
    shard_index: Optional[int] = None  # 分片序 split.no
    index_in_shard: int = 0         # 分片内张量目录序号

    @property
    def numel(self) -> int:
        n = 1
        for d in self.dims:
            n *= d
        return n


@dataclass
class GgufView:
    """单个 GGUF 文件的只读视图（不加载权重）。"""

    path: Path
    mm: mmap.mmap
    version: int
    n_tensors: int
    n_kv: int
    kv: Dict[str, object]
    tensors: List[TensorEntry]
    header_end: int                 # 头+KV+张量目录结束的绝对偏移
    data_offset: int                # 权重数据区起始绝对偏移（= header_end，按 GGUF 对齐）
    file_size: int
    shard_count: Optional[int]
    shard_no: Optional[int]
    overflow: List[Tuple[int, int, int]] = field(default_factory=list)  # (张量序号, 末尾, 文件大小)
    label: str = ""                       # 短标签（文件名），供 KV 摘要展示

    # ---- 只读访问 ---------------------------------------------------------

    def kv_get(self, key: str, default=None):
        """按键读 KV 值，不存在返回 default。"""
        return self.kv.get(key, default)

    def tensor(self, name: str) -> TensorEntry:
        """按名取张量目录项；不存在抛 ``KeyError``。"""
        idx = self._tensor_index.get(name)
        if idx is None:
            raise KeyError(f"{self.path.name}: 无张量 {name!r}")
        return self.tensors[idx]

    def type_counts(self) -> Dict[str, int]:
        """本视图按量化类型名的张量数分布。"""
        return dict(Counter(t.type for t in self.tensors))

    def layer_ids(self) -> List[int]:
        """从 ``blk.<i>.`` 命名解析出的层号集合（升序）。"""
        ids = set()
        for t in self.tensors:
            if t.name.startswith("blk."):
                head = t.name[4:].split(".", 1)[0]
                if head.isdigit():
                    ids.add(int(head))
        return sorted(ids)

    def read_bytes(self, abs_offset: int, n: int) -> bytes:
        """按绝对偏移读 n 字节（只读 mmap 切片，不落盘）。"""
        end = abs_offset + n
        if abs_offset < 0 or end > self.file_size:
            raise GgufOffsetOverflowError(
                f"{self.path.name}: 读取区间 [{abs_offset}, {end}) 越过文件末尾 {self.file_size}"
            )
        return self.mm[abs_offset:end]

    def close(self) -> None:
        try:
            self.mm.close()
        except (ValueError, BufferError):
            pass

    def __enter__(self) -> "GgufView":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    @property
    def _tensor_index(self) -> Dict[str, int]:
        return {t.name: i for i, t in enumerate(self.tensors)}


@dataclass
class TensorReader:
    """按需读取单个张量数据块的只读工具（不整表载入）。

    用法::

        tr = TensorReader(view, view.tensor("blk.0.attn_q.weight"))
        head = tr.read_elements(0, n=8, ggml_type="Q8_0")  # 只读前 8 个量化块
    """

    view: GgufView

    def read_block(self, entry: TensorEntry, block_index: int, block_bytes: int) -> bytes:
        """读第 block_index 个定长量化块（每块 block_bytes 字节）。"""
        start = entry.offset + block_index * block_bytes
        if start < 0 or start + block_bytes > self.view.file_size - self.view.data_offset:
            raise GgufOffsetOverflowError(
                f"{self.view.path.name}: 张量 {entry.name} 块 {block_index} 越出数据区末尾"
            )
        return self.view.read_bytes(self.view.data_offset + start, block_bytes)

    def read_elements(self, entry: TensorEntry, start_elem: int, n: int, ggml_type: str) -> bytes:
        """从 start_elem 起读 n 个元素的原始字节（步长由 ggml_type 决定）。

        步长信息（block_size/type_size）由调用方（D02 类型卡）给出；本类只
        负责按偏移切片并做边界检查，不解码。
        """
        from .spec import _BLOCK_TABLE  # 延迟导入避免循环
        block = _BLOCK_TABLE.get(_TYPE_ID_BY_NAME.get(ggml_type, -1))
        if block is None:
            raise GgufFormatError(f"未知量化类型 {ggml_type}，无法计算步长")
        block_size, type_size = block
        # 元素所在块的范围
        first_block = start_elem // block_size
        last_elem = start_elem + n - 1
        last_block = last_elem // block_size
        n_blocks = last_block - first_block + 1
        return self.read_block(entry, first_block, n_blocks * type_size)


# 名称 -> 类型码（read_elements 用），延迟构建。
_TYPE_ID_BY_NAME = {name: tid for tid, name in GGML_TYPES.items()}


@dataclass
class ShardedGgufView:
    """多分片 / 多文件的合并只读视图（张量目录含分片归属）。

    每个分片是一个 ``GgufView``；``tensors`` 汇总所有分片的张量目录项，
    每项带 ``shard`` / ``shard_index``。不提供权重数据读取（跨分片字节不连续），
    只服务于"目录/类型分布/层数/KV 摘要"这类结构需求。
    """

    label: str
    views: List[GgufView]
    tensors: List[TensorEntry]
    n_shards: int

    def type_counts(self) -> Dict[str, int]:
        return dict(Counter(t.type for t in self.tensors))

    def layer_ids(self) -> List[int]:
        ids = set()
        for t in self.tensors:
            if t.name.startswith("blk."):
                head = t.name[4:].split(".", 1)[0]
                if head.isdigit():
                    ids.add(int(head))
        return sorted(ids)

    def kv_summary(self) -> Dict[str, object]:
        """各分片 KV 摘要（架构 / 名称 / split / 关键超参）。"""
        out = []
        for v in self.views:
            out.append({
                "shard": v.path.name,
                "shard_no": v.shard_no,
                "shard_count": v.shard_count,
                "arch": v.kv_get("general.architecture"),
                "name": v.kv_get("general.name"),
                "n_tensors": v.n_tensors,
                "n_kv": v.n_kv,
            })
        return out

    def close(self) -> None:
        for v in self.views:
            v.close()


def _read_string(r: _Reader, context: str) -> str:
    n = r.u64(context)
    if n > MAX_STRING_BYTES:
        raise GgufFieldTooLargeError(
            f"{r._fname}: 超长字符串 @ {r.pos - 8}（{context}）声明 {n} 字节，超过上限 {MAX_STRING_BYTES}"
        )
    data = r.read(n, context)
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        # 用替换而不是崩溃：键名偶有非法字节时仍能让上层定位。
        return data.decode("utf-8", errors="replace")


def _read_plain(r: _Reader, vtype: int, context: str):
    name, fixed = VALUE_TYPES[vtype]
    if name == "u8":
        return r.read(1, context)[0]
    if name == "i8":
        return struct.unpack("<b", r.read(1, context))[0]
    if name == "u16":
        return struct.unpack("<H", r.read(2, context))[0]
    if name == "i16":
        return struct.unpack("<h", r.read(2, context))[0]
    if name == "u32":
        return struct.unpack("<I", r.read(4, context))[0]
    if name == "i32":
        return struct.unpack("<i", r.read(4, context))[0]
    if name == "f32":
        return struct.unpack("<f", r.read(4, context))[0]
    if name == "bool":
        return r.read(1, context)[0] != 0
    if name == "u64":
        return struct.unpack("<Q", r.read(8, context))[0]
    if name == "i64":
        return struct.unpack("<q", r.read(8, context))[0]
    if name == "f64":
        return struct.unpack("<d", r.read(8, context))[0]
    raise GgufFormatError(f"{r._fname}: 未知值类型码 {vtype} @ {r.pos}（{context}）")


def _read_value(r: _Reader, vtype: int, context: str):
    name, _ = VALUE_TYPES[vtype]
    if name == "str":
        return _read_string(r, context)
    if name == "arr":
        et = r.u32(context)
        if et not in VALUE_TYPES:
            raise GgufFormatError(f"{r._fname}: 未知数组元素类型码 {et} @ {r.pos}（{context}）")
        n = r.u64(context)
        if n > MAX_ARRAY_ELEMENTS:
            raise GgufFieldTooLargeError(
                f"{r._fname}: 超长数组 @ {r.pos - 8}（{context}）声明 {n} 个元素，超过上限 {MAX_ARRAY_ELEMENTS}"
            )
        et_name, et_fixed = VALUE_TYPES[et]
        # 对定长标量数组做一次字节预算，避免超大 n 把元数据区读爆。
        if et_fixed > 0 and n > MAX_ARRAY_BYTES // et_fixed:
            raise GgufFieldTooLargeError(
                f"{r._fname}: 超长数组 @ {r.pos - 8}（{context}）{n}×{et_fixed}B 超过 {MAX_ARRAY_BYTES} 字节预算"
            )
        if et_name == "str":
            return [_read_string(r, f"{context}[{i}]") for i in range(n)]
        return [_read_plain(r, et, f"{context}[{i}]") for i in range(n)]
    return _read_plain(r, vtype, context)


def _parse(path: Path) -> GgufView:
    """解析单个 GGUF 文件头/KV/张量目录，做四类拒绝校验，返回只读视图。"""
    path = Path(path)
    file_size = path.stat().st_size
    f = open(path, "rb")
    mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
    try:
        r = _Reader(mm, file_size, path.name)

        magic = r.read(4, "magic")
        if magic != GGUF_MAGIC:
            raise GgufFormatError(f"{path.name}: magic 不是 GGUF（{magic!r}）@ 0")
        version = r.u32("version")
        if version != GGUF_VERSION:
            raise GgufFormatError(f"{path.name}: 不支持的 GGUF 版本 {version} @ 4")
        n_tensors = r.u64("tensor_count")
        n_kv = r.u64("kv_count")

        kv: Dict[str, object] = {}
        for _ in range(n_kv):
            key = _read_string(r, "kv.key")
            vtype = r.u32("kv.type")
            if vtype not in VALUE_TYPES:
                raise GgufFormatError(
                    f"{path.name}: 未知 KV 类型码 {vtype} @ {r.pos - 4}（键 {key!r}）"
                )
            kv[key] = _read_value(r, vtype, f"kv[{key!r}]")

        tensors: List[TensorEntry] = []
        seen: Dict[str, int] = {}
        for i in range(n_tensors):
            name = _read_string(r, f"tensor[{i}].name")
            n_dims = r.u32(f"tensor[{i}].n_dims")
            if n_dims > MAX_N_DIMS:
                raise GgufFormatError(
                    f"{path.name}: 张量 {name} 维度数 {n_dims} 超过上限 {MAX_N_DIMS}"
                )
            dims = [r.u64(f"tensor[{i}].dim") for _ in range(n_dims)]
            ttype = r.u32(f"tensor[{i}].type")
            if ttype not in GGML_TYPES:
                raise GgufFormatError(
                    f"{path.name}: 张量 {name} 未知 GGML 类型码 {ttype} @ {r.pos - 4}"
                )
            offset = r.u64(f"tensor[{i}].offset")
            if name in seen:
                raise GgufDuplicateTensorError(
                    f"{path.name}: 张量名重复 {name!r}（首次在索引 {seen[name]}，重复在索引 {i}）"
                )
            seen[name] = i
            nbytes = tensor_nbytes(dims, ttype)
            tensors.append(TensorEntry(
                name=name, dims=dims, type_id=ttype, type=type_name(ttype),
                offset=offset, nbytes=nbytes, index_in_shard=i,
            ))

        header_end = r.pos

        # 偏移溢出校验：每个已知大小的张量，offset+nbytes 不得越过文件末尾。
        # 有任一越界即拒绝（D01 专属验收之一），错误信息含张量名与偏移值。
        overflow: List[Tuple[int, int, int]] = []
        for t in tensors:
            if t.nbytes is None:
                continue
            end = t.offset + t.nbytes
            if end > file_size - header_end:
                overflow.append((t.index_in_shard, header_end + end, file_size))
                raise GgufOffsetOverflowError(
                    f"{path.name}: 张量 {t.name} 偏移溢出 @ 目录索引 {t.index_in_shard} "
                    f"offset={t.offset} + nbytes={t.nbytes} = {end}，"
                    f"越过所属分片文件末尾（数据区可用 {file_size - header_end} 字节，文件共 {file_size} 字节）"
                )

        shard_count = kv.get("split.count")
        shard_no = kv.get("split.no")

        # data_offset 说明（N3）：GGUF 规范允许在张量目录之后、数据区之前插入
        # general.alignment 字节的对齐填充；本视图不做这段 padding——直接把
        # data_offset 记到 header_end（张量目录末尾）。原因：①只读视图只做目录/
        # 类型/层数这类结构统计，不解释权重；②真模型的张量 offset 是转换器按
        # 实际（含 padding）布局写好的绝对值，按它算 end<=file_size 的越界判断仍
        # 精确；③若后续读取层（D05 lookup 等）要按张量取数，应在那里按
        # general.alignment 处理 base offset，而不是在目录视图里假设无 padding。
        return GgufView(
            path=path, mm=mm, version=version, n_tensors=n_tensors, n_kv=n_kv,
            kv=kv, tensors=tensors, header_end=header_end, data_offset=header_end,
            file_size=file_size,
            shard_count=int(shard_count) if shard_count is not None else None,
            shard_no=int(shard_no) if shard_no is not None else None,
            overflow=overflow, label=path.name,
        )
    except Exception:
        mm.close()
        f.close()
        raise
    else:
        f.close()  # mmap 保持打开，文件句柄可关


def _is_split_shard(view: GgufView) -> bool:
    return view.shard_count is not None and view.shard_count > 1


def build_sharded_view(paths, label: str = "model") -> ShardedGgufView:
    """把一个模型的所有分片文件合并成一个 ``ShardedGgufView``。

    参数：
        paths — 该模型的 GGUF 文件路径列表（主模型三分片，或 mtp sidecar 单文件）。
        label — 视图标签（如 "main" / "mtp"）。

    规则：
    - 若某个文件自报 ``split.count>1``，则按 ``split.no`` 排序并认定它们是
      同一个分片模型的成员；否则每个文件各自独立（单分片模型）。
    - 分片完整性校验（N2）：同一组内 split.count 必须等于该组实际文件数、
      split.no 无重复、且编号集合恰好等于 ``range(0, count)``；任一不满足
      即抛 ``GgufFormatError`` 并带可定位信息（哪些编号缺/重/多）。
    - 跨文件重复张量名一律拒绝（合并视图要求张量名唯一）。
    返回：``ShardedGgufView``，``tensors`` 各项带 ``shard`` / ``shard_index``。
    """
    views = [_parse(Path(p)) for p in paths]

    # 分组：split.count>1 的按 split.no 排序归为一组；其余各自一组。
    grouped: Dict[int, List[GgufView]] = {}
    singles: List[GgufView] = []
    for v in views:
        if _is_split_shard(v):
            grouped.setdefault(v.shard_count, []).append(v)
        else:
            singles.append(v)

    ordered: List[GgufView] = []
    for count, members in grouped.items():
        # N2：分片完整性校验。count 必须与实际文件数一致，编号必须恰好覆盖
        # 0..count-1（无重复、无跳号、无越界）。
        nos = [m.shard_no for m in members]
        if len(members) != count:
            raise GgufFormatError(
                f"{label}: 分片数不符——split.count={count}，但实到 {len(members)} 个分片 "
                f"（编号 {sorted(n for n in nos if n is not None)}）"
            )
        if len(set(nos)) != len(nos):
            raise GgufFormatError(
                f"{label}: split.no 重复——split.count={count}，编号 {sorted(n for n in nos if n is not None)} 有重复"
            )
        expected = set(range(count))
        got = set(n for n in nos if n is not None)
        if got != expected:
            missing = sorted(expected - got)
            extra = sorted(got - expected)
            raise GgufFormatError(
                f"{label}: split.no 编号不连续——split.count={count}，缺失 {missing}，多余 {extra}"
            )
        members.sort(key=lambda x: (x.shard_no if x.shard_no is not None else 0))
        ordered.extend(members)
    ordered.extend(singles)

    merged: List[TensorEntry] = []
    seen: Dict[str, str] = {}
    for v in ordered:
        for t in v.tensors:
            if t.name in seen:
                raise GgufDuplicateTensorError(
                    f"{label}: 张量名跨分片重复 {t.name!r}（分片 {seen[t.name]} 与 {v.path.name}）"
                )
            seen[t.name] = v.path.name
            t.shard = v.path.name
            t.shard_index = v.shard_no
            merged.append(t)

    return ShardedGgufView(label=label, views=views, tensors=merged, n_shards=len(views))
