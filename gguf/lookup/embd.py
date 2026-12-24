"""输入嵌入表 ``token_embd.weight`` 按行取数（卡 D05，实例 A）。

用途：给定 token id，从 GGUF 的输入嵌入表里取出该 token 那一行
（``n_embd`` 个 float 值）。

取数口径（与 D01 只读视图、D02 的解码器对齐）：

- **数据区起点**：GGUF 允许在张量目录之后、数据区之前插入对齐填充。D01 的
  ``GgufView.data_offset`` 记的是张量目录末尾（未对齐），D01 的注释已把这段
  base offset 留给本卡：这里按 ``general.alignment``（缺省 32）把
  ``data_offset`` 向上取整，得到张量数据的真正起点。
- **行定位**：``abs = base + entry.offset + token_id * row_bytes``，
  其中 ``row_bytes = entry.nbytes / n_vocab``（除不尽即报错，不做猜测）。
- **解码**：按张量的量化类型分派——只把该行的字节交给对应的解码器
  （Q8_0 → ``dequantize_row_q8_0``，Q4_1 → ``dequantize_row_q4_1``，均见 D02）
  解成 float；全表既不读入、也不分配浮点副本。

支持的量化类型（按 ``entry.type_id`` 分派，其余类型一律拒绝）：

- **Q8_0**（type_id 8）：每块 32 元素 / 34 字节，线性 ``v = qs[i] · d``。
- **Q4_1**（type_id 3）：每块 32 元素 / 20 字节（fp16 ``d`` + fp16 ``m`` +
  16 字节 nibble），线性乘加 ``v = nibble · d + m``。小模型
  MNN-Pocket-0.3B 的输入嵌入表就是这一种。

失败方式：

- ``GgufLookupError`` —— 输入非法（``token_id`` 不是整数 / 越界）或布局不自洽
  （行宽除不尽、量化类型不是 Q8_0 / Q4_1、行内元素数不是块大小的整数倍、
  行宽与块布局不自洽、视图里没有该张量）。错误信息带 ``token_id`` 与合法
  行号范围。
- ``GgufOffsetOverflowError``（D01）—— 该行的绝对区间越过文件末尾（文件被截断）。

副作用：无。不写文件、不联网、不改视图状态；只读视图的 mmap 切片。
"""
from __future__ import annotations

from typing import List

from ..types.q4_1 import (
    Q4_1_BLOCK_ELEMS,
    Q4_1_BLOCK_SIZE,
    dequantize_row_q4_1,
)
from ..types.q8_0 import Q8_0_BLOCK_ELEMS, Q8_0_BLOCK_SIZE, dequantize_row_q8_0
from ..view import GgufView, TensorEntry
from .errors import GgufLookupError

# GGUF 缺省对齐（与官方 gguf.py / llama.cpp 一致：general.alignment 缺省 32）。
DEFAULT_ALIGNMENT = 32

# 输入嵌入表在本卡的张量名（Qwen4-35B-A3B 主模型里为 token_embd.weight）。
TOKEN_EMBD_NAME = "token_embd.weight"

# Q8_0 的 GGML 类型码（与 gguf/spec.py 的 GGML_TYPES 对齐）。
_Q8_0_TYPE_ID = 8

# Q4_1 的 GGML 类型码（与 gguf/spec.py 的 GGML_TYPES 对齐；D02 已对过
# llama.cpp 的 dequantize_row_q4_1）。
_Q4_1_TYPE_ID = 3

# 支持的量化类型（按 entry.type_id 分派）：Q8_0 与 Q4_1 的块元素数都是 32，
# 但块字节数不同（Q8_0 34 字节、Q4_1 20 字节），行宽自洽性校验按各自的
# 块布局算；其余类型一律拒绝。


def tensor_data_base(view: GgufView) -> int:
    """返回该分片张量数据区的起始绝对偏移（已按对齐规则向上取整）。

    参数：
        view — 单分片只读视图（``gguf.view.GgufView``）。

    返回：
        数据区起点绝对偏移 = ``align_up(view.data_offset, alignment)``，
        其中 ``alignment`` 取 ``general.alignment``（缺省 32；取值非法时也
        回落到 32）。

    失败方式：不抛异常（对齐值非法时按 32 处理）。

    副作用：无。
    """
    align = view.kv_get("general.alignment")
    if isinstance(align, bool) or not isinstance(align, int) or align <= 0:
        align = DEFAULT_ALIGNMENT
    base = int(view.data_offset)
    return ((base + align - 1) // align) * align


def lookup_token_embedding(view: GgufView, token_id: int) -> List[float]:
    """取出输入嵌入表里 ``token_id`` 那一行的解码值。

    参数：
        view    — 持有该表的**单个分片**视图（``gguf.view.GgufView``）。
        token_id — 行号（token id），整数，合法范围 ``[0, n_vocab)``。

    返回：
        长度 ``n_embd`` 的 ``list[float]``：该行的量化字节按张量类型解码后的
        值（Q8_0 或 Q4_1）。只读该行字节，不读整表、不分配整表浮点副本。

    失败方式：
        ``GgufLookupError`` —— ``token_id`` 不是整数（``bool`` 也不算）、越界、
        视图里没有 ``token_embd.weight``、张量类型不是 Q8_0 / Q4_1、字节数
        除不尽行数（行宽无法确定）、行内元素数不是对应块大小的整数倍、
        行宽与块布局不自洽。
        ``GgufOffsetOverflowError``（D01）—— 该行绝对区间越过文件末尾。

    副作用：无。
    """
    entry = _token_embd_entry(view)
    n_embd, n_vocab = _shape(entry, view)
    _check_token_id(token_id, n_vocab, view)

    if entry.type_id == _Q8_0_TYPE_ID:
        return _lookup_q8_0_row(view, entry, n_embd, n_vocab, token_id)
    if entry.type_id == _Q4_1_TYPE_ID:
        return _lookup_q4_1_row(view, entry, n_embd, n_vocab, token_id)
    raise GgufLookupError(
        f"{view.path.name}: 张量 {TOKEN_EMBD_NAME} 的量化类型是 "
        f"{entry.type}（type_id={entry.type_id}），本实例只支持 Q8_0、Q4_1"
    )


def _lookup_q8_0_row(view: GgufView, entry: TensorEntry, n_embd: int,
                     n_vocab: int, token_id: int) -> List[float]:
    """Q8_0 路径：按 D05 原口径取一行并解码（行为与报错文案不变）。"""
    nbytes = entry.nbytes
    if nbytes is None:
        raise GgufLookupError(
            f"{view.path.name}: 张量 {TOKEN_EMBD_NAME} 的字节数未知（类型 "
            f"{entry.type} 未登记在估算表里），行宽无法确定"
        )
    if nbytes % n_vocab != 0:
        raise GgufLookupError(
            f"{view.path.name}: 张量 {TOKEN_EMBD_NAME} 字节数 {nbytes} 除不尽行数 "
            f"{n_vocab}，行宽无法确定"
        )
    row_bytes = nbytes // n_vocab

    # Q8_0 每行按块（32 元素）对齐：行内元素数必须是块大小的整数倍，否则
    # 行内布局与 ggml 的行布局不一致，读取结果不可信。
    if n_embd % Q8_0_BLOCK_ELEMS != 0:
        raise GgufLookupError(
            f"{view.path.name}: 张量 {TOKEN_EMBD_NAME} 行内元素数 {n_embd} 不是 "
            f"Q8_0 块大小 {Q8_0_BLOCK_ELEMS} 的整数倍，行布局不自洽"
        )
    expect_row_bytes = (n_embd // Q8_0_BLOCK_ELEMS) * Q8_0_BLOCK_SIZE
    if row_bytes != expect_row_bytes:
        raise GgufLookupError(
            f"{view.path.name}: 张量 {TOKEN_EMBD_NAME} 行宽 {row_bytes} 字节与行内 "
            f"元素数 {n_embd} 不自洽（按 Q8_0 块布局应为 {expect_row_bytes} 字节）"
        )

    base = tensor_data_base(view)
    abs_offset = base + entry.offset + token_id * row_bytes
    raw = view.read_bytes(abs_offset, row_bytes)
    return dequantize_row_q8_0(raw, n_embd)


def _lookup_q4_1_row(view: GgufView, entry: TensorEntry, n_embd: int,
                     n_vocab: int, token_id: int) -> List[float]:
    """Q4_1 路径：行布局自洽性校验后，只读该行字节交给 Q4_1 解码器。

    行宽口径与 Q8_0 路径一致，只是块布局换成 Q4_1 的 32 元素 / 20 字节：
    行内元素数必须是 32 的整数倍；按块布局推出的行宽（``n_embd/32*20``）
    必须等于「张量字节数 ÷ 行数」推出的行宽。
    """
    nbytes = entry.nbytes
    if nbytes is None:
        raise GgufLookupError(
            f"{view.path.name}: 张量 {TOKEN_EMBD_NAME} 的字节数未知（类型 "
            f"{entry.type} 未登记在估算表里），行宽无法确定"
        )
    if nbytes % n_vocab != 0:
        raise GgufLookupError(
            f"{view.path.name}: 张量 {TOKEN_EMBD_NAME} 字节数 {nbytes} 除不尽行数 "
            f"{n_vocab}，行宽无法确定"
        )
    row_bytes = nbytes // n_vocab

    # Q4_1 每行同样按块（32 元素）对齐：行内元素数必须是块大小的整数倍，
    # 否则行内布局与 ggml 的行布局不一致，读取结果不可信。
    if n_embd % Q4_1_BLOCK_ELEMS != 0:
        raise GgufLookupError(
            f"{view.path.name}: 张量 {TOKEN_EMBD_NAME} 行内元素数 {n_embd} 不是 "
            f"Q4_1 块大小 {Q4_1_BLOCK_ELEMS} 的整数倍，行布局不自洽"
        )
    expect_row_bytes = (n_embd // Q4_1_BLOCK_ELEMS) * Q4_1_BLOCK_SIZE
    if row_bytes != expect_row_bytes:
        raise GgufLookupError(
            f"{view.path.name}: 张量 {TOKEN_EMBD_NAME} 行宽 {row_bytes} 字节与行内 "
            f"元素数 {n_embd} 不自洽（按 Q4_1 块布局应为 {expect_row_bytes} 字节）"
        )

    base = tensor_data_base(view)
    abs_offset = base + entry.offset + token_id * row_bytes
    raw = view.read_bytes(abs_offset, row_bytes)
    return dequantize_row_q4_1(raw, n_embd)


def _token_embd_entry(view: GgufView) -> TensorEntry:
    """取 ``token_embd.weight`` 的目录项；没有则报 ``GgufLookupError``。"""
    try:
        return view.tensor(TOKEN_EMBD_NAME)
    except KeyError as exc:
        raise GgufLookupError(
            f"{view.path.name}: 视图里没有张量 {TOKEN_EMBD_NAME!r}"
            f"（按行取数需要该张量）"
        ) from exc


def _shape(entry: TensorEntry, view: GgufView):
    """从目录项取 ``(n_embd, n_vocab)``；维度不足即报 ``GgufLookupError``。"""
    dims = list(entry.dims)
    if len(dims) < 2:
        raise GgufLookupError(
            f"{view.path.name}: 张量 {TOKEN_EMBD_NAME} 的维度只有 {dims}，"
            f"取行需要至少两维（行内元素数、行数）"
        )
    n_embd = int(dims[0])
    n_vocab = int(dims[1])
    if n_embd <= 0 or n_vocab <= 0:
        raise GgufLookupError(
            f"{view.path.name}: 张量 {TOKEN_EMBD_NAME} 的维度 {dims} 非法"
            f"（行内元素数 {n_embd}、行数 {n_vocab} 必须为正）"
        )
    return n_embd, n_vocab


def _check_token_id(token_id, n_vocab: int, view: GgufView) -> None:
    """校验 token id：必须是整数且落在 ``[0, n_vocab)``。"""
    if isinstance(token_id, bool) or not isinstance(token_id, int):
        raise GgufLookupError(
            f"{view.path.name}: 张量 {TOKEN_EMBD_NAME} 的 token_id 必须是整数，"
            f"实际是 {token_id!r}（合法范围 [0, {n_vocab})）"
        )
    if token_id < 0 or token_id >= n_vocab:
        raise GgufLookupError(
            f"{view.path.name}: 张量 {TOKEN_EMBD_NAME} 的 token_id={token_id} 越界"
            f"（合法范围 [0, {n_vocab})，行数 n_vocab={n_vocab}）"
        )
