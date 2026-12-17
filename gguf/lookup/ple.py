"""PLE 表 ``per_layer_token_embd.weight`` 按行取数（卡 D05，实例 PLE）。

用途：给定行号参数，从 GGUF 的 PLE 表里取出该行的 ``n_embd`` 个解码值。
Qwen4-35B-A3B 主模型里该表为 ``per_layer_token_embd.weight``：IQ4_NL、
``dims = [128, 160003584]``，每行 4 个 18 字节块 = 72 字节。

行号与 token id 的对应关系（照本机源码写，不编）：

权威源 ``/Users/good/local-ai/runtime/strata/install/third_party/llama.cpp/src/models/qwen4exp.cpp``：

- ``build_inp_ple``（1185–1201 行）：行索引张量 ``rows`` 是 1 维 I32 输入，
  共 ``n_heads * n_tokens`` 个（1193 行 ``ggml_new_tensor_1d(ctx0,
  GGML_TYPE_I32, n_heads * n_tokens)``、1194 行 ``ggml_set_input``），
  随后 1199 行 ``ggml_get_rows(ctx0, model.per_layer_tok_embd, rows)``
  按 ``rows`` 逐行取数，再 reshape 成 ``[ple_head_dim * n_heads, n_tokens]``。
- ``rows`` 的值**不是直接用 token id**：由 ``llm_graph_input_ple::set_input``
  （1066–1122 行）在运行时填入——每个 token 取「当前 token（图像输入时用
  图像占位 token 或 EOS 兜底，1077–1084 行）+ KV 缓存里往前 n_gram-1 个
  前驱」的 n-gram 窗口（1101–1110 行，遇 EOS 或序列边界截断），再按
  ``mixed = ctx[0]*ple_layer_multipliers[0] XOR ctx[j]*ple_layer_multipliers[j]``
  混合（1113–1117 行），每头 ``row = mixed % ple_head_vocab_sizes[h] +
  ple_head_offsets[h]``（1120–1121 行）。
- 因此本函数的参数叫 **``row_index``**：它是已经按上述模型图规则算出的
  **行号**，不是原始 token id。传 token id 会静默取错行（只要它碰巧落在
  ``[0, 行数)`` 内就没有任何报错）——所以参数按行号命名，由调用方按模型图
  规则算好传入；本函数不重算 n-gram 混合哈希，只按行号取数。

分片的找法（与 ``embd.py`` 同一约定）：模型分片后，调用方自己找持有该表的
那个分片——逐分片打开 D01 只读视图，``view.tensor(PER_LAYER_TOKEN_EMBD_NAME)``
不抛 ``KeyError`` 的那个就是要传进来的 ``view``；Qwen4-35B-A3B 主模型里该表
在 ``00002-of-00003`` 分片。

取数口径（与同门类 ``embd.py``、D01 只读视图对齐）：

- **数据区起点**：直接复用 ``embd.tensor_data_base``（不另抄一份）：GGUF 允许
  在张量目录之后、数据区之前插入对齐填充，D01 的 ``GgufView.data_offset``
  记的是未对齐的目录末尾，这里按 ``general.alignment``（缺省 32）向上取整。
- **行定位**：``abs = base + entry.offset + row_index * row_bytes``。
- **行宽**：``row_bytes = nbytes / 行数``（除不尽即报错），且必须等于
  ``n_embd / 32 * 18``（IQ4_NL 每块 32 元素 / 18 字节）。
- **解码**：只把该行字节交给 ``dequantize_row_iq4_nl``（D02）；全表既不读入、
  也不分配浮点副本。

失败方式：

- ``GgufLookupError`` —— 输入非法（``row_index`` 不是整数 / ``bool`` / 越界）
  或布局不自洽（量化类型不是 IQ4_NL、``n_embd`` 不是 32 的倍数、字节数除不尽
  行数、行宽与块布局不符、视图里没有该张量）。错误信息带 ``row_index`` 与
  合法行号范围。
- ``GgufOffsetOverflowError``（D01）—— 该行的绝对区间越过文件末尾
  （文件被截断）。

副作用：无。不写文件、不联网、不改视图状态；只读视图的 mmap 切片。
"""
from __future__ import annotations

from typing import List

from ..types.iq4_nl import (
    IQ4_NL_BLOCK_ELEMS,
    IQ4_NL_BLOCK_SIZE,
    IQ4_NL_TYPE_ID,
    dequantize_row_iq4_nl,
)
from ..view import GgufView, TensorEntry
from .embd import tensor_data_base
from .errors import GgufLookupError

# PLE 表在本卡的张量名（Qwen4-35B-A3B 主模型里为 per_layer_token_embd.weight）。
PER_LAYER_TOKEN_EMBD_NAME = "per_layer_token_embd.weight"


def lookup_ple_embedding(view: GgufView, row_index: int) -> List[float]:
    """取出 PLE 表里 ``row_index``（行号）那一行的解码值。

    参数：
        view      — 持有该表的**单个分片**视图（``gguf.view.GgufView``）。
                    分片找法见模块 docstring（逐分片试 ``view.tensor``）。
        row_index — 行号，不是原始 token id。按 qwen4exp.cpp ``build_inp_ple`` /
                    ``llm_graph_input_ple::set_input`` 的口径（见模块 docstring，
                    1066–1122、1185–1201 行），模型图里的行号由 token id 经
                    n-gram 混合哈希取模加偏移算出；直接传 token id 会静默取错
                    行（落在 ``[0, 行数)`` 内不报错），所以参数按行号命名。
                    本函数不重算该哈希，只把传入值当行号用。合法范围
                    ``[0, 行数)``，行数 = ``dims[1]``（主模型 160003584）。

    返回：
        长度 ``n_embd`` 的 ``list[float]``：该行 IQ4_NL 量化字节解码后的值。
        只读该行字节（主模型 72 字节），不读整表、不分配整表浮点副本。

    失败方式：
        ``GgufLookupError`` —— ``row_index`` 不是整数（``bool`` 也不算）、越界、
        视图里没有 ``per_layer_token_embd.weight``、张量类型不是 IQ4_NL、
        字节数除不尽行数、行内元素数不是 32 的倍数、行宽与 IQ4_NL 块布局
        不自洽。``GgufOffsetOverflowError``（D01）—— 该行绝对区间越过文件末尾。

    副作用：无。
    """
    entry = _ple_entry(view)
    n_embd, n_rows = _shape(entry, view)
    _check_row_index(row_index, n_rows, view)

    if entry.type_id != IQ4_NL_TYPE_ID:
        raise GgufLookupError(
            f"{view.path.name}: 张量 {PER_LAYER_TOKEN_EMBD_NAME} 的量化类型是 "
            f"{entry.type}（type_id={entry.type_id}），本实例只支持 IQ4_NL"
        )

    nbytes = entry.nbytes
    if nbytes is None:
        raise GgufLookupError(
            f"{view.path.name}: 张量 {PER_LAYER_TOKEN_EMBD_NAME} 的字节数未知"
            f"（类型 {entry.type} 未登记在估算表里），行宽无法确定"
        )
    if nbytes % n_rows != 0:
        raise GgufLookupError(
            f"{view.path.name}: 张量 {PER_LAYER_TOKEN_EMBD_NAME} 字节数 {nbytes} "
            f"除不尽行数 {n_rows}，行宽无法确定"
        )
    row_bytes = nbytes // n_rows

    # IQ4_NL 每行按块（32 元素）对齐：行内元素数必须是块大小的整数倍，否则
    # 行内布局与 ggml 的行布局不一致，读取结果不可信。
    if n_embd % IQ4_NL_BLOCK_ELEMS != 0:
        raise GgufLookupError(
            f"{view.path.name}: 张量 {PER_LAYER_TOKEN_EMBD_NAME} 行内元素数 "
            f"{n_embd} 不是 IQ4_NL 块大小 {IQ4_NL_BLOCK_ELEMS} 的整数倍，"
            f"行布局不自洽"
        )
    expect_row_bytes = (n_embd // IQ4_NL_BLOCK_ELEMS) * IQ4_NL_BLOCK_SIZE
    if row_bytes != expect_row_bytes:
        raise GgufLookupError(
            f"{view.path.name}: 张量 {PER_LAYER_TOKEN_EMBD_NAME} 行宽 {row_bytes} "
            f"字节与行内元素数 {n_embd} 不自洽（按 IQ4_NL 块布局应为 "
            f"{expect_row_bytes} 字节）"
        )

    base = tensor_data_base(view)
    abs_offset = base + entry.offset + row_index * row_bytes
    raw = view.read_bytes(abs_offset, row_bytes)
    return dequantize_row_iq4_nl(raw, n_embd)


def _ple_entry(view: GgufView) -> TensorEntry:
    """取 ``per_layer_token_embd.weight`` 的目录项；没有则报 ``GgufLookupError``。"""
    try:
        return view.tensor(PER_LAYER_TOKEN_EMBD_NAME)
    except KeyError as exc:
        raise GgufLookupError(
            f"{view.path.name}: 视图里没有张量 {PER_LAYER_TOKEN_EMBD_NAME!r}"
            f"（按行取数需要该张量）"
        ) from exc


def _shape(entry: TensorEntry, view: GgufView):
    """从目录项取 ``(n_embd, 行数)``；维度不足即报 ``GgufLookupError``。"""
    dims = list(entry.dims)
    if len(dims) < 2:
        raise GgufLookupError(
            f"{view.path.name}: 张量 {PER_LAYER_TOKEN_EMBD_NAME} 的维度只有 "
            f"{dims}，取行需要至少两维（行内元素数、行数）"
        )
    n_embd = int(dims[0])
    n_rows = int(dims[1])
    if n_embd <= 0 or n_rows <= 0:
        raise GgufLookupError(
            f"{view.path.name}: 张量 {PER_LAYER_TOKEN_EMBD_NAME} 的维度 {dims} "
            f"非法（行内元素数 {n_embd}、行数 {n_rows} 必须为正）"
        )
    return n_embd, n_rows


def _check_row_index(row_index, n_rows: int, view: GgufView) -> None:
    """校验行号：必须是整数（``bool`` 不算）且落在 ``[0, n_rows)``。"""
    if isinstance(row_index, bool) or not isinstance(row_index, int):
        raise GgufLookupError(
            f"{view.path.name}: 张量 {PER_LAYER_TOKEN_EMBD_NAME} 的 row_index "
            f"必须是整数（模型图算好的行号，不是原始 token id），"
            f"实际是 {row_index!r}（合法范围 [0, {n_rows})）"
        )
    if row_index < 0 or row_index >= n_rows:
        raise GgufLookupError(
            f"{view.path.name}: 张量 {PER_LAYER_TOKEN_EMBD_NAME} 的 "
            f"row_index={row_index} 越界（合法范围 [0, {n_rows})，"
            f"行数 n_rows={n_rows}）"
        )
