"""D05 PLE 表按行取数的测试（``gguf/lookup/ple.py``）。

验收线（参照必须独立：期望由测试自己算，不调用被测实现生成）：

1. **首行 / 末行 / 中间行对照** —— 按 IQ4_NL 块布局手算
   ``y[j] = d * LUT[qs[j] & 0xf]``、``y[j+16] = d * LUT[qs[j] >> 4]``，
   LUT 由测试自抄（ggml-common.h kvalues_iq4nl），fp16 标度用 ``struct '<e'``
   解；不引用被测模块的任何解码函数。``dims [32, N]`` 与 ``[128, N]`` 各一份；
   相邻两行内容不同（抓行步长差一）；四种 ``d`` 取值（含负 ``d``、很小的 ``d``）。
2. **对齐口径** —— 目录末尾刻意不对齐（默认 32，或 ``general.alignment=64``），
   数据真正落在对齐后的起点上；若实现按未对齐 ``data_offset`` 取数，取到的
   将是填充字节，值对照必然失败。
3. **非法输入** —— ``row_index``（行号；旧参数名 token_id，真实语义是模型图
   算好的行号而非原始 token id）为 bool / float / 负数 / 等于行数 / 极大值；
   张量不存在；同名张量但类型是 Q8_0；nbytes 除不尽行数；n_embd 不是 32 的
   倍数；文件截断导致该行越界（``GgufOffsetOverflowError``）。
4. **只读一行** —— monkeypatch 统计 ``view.read_bytes`` 的调用与字节数
   （[128, N] 表应恰为一次 72 字节）；``tracemalloc`` 量峰值分配，远小于整表。

真模型抽查由 ``D05_RUN_REAL=1`` 门控（需要多 GB 模型文件，默认不跑）：
期望不走视图、不调被测解码器——用 ``f.seek`` 直接从 00002 分片读 72 字节，
按测试自抄的 LUT 手算；另有官方对拍一条（numpy + 官方 gguf-py 的
``IQ4_NL`` 解同一行比对，缺 numpy 或官方实现时显式跳过）。
"""
from __future__ import annotations

import os
import struct
import sys
import tracemalloc
from pathlib import Path

import pytest

from gguf.errors import GgufOffsetOverflowError
from gguf.lookup.errors import GgufLookupError
from gguf.lookup.ple import (
    PER_LAYER_TOKEN_EMBD_NAME,
    lookup_ple_embedding,
    tensor_data_base,
)

# ---------------------------------------------------------------------------
# 合成 GGUF（纯标准库，按 GGUF v3 小端布局手工拼字节）
# ---------------------------------------------------------------------------

GGUF_MAGIC = b"GGUF"
GGUF_VERSION = 3
TYPE_U32 = 4                    # GGUF 值类型码：uint32
TYPE_STR = 8                    # GGUF 值类型码：string
GGML_TYPE_IQ4_NL = 20           # GGML 类型码：IQ4_NL
GGML_TYPE_Q8_0 = 8              # GGML 类型码：Q8_0
GGML_TYPE_F32 = 0               # GGML 类型码：F32
IQ4_BLOCK_ELEMS = 32            # IQ4_NL 每块元素数
IQ4_BLOCK_BYTES = 18            # IQ4_NL 每块字节数（fp16 标度 2B + 16 字节 nibble）
Q8_0_ROW_BYTES = 34             # Q8_0 每块字节数（fp16 标度 2B + 32 个 int8）

# 测试自抄的 LUT（ggml-common.h kvalues_iq4nl，16 项；与被测模块无引用关系）。
KVALUES_IQ4NL = (
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
)

# 行标度池：四种 d 取值，全部可被 fp16 精确表示——
# 1.0 正常、-3.5 负、6.103515625e-05 = 2^-14（最小正规数，很小）、
# 5.960464477539063e-08 = 2^-24（fp16 最小次正规数，更小）。
D_POOL = (1.0, -3.5, 6.103515625e-05, 5.960464477539063e-08)


def _align_up(x: int, a: int) -> int:
    return ((x + a - 1) // a) * a


def _kv_u32(key: str, value: int) -> bytes:
    kb = key.encode("utf-8")
    return struct.pack("<Q", len(kb)) + kb + struct.pack("<I", TYPE_U32) + struct.pack("<I", value)


def _kv_str(key: str, value: str) -> bytes:
    kb = key.encode("utf-8")
    vb = value.encode("utf-8")
    return (
        struct.pack("<Q", len(kb)) + kb + struct.pack("<I", TYPE_STR)
        + struct.pack("<Q", len(vb)) + vb
    )


def _ple_row_bytes(n_embd: int, row_index: int) -> bytes:
    """造一行 IQ4_NL 量化字节：每块 fp16 标度 + 16 字节 nibble 载荷。

    标度从 D_POOL 里按 (row, block) 取，四种 d 都会用到；nibble 字节按行号
    变化，保证相邻两行内容不同（行步长差一会取错行，值对照必然失败）。
    """
    out = bytearray()
    for b in range(n_embd // IQ4_BLOCK_ELEMS):
        d = D_POOL[(row_index * 3 + b) % len(D_POOL)]
        out += struct.pack("<e", d)
        for j in range(IQ4_BLOCK_ELEMS // 2):
            out.append((row_index * 37 + b * 11 + j * 5) % 256)
    return bytes(out)


def _dummy_row_bytes(n_embd: int, row_index: int, block_bytes: int) -> bytes:
    """造一行占位字节（用于类型不符的样例：只对布局，不对内容）。"""
    blocks = n_embd // IQ4_BLOCK_ELEMS
    row = bytearray(struct.pack("<e", 1.0))
    row += bytes((row_index + j) % 256 for j in range(block_bytes - 2))
    return bytes(row) * max(blocks, 1)


def _expected_row(raw: bytes, n_embd: int):
    """按 IQ4_NL 块布局独立手算一行：前 16 元素取低 nibble、后 16 取高 nibble。

    只用 ``struct`` 与自抄 LUT，不引用被测模块的任何解码函数。
    """
    out = []
    for b in range(n_embd // IQ4_BLOCK_ELEMS):
        off = b * IQ4_BLOCK_BYTES
        d = struct.unpack_from("<e", raw, off)[0]
        qs = raw[off + 2: off + IQ4_BLOCK_BYTES]
        for j in range(IQ4_BLOCK_ELEMS // 2):
            out.append(d * KVALUES_IQ4NL[qs[j] & 0xF])
        for j in range(IQ4_BLOCK_ELEMS // 2):
            out.append(d * KVALUES_IQ4NL[qs[j] >> 4])
    return out


def _write_synth_ple(path: Path, *, n_embd: int, n_rows: int, alignment=None,
                     type_id: int = GGML_TYPE_IQ4_NL, tensor_name=PER_LAYER_TOKEN_EMBD_NAME,
                     with_padding: bool = True):
    """写一个只含目标张量的合成 GGUF，返回布局信息。

    ``with_padding=True``：刻意挑选填充长度，使「张量目录末尾」不是对齐值的
    倍数，数据落在 ``align_up(header_end, alignment)`` 上（与真实模型同形态）。
    ``with_padding=False``：不写对齐填充，文件在「未对齐目录末尾 + 全表字节」
    处截断——D01 按 ``data_offset`` 校验目录项放得下，但按对齐后的数据区起点
    取末行时必然越过文件末尾（构造“截断导致该行越界”）。
    """
    assert type_id in (GGML_TYPE_IQ4_NL, GGML_TYPE_Q8_0, GGML_TYPE_F32)
    if type_id == GGML_TYPE_IQ4_NL and n_embd % IQ4_BLOCK_ELEMS == 0:
        rows = [_ple_row_bytes(n_embd, r) for r in range(n_rows)]
    elif type_id == GGML_TYPE_Q8_0 and n_embd % IQ4_BLOCK_ELEMS == 0:
        rows = [_dummy_row_bytes(n_embd, r, Q8_0_ROW_BYTES) for r in range(n_rows)]
    else:
        # 坏样例（行内元素数非整块，或非行表占位张量）：字节总量按 D01 的估算式
        # 给足（目录溢出校验放行），行内容不会被读到——对应校验在任何
        # read_bytes 之前就会拒绝。
        numel = n_embd * n_rows if tensor_name == PER_LAYER_TOKEN_EMBD_NAME else 4
        block, size = {
            GGML_TYPE_IQ4_NL: (IQ4_BLOCK_ELEMS, IQ4_BLOCK_BYTES),
            GGML_TYPE_Q8_0: (IQ4_BLOCK_ELEMS, Q8_0_ROW_BYTES),
            GGML_TYPE_F32: (1, 4),
        }[type_id]
        est = (numel + block - 1) // block * size
        rows = [b"\x00" * est]
    data = b"".join(rows)
    row_bytes = len(rows[0]) if len(rows) == n_rows and n_rows else 0

    kv_items = []
    if alignment is not None:
        kv_items.append(_kv_u32("general.alignment", alignment))
    kv_items.append(_kv_str("general.name", "synth-d05-ple"))

    def header(pad_len: int) -> bytes:
        buf = bytearray()
        buf += GGUF_MAGIC
        buf += struct.pack("<I", GGUF_VERSION)
        buf += struct.pack("<Q", 1)                   # n_tensors
        buf += struct.pack("<Q", len(kv_items) + 1)   # n_kv（含一个填充 KV）
        for item in kv_items:
            buf += item
        buf += _kv_str("test.pad", "p" * pad_len)
        name = tensor_name.encode("utf-8")
        buf += struct.pack("<Q", len(name)) + name
        buf += struct.pack("<I", 2 if tensor_name == PER_LAYER_TOKEN_EMBD_NAME else 1)  # n_dims
        if tensor_name == PER_LAYER_TOKEN_EMBD_NAME:
            buf += struct.pack("<Q", n_embd)
            buf += struct.pack("<Q", n_rows)
        else:
            buf += struct.pack("<Q", 4)
        buf += struct.pack("<I", type_id)
        buf += struct.pack("<Q", 0)                   # offset 相对数据区起点
        return bytes(buf)

    align = alignment if alignment is not None else 32
    chosen = None
    for pad_len in range(0, 256):
        cand = header(pad_len)
        if _align_up(len(cand), align) != len(cand):
            chosen = cand
            break
    assert chosen is not None, "找不到让目录末尾不对齐的填充长度"

    header_end = len(chosen)
    base = _align_up(header_end, align)
    path.parent.mkdir(parents=True, exist_ok=True)
    if with_padding:
        path.write_bytes(chosen + b"\x00" * (base - header_end) + data)
    else:
        path.write_bytes(chosen + data)   # 刻意不带对齐填充
    return {
        "path": path,
        "header_end": header_end,
        "base": base,
        "align": align,
        "n_embd": n_embd,
        "n_rows": n_rows,
        "row_bytes": row_bytes,
        "data": data,
        "padded": with_padding,
    }


@pytest.fixture(scope="module")
def synth_narrow(tmp_path_factory):
    """dims [32, 64]、缺省对齐 32：每行 1 块 18 字节。"""
    d = tmp_path_factory.mktemp("d05_ple_narrow")
    return _write_synth_ple(d / "ple_narrow.gguf", n_embd=32, n_rows=64)


@pytest.fixture(scope="module")
def synth_wide(tmp_path_factory):
    """dims [128, 16]、缺省对齐 32：每行 4 块 72 字节（与主模型行宽一致）。"""
    d = tmp_path_factory.mktemp("d05_ple_wide")
    return _write_synth_ple(d / "ple_wide.gguf", n_embd=128, n_rows=16)


@pytest.fixture(scope="module")
def synth_align64(tmp_path_factory):
    """带 general.alignment=64 的 [128, 16] 表：目录末尾不是 64 的倍数。"""
    d = tmp_path_factory.mktemp("d05_ple_align64")
    return _write_synth_ple(d / "ple_align64.gguf", n_embd=128, n_rows=16, alignment=64)


@pytest.fixture(scope="module")
def synth_q8(tmp_path_factory):
    """同名张量但类型是 Q8_0 的 [32, 8] 表。"""
    d = tmp_path_factory.mktemp("d05_ple_q8")
    return _write_synth_ple(d / "ple_q8.gguf", n_embd=32, n_rows=8, type_id=GGML_TYPE_Q8_0)


@pytest.fixture(scope="module")
def synth_bad_nembd(tmp_path_factory):
    """n_embd=16 不是 32 的倍数（nbytes=18 恰好被行数 2 整除，走到 n_embd 校验）。"""
    d = tmp_path_factory.mktemp("d05_ple_badnembd")
    return _write_synth_ple(d / "ple_badnembd.gguf", n_embd=16, n_rows=2)


@pytest.fixture(scope="module")
def synth_bad_div(tmp_path_factory):
    """dims [48, 5]：nbytes=ceil(240/32)*18=144，除不尽行数 5。"""
    d = tmp_path_factory.mktemp("d05_ple_baddiv")
    return _write_synth_ple(d / "ple_baddiv.gguf", n_embd=48, n_rows=5)


@pytest.fixture(scope="module")
def synth_missing(tmp_path_factory):
    """目录里没有 per_layer_token_embd.weight（只有 token_embd.weight 占位）。"""
    d = tmp_path_factory.mktemp("d05_ple_missing")
    return _write_synth_ple(d / "ple_missing.gguf", n_embd=32, n_rows=2,
                            type_id=GGML_TYPE_F32, tensor_name="token_embd.weight")


@pytest.fixture(scope="module")
def synth_trunc(tmp_path_factory):
    """不带对齐填充的 [32, 4] 表：按对齐后的数据区起点取末行必越界。"""
    d = tmp_path_factory.mktemp("d05_ple_trunc")
    return _write_synth_ple(d / "ple_trunc.gguf", n_embd=32, n_rows=4, with_padding=False)


def _open_view(layout):
    from gguf.view import _parse

    return _parse(layout["path"])


def _assert_same(got, want, label: str) -> None:
    """逐元素精确比对；失败信息带首个偏差位置（verification 口径，仿 embd 测试）。"""
    assert len(got) == len(want), (
        f"{label}: 长度不符 got={len(got)} want={len(want)}"
    )
    first = None
    bad = 0
    for i, (g, w) in enumerate(zip(got, want)):
        if g != w:
            bad += 1
            if first is None:
                first = (i, g, w)
    assert first is None, (
        f"{label}: 首个偏差位置 index={first[0]} got={first[1]!r} want={first[2]!r} "
        f"偏差元素数={bad}/{len(want)}"
    )


def _check_rows(layout, ids) -> None:
    """对给定行号逐个与独立手算的期望精确对照。"""
    view = _open_view(layout)
    try:
        for r in ids:
            got = lookup_ple_embedding(view, r)
            assert len(got) == layout["n_embd"], f"row={r} 长度 {len(got)}"
            raw = layout["data"][r * layout["row_bytes"]:(r + 1) * layout["row_bytes"]]
            want = _expected_row(raw, layout["n_embd"])
            _assert_same(got, want, f"row={r}（n_embd={layout['n_embd']}）")
    finally:
        view.close()


# ---------------------------------------------------------------------------
# 1. 对齐口径（数据区起点复用 embd.tensor_data_base）
# ---------------------------------------------------------------------------

def test_data_base_reuses_embd_alignment_default_32(synth_narrow):
    view = _open_view(synth_narrow)
    try:
        assert view.data_offset == synth_narrow["header_end"]
        assert synth_narrow["header_end"] % 32 != 0, "样例必须让目录末尾不是 32 的倍数"
        # 从 ple 模块导入（而非 embd），证明复用接线成立。
        assert tensor_data_base(view) == _align_up(synth_narrow["header_end"], 32)
        assert tensor_data_base(view) == synth_narrow["base"]
    finally:
        view.close()


def test_data_base_reuses_embd_alignment_general_64(synth_align64):
    view = _open_view(synth_align64)
    try:
        assert view.kv_get("general.alignment") == 64
        assert synth_align64["header_end"] % 64 != 0, "样例必须让目录末尾不是 64 的倍数"
        assert tensor_data_base(view) == _align_up(synth_align64["header_end"], 64)
        assert tensor_data_base(view) == synth_align64["base"]
    finally:
        view.close()


# ---------------------------------------------------------------------------
# 2. 首行 / 末行 / 中间行：与独立手算的期望逐元素对照
# ---------------------------------------------------------------------------

def test_narrow_rows_match_independent_reference(synth_narrow):
    """[32, 64] 表：首行、第 1 行、中间行、末行。"""
    _check_rows(synth_narrow, [0, 1, 31, 63])


def test_wide_rows_match_independent_reference(synth_wide):
    """[128, 16] 表（每行 72 字节，同主模型行宽）：首行、第 1 行、中间行、末行。"""
    _check_rows(synth_wide, [0, 1, 8, 15])


def test_rows_match_reference_under_general_alignment(synth_align64):
    """带 general.alignment=64 的表：取到的行不受填充影响。"""
    _check_rows(synth_align64, [0, 7, 15])


def test_adjacent_rows_have_different_content(synth_wide):
    """相邻两行内容不同：若实现把行步长取成 row_bytes±1，会读错行、值对照失败。"""
    b3 = synth_wide["data"][3 * synth_wide["row_bytes"]:4 * synth_wide["row_bytes"]]
    b4 = synth_wide["data"][4 * synth_wide["row_bytes"]:5 * synth_wide["row_bytes"]]
    assert b3 != b4, "样例的相邻两行字节必须不同"
    view = _open_view(synth_wide)
    try:
        got3 = lookup_ple_embedding(view, 3)
        got4 = lookup_ple_embedding(view, 4)
        assert got3 != got4, "相邻两行的解码值必须不同（行步长正确性的独立信号）"
    finally:
        view.close()


def test_row_scales_cover_all_four_d_values(synth_narrow):
    """四种 d 取值（含负 d、很小的 d）都在合成表里出现且被正确解码。"""
    assert any(d < 0 for d in D_POOL), "标度池必须含负 d"
    assert any(0 < d < 1e-4 for d in D_POOL), "标度池必须含很小的 d"
    seen = set()
    for r in range(4):
        d = struct.unpack_from("<e", synth_narrow["data"], r * synth_narrow["row_bytes"])[0]
        seen.add(d)
    assert seen == set(D_POOL), f"前 4 行应覆盖全部四种标度，实际 {seen!r}"
    _check_rows(synth_narrow, [0, 1, 2, 3])


# ---------------------------------------------------------------------------
# 3. 非法输入与布局不自洽
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("bad_id", [True, False, 1.5, "3", None, -1, 64, 65, 2 ** 40])
def test_bad_row_index_raises_lookup_error(synth_narrow, bad_id):
    view = _open_view(synth_narrow)
    try:
        with pytest.raises(GgufLookupError) as exc:
            lookup_ple_embedding(view, bad_id)
        msg = str(exc.value)
        assert "[0, 64)" in msg, f"错误信息须含合法范围：{msg}"
        assert repr(bad_id) in msg, f"错误信息须含出错的 row_index：{msg}"
    finally:
        view.close()


def test_missing_tensor_raises_lookup_error(synth_missing):
    view = _open_view(synth_missing)
    try:
        with pytest.raises(GgufLookupError) as exc:
            lookup_ple_embedding(view, 0)
        msg = str(exc.value)
        assert "per_layer_token_embd.weight" in msg, msg
    finally:
        view.close()


def test_same_name_q8_0_type_raises_lookup_error(synth_q8):
    view = _open_view(synth_q8)
    try:
        with pytest.raises(GgufLookupError) as exc:
            lookup_ple_embedding(view, 3)
        msg = str(exc.value)
        assert "IQ4_NL" in msg and "type_id=8" in msg, msg
    finally:
        view.close()


def test_nbytes_not_divisible_by_rows_raises(synth_bad_div):
    view = _open_view(synth_bad_div)
    try:
        with pytest.raises(GgufLookupError) as exc:
            lookup_ple_embedding(view, 0)
        msg = str(exc.value)
        assert "除不尽行数 5" in msg, msg
        assert "144" in msg, msg
    finally:
        view.close()


def test_n_embd_not_multiple_of_32_raises(synth_bad_nembd):
    view = _open_view(synth_bad_nembd)
    try:
        with pytest.raises(GgufLookupError) as exc:
            lookup_ple_embedding(view, 0)
        msg = str(exc.value)
        assert "不是 IQ4_NL 块大小 32 的整数倍" in msg, msg
    finally:
        view.close()


def test_truncated_last_row_raises_offset_overflow(synth_trunc):
    """文件截断（无对齐填充）：D01 目录校验放行，末行读取越过文件末尾。"""
    assert synth_trunc["padded"] is False
    assert synth_trunc["header_end"] % synth_trunc["align"] != 0
    view = _open_view(synth_trunc)   # 打开成功：目录项按 data_offset 放得下
    try:
        last = synth_trunc["n_rows"] - 1
        with pytest.raises(GgufOffsetOverflowError):
            lookup_ple_embedding(view, last)
    finally:
        view.close()


# ---------------------------------------------------------------------------
# 4. 只读一行：读取计数与峰值分配
# ---------------------------------------------------------------------------

def test_reads_exactly_one_row_of_72_bytes(synth_wide, monkeypatch):
    view = _open_view(synth_wide)
    try:
        calls = []
        orig = view.read_bytes

        def counted(abs_offset, n):
            calls.append((abs_offset, n))
            return orig(abs_offset, n)

        monkeypatch.setattr(view, "read_bytes", counted)

        got = lookup_ple_embedding(view, row_index=3)

        want_abs = synth_wide["base"] + 3 * synth_wide["row_bytes"]
        assert calls == [(want_abs, 72)], (
            f"只应读该行 72 字节，实际读取区间={calls}"
        )
        assert sum(n for _, n in calls) == 72 == synth_wide["row_bytes"]
        assert synth_wide["row_bytes"] * synth_wide["n_rows"] == len(synth_wide["data"])
        assert len(got) == synth_wide["n_embd"]
    finally:
        view.close()


def test_row_index_keyword_argument_is_wired(synth_wide):
    """防回归：按关键字 ``row_index=…`` 传参能正常取数；旧参数名 token_id 已不存在。

    语义（照源码结论）：row_index 是模型图算好的行号（n-gram 混合哈希取模加
    偏移），不是原始 token id；传 token id 会静默取错行，所以参数按行号命名。
    """
    view = _open_view(synth_wide)
    try:
        got = lookup_ple_embedding(view, row_index=5)
        raw = synth_wide["data"][5 * synth_wide["row_bytes"]:6 * synth_wide["row_bytes"]]
        _assert_same(got, _expected_row(raw, synth_wide["n_embd"]), "row_index=5 关键字传参")
        # 旧参数名必须直接被 Python 拒掉（多/未知关键字 → TypeError），
        # 防止调用方按旧签名 token_id=… 传参还能跑。
        with pytest.raises(TypeError):
            lookup_ple_embedding(view, token_id=0)
    finally:
        view.close()


def test_peak_allocation_is_far_below_full_table(synth_wide):
    """取一行时的内存峰值远小于「整表浮点副本」的量级（整表 65536 字节起）。"""
    view = _open_view(synth_wide)
    try:
        full_table_bytes = synth_wide["n_rows"] * synth_wide["n_embd"] * 32
        tracemalloc.start()
        try:
            got = lookup_ple_embedding(view, 3)
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        assert len(got) == synth_wide["n_embd"]
        assert peak < full_table_bytes / 4, (
            f"峰值分配 {peak} 字节相对整表浮点副本 {full_table_bytes} 字节过大"
        )
    finally:
        view.close()


# ---------------------------------------------------------------------------
# 5. 真模型抽查（D05_RUN_REAL=1 门控）
# ---------------------------------------------------------------------------

MODEL_DIR = Path("/Users/good/local-ai/models/qwen4-35b-a3b-gguf")
MAIN_SHARDS = [
    "Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf",
    "Qwen4-35B-A3B-Q4_K_M-00002-of-00003.gguf",
    "Qwen4-35B-A3B-Q4_K_M-00003-of-00003.gguf",
]
# 本机 llama.cpp 源码树自带的官方 gguf-py（与已安装环境二选一；只读引用，不安装）。
_LLAMA_GGUF_PY = Path(
    "/Users/good/local-ai/runtime/strata/install/third_party/llama.cpp/gguf-py"
)
ATOL = 1e-12
RTOL = 1e-9


def _open_ple_view():
    """找出持有 per_layer_token_embd.weight 的分片并打开其只读视图。"""
    from gguf.view import _parse

    for shard in MAIN_SHARDS:
        path = MODEL_DIR / shard
        if not path.exists():
            continue
        view = _parse(path)
        try:
            view.tensor(PER_LAYER_TOKEN_EMBD_NAME)
        except KeyError:
            view.close()
            continue
        return view
    return None


def _file_row_bytes(path: Path, abs_offset: int, n: int) -> bytes:
    """不经过视图，直接从文件读一段字节（独立参照用）。"""
    with open(path, "rb") as f:
        f.seek(abs_offset)
        raw = f.read(n)
    assert len(raw) == n
    return raw


def _assert_close(got, want, label: str) -> None:
    """|实际−参照| ≤ atol + rtol×|参照|；失败信息带首个偏差位置。"""
    assert len(got) == len(want), f"{label}: 长度不符 got={len(got)} want={len(want)}"
    for i, (g, w) in enumerate(zip(got, want)):
        tol = ATOL + RTOL * abs(w)
        diff = abs(g - w)
        if diff > tol:
            raise AssertionError(
                f"{label}: 首个偏差位置 index={i} got={g!r} want={w!r} "
                f"实差={diff!r} 容差={tol!r}（atol={ATOL}, rtol={RTOL}）"
            )


def _assert_finite(got, label: str) -> None:
    for i, v in enumerate(got):
        if v != v or v in (float("inf"), float("-inf")):
            raise AssertionError(f"{label}: 元素 index={i} 不是有限值：{v!r}")


def _real_layout():
    """打开真模型分片，返回 (view, entry, n_embd, n_rows, row_bytes, base)。"""
    view = _open_ple_view()
    if view is None:
        pytest.skip("主模型里没有 per_layer_token_embd.weight（结构可能已变）")
    entry = view.tensor(PER_LAYER_TOKEN_EMBD_NAME)
    n_embd, n_rows = int(entry.dims[0]), int(entry.dims[1])
    row_bytes = entry.nbytes // n_rows
    base = tensor_data_base(view)
    return view, entry, n_embd, n_rows, row_bytes, base


def _real_reference_row(path: Path, abs_offset: int, row_bytes: int, n_embd: int):
    """真模型参照：f.seek 直接读该行 72 字节，用自抄 LUT 手算，不走视图。"""
    raw = _file_row_bytes(path, abs_offset, row_bytes)
    return _expected_row(raw, n_embd)


@pytest.mark.skipif(
    not os.environ.get("D05_RUN_REAL"),
    reason="设 D05_RUN_REAL=1 且模型就位才跑真模型抽查",
)
def test_real_model_rows_match_independent_reference():
    view, entry, n_embd, n_rows, row_bytes, base = _real_layout()
    try:
        assert n_embd == 128, f"主模型 PLE 行内元素数应为 128，实际 {n_embd}"
        assert row_bytes == 72, f"主模型 PLE 行宽应为 72 字节，实际 {row_bytes}"
        assert n_rows - 1 == 160003583, f"末行号应为 160003583，实际 {n_rows - 1}"
        mid = n_rows // 2
        for r in (0, 1, mid, n_rows - 1):
            got = lookup_ple_embedding(view, r)
            assert len(got) == n_embd, f"row={r} 长度 {len(got)}"
            _assert_finite(got, f"真模型 row={r}")
            abs_offset = base + entry.offset + r * row_bytes
            want = _real_reference_row(view.path, abs_offset, row_bytes, n_embd)
            _assert_close(got, want, f"真模型 row={r}")
    finally:
        view.close()


def _load_official_iq4_nl():
    """官方 gguf-py 的 IQ4_NL：优先已安装环境，缺时回退本机源码树；都没有则跳过。

    注意：本仓库自己的顶层 ``gguf`` 包会先占住 ``sys.modules``（测试模块导入
    ``gguf.lookup.*`` 时注册），且它没有 ``quants`` 子模块——回退前必须把缓存
    里的 ``gguf*`` 清掉再按源码树路径导入，导完立即还原缓存与路径，避免影响
    其它用例对仓库包的解析。
    """
    pytest.importorskip("numpy", reason="官方对拍需要 numpy")
    try:
        from gguf.quants import IQ4_NL  # 已安装的官方 gguf-py
    except ImportError:
        pass
    else:
        return IQ4_NL

    saved = {k: v for k, v in sys.modules.items()
             if k == "gguf" or k.startswith("gguf.")}
    if not _LLAMA_GGUF_PY.is_dir():
        pytest.skip("官方 gguf-py（已安装或本机 llama.cpp 源码树）都不可用")
    for k in saved:
        del sys.modules[k]
    sys.path.insert(0, str(_LLAMA_GGUF_PY))
    try:
        from gguf.quants import IQ4_NL
    except ImportError:
        pytest.skip("本机源码树的官方 gguf-py 导入失败")
    finally:
        for k in [k for k in sys.modules
                  if (k == "gguf" or k.startswith("gguf.")) and k not in saved]:
            del sys.modules[k]
        sys.modules.update(saved)
        try:
            sys.path.remove(str(_LLAMA_GGUF_PY))
        except ValueError:
            pass
    return IQ4_NL


@pytest.mark.skipif(
    not os.environ.get("D05_RUN_REAL"),
    reason="设 D05_RUN_REAL=1 且模型就位才跑官方对拍",
)
def test_real_model_official_gguf_cross_check():
    import numpy as np

    IQ4_NL = _load_official_iq4_nl()
    view, entry, n_embd, n_rows, row_bytes, base = _real_layout()
    try:
        for r in (0, n_rows - 1):
            got = lookup_ple_embedding(view, r)
            abs_offset = base + entry.offset + r * row_bytes
            raw = _file_row_bytes(view.path, abs_offset, row_bytes)
            blocks = np.frombuffer(raw, dtype=np.uint8).reshape(-1, IQ4_NL.type_size)
            # 官方 IQ4_NL.dequantize_blocks 是 classmethod（基类抽象了量化方向，
            # 不能实例化），按 gguf-py 自己的 dequantize 用法直接在类上调。
            official = np.asarray(IQ4_NL.dequantize_blocks(blocks)).reshape(-1)
            _assert_close(got, official.astype(np.float32).tolist(), f"官方对拍 row={r}")
    finally:
        view.close()
