"""D05 输入嵌入按行取数的测试（``gguf/lookup/embd.py``）。

三条验收线：

1. **首末行 / 中间行对照** —— 期望值由测试自己算出：按合成 GGUF 的文件布局
   算出该行的绝对偏移，直接从文件取原始字节，再按 Q8_0 块布局手算
   ``v = d * qs``。参照不调用被测实现，也不调用
   ``gguf.types.q8_0.dequantize_row_q8_0`` 生成期望。
2. **越界报错** —— ``token_id`` 为 ``-1`` / ``n_vocab`` / ``n_vocab + 1`` /
   非整数（``1.5`` / ``"3"``）时报 ``GgufLookupError``，信息含该 id 与合法范围。
3. **未分配整表浮点副本** —— 包一层计数，记录实际读取的字节区间与总字节数，
   断言只读了那一行；真模型用例再用 ``tracemalloc`` 断言峰值分配远小于整表。

对齐口径的验证：合成样例刻意让「张量目录末尾」不是对齐值的倍数（默认 32，
或 ``general.alignment`` 指定的 64），数据真正落在对齐后的起点上；若实现
按未对齐的 ``data_offset`` 取数，取到的将是填充字节，值对照必然失败。

真模型用例由 ``D05_RUN_REAL=1`` 门控（需要多 GB 模型文件，默认不跑）。
"""
from __future__ import annotations

import os
import struct
import tracemalloc
from pathlib import Path

import pytest

from gguf.lookup.embd import (
    DEFAULT_ALIGNMENT,
    TOKEN_EMBD_NAME,
    lookup_token_embedding,
    tensor_data_base,
)
from gguf.lookup.errors import GgufLookupError

# ---------------------------------------------------------------------------
# 合成 GGUF（纯标准库，按 GGUF v3 小端布局手工拼字节）
# ---------------------------------------------------------------------------

GGUF_MAGIC = b"GGUF"
GGUF_VERSION = 3
TYPE_U32 = 4                    # GGUF 值类型码：uint32
TYPE_STR = 8                    # GGUF 值类型码：string
GGML_TYPE_Q8_0 = 8              # GGML 类型码：Q8_0
QK8_0 = 32                      # Q8_0 每块元素数
Q8_0_BLOCK_BYTES = 34           # Q8_0 每块字节数（fp16 标度 2B + 32 个 int8）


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


def _row_bytes(n_embd: int, row_index: int) -> bytes:
    """造一行 Q8_0 量化字节：每块 fp16 标度 + 32 个 int8 量化值。"""
    out = bytearray()
    for b in range(n_embd // QK8_0):
        # 标度取二进分数（0.5 的倍数），fp16 可精确表示 → 期望值无舍入歧义。
        d = 0.5 + 0.125 * ((row_index * 3 + b) % 7)
        out += struct.pack("<e", d)
        for j in range(QK8_0):
            out += struct.pack("<b", ((row_index * 37 + b * 11 + j * 5) % 255) - 127)
    return bytes(out)


def _expected_row(raw: bytes, n_embd: int):
    """按 Q8_0 块布局独立手算一行：``d = fp16(前 2 字节)``，``v = qs[j] * d``。

    只用 ``struct``，不引用被测模块的任何解码函数。
    """
    out = []
    for b in range(n_embd // QK8_0):
        off = b * Q8_0_BLOCK_BYTES
        d = struct.unpack_from("<e", raw, off)[0]
        qs = struct.unpack_from(f"<{QK8_0}b", raw, off + 2)
        out.extend(q * d for q in qs)
    return out


def _write_synth(path: Path, *, n_embd: int, n_vocab: int, alignment=None):
    """写一个只含 ``token_embd.weight`` 的合成 GGUF，返回布局信息。

    刻意挑选填充长度，使「张量目录末尾」不是对齐值的倍数：数据真正落在
    ``align_up(header_end, alignment)`` 上，与真实模型（目录末尾后有对齐填充）
    同一形态。
    """
    assert n_embd % QK8_0 == 0, "Q8_0 的行内元素数必须是块大小 32 的整数倍"
    rows = [_row_bytes(n_embd, r) for r in range(n_vocab)]
    data = b"".join(rows)
    row_bytes = len(rows[0])

    kv_items = []
    if alignment is not None:
        kv_items.append(_kv_u32("general.alignment", alignment))
    kv_items.append(_kv_str("general.name", "synth-d05-embd"))

    def header(pad_len: int) -> bytes:
        buf = bytearray()
        buf += GGUF_MAGIC
        buf += struct.pack("<I", GGUF_VERSION)
        buf += struct.pack("<Q", 1)          # n_tensors
        buf += struct.pack("<Q", len(kv_items) + 1)   # n_kv（含一个填充 KV）
        for item in kv_items:
            buf += item
        buf += _kv_str("test.pad", "p" * pad_len)
        name = TOKEN_EMBD_NAME.encode("utf-8")
        buf += struct.pack("<Q", len(name)) + name
        buf += struct.pack("<I", 2)          # n_dims
        buf += struct.pack("<Q", n_embd)
        buf += struct.pack("<Q", n_vocab)
        buf += struct.pack("<I", GGML_TYPE_Q8_0)
        buf += struct.pack("<Q", 0)          # offset 相对数据区起点
        return bytes(buf)

    align = alignment if alignment is not None else DEFAULT_ALIGNMENT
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
    path.write_bytes(chosen + b"\x00" * (base - header_end) + data)
    return {
        "path": path,
        "header_end": header_end,
        "base": base,
        "align": align,
        "n_embd": n_embd,
        "n_vocab": n_vocab,
        "row_bytes": row_bytes,
        "data": data,
    }


@pytest.fixture(scope="module")
def synth_default(tmp_path_factory):
    """缺省对齐（32）的合成表：目录末尾不是 32 的倍数。"""
    d = tmp_path_factory.mktemp("d05_embd_default")
    return _write_synth(d / "embd_default.gguf", n_embd=32, n_vocab=64)


@pytest.fixture(scope="module")
def synth_aligned64(tmp_path_factory):
    """带 ``general.alignment=64`` 的合成表：目录末尾不是 64 的倍数。"""
    d = tmp_path_factory.mktemp("d05_embd_align64")
    return _write_synth(d / "embd_align64.gguf", n_embd=64, n_vocab=8, alignment=64)


def _open_view(layout):
    from gguf.view import _parse

    return _parse(layout["path"])


def _assert_same(got, want, label: str) -> None:
    """逐元素比对；失败信息带首个偏差位置与最大误差（verification.md V1）。"""
    assert len(got) == len(want), (
        f"{label}: 长度不符 got={len(got)} want={len(want)}"
    )
    first = None
    max_abs = 0.0
    max_rel = 0.0
    bad = 0
    for i, (g, w) in enumerate(zip(got, want)):
        diff = abs(g - w)
        if diff > max_abs:
            max_abs = diff
        rel = diff / abs(w) if w != 0 else (0.0 if diff == 0.0 else float("inf"))
        if rel > max_rel:
            max_rel = rel
        if diff > 0.0:
            bad += 1
            if first is None:
                first = (i, g, w)
    assert first is None, (
        f"{label}: 首个偏差位置 index={first[0]} got={first[1]!r} want={first[2]!r} "
        f"最大绝对误差={max_abs!r} 最大相对误差={max_rel!r} 偏差元素数={bad}/{len(want)}"
    )


# ---------------------------------------------------------------------------
# 1. 对齐口径
# ---------------------------------------------------------------------------

def test_data_base_aligns_to_default_32(synth_default):
    view = _open_view(synth_default)
    try:
        assert view.data_offset == synth_default["header_end"]
        assert synth_default["header_end"] % 32 != 0, "样例必须让目录末尾不是 32 的倍数"
        assert tensor_data_base(view) == _align_up(synth_default["header_end"], 32)
        assert tensor_data_base(view) == synth_default["base"]
    finally:
        view.close()


def test_data_base_honors_general_alignment(synth_aligned64):
    view = _open_view(synth_aligned64)
    try:
        assert view.kv_get("general.alignment") == 64
        assert synth_aligned64["header_end"] % 64 != 0, "样例必须让目录末尾不是 64 的倍数"
        assert tensor_data_base(view) == _align_up(synth_aligned64["header_end"], 64)
        assert tensor_data_base(view) == synth_aligned64["base"]
    finally:
        view.close()


# ---------------------------------------------------------------------------
# 2. 首行 / 末行 / 中间行：与独立手算的期望逐元素对照
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("token_id", [0, 1, 7, 32, 63])
def test_rows_match_independent_reference(synth_default, token_id):
    layout = synth_default
    view = _open_view(layout)
    try:
        got = lookup_token_embedding(view, token_id)
        raw = layout["data"][
            token_id * layout["row_bytes"]:(token_id + 1) * layout["row_bytes"]
        ]
        want = _expected_row(raw, layout["n_embd"])
        assert len(got) == layout["n_embd"]
        _assert_same(got, want, f"token_id={token_id}")
    finally:
        view.close()


def test_first_row_matches_reference(synth_default):
    """首行（id=0）。"""
    layout = synth_default
    view = _open_view(layout)
    try:
        got = lookup_token_embedding(view, 0)
        want = _expected_row(layout["data"][:layout["row_bytes"]], layout["n_embd"])
        _assert_same(got, want, "首行 token_id=0")
    finally:
        view.close()


def test_last_row_matches_reference(synth_default):
    """末行（id=n_vocab-1）。"""
    layout = synth_default
    view = _open_view(layout)
    try:
        last = layout["n_vocab"] - 1
        got = lookup_token_embedding(view, last)
        raw = layout["data"][last * layout["row_bytes"]:]
        want = _expected_row(raw, layout["n_embd"])
        _assert_same(got, want, f"末行 token_id={last}")
    finally:
        view.close()


def test_rows_match_reference_under_general_alignment(synth_aligned64):
    """带 general.alignment=64 的表：首末行同样对上（证明取数用了对齐后的起点）。"""
    layout = synth_aligned64
    view = _open_view(layout)
    try:
        for token_id in (0, layout["n_vocab"] - 1):
            got = lookup_token_embedding(view, token_id)
            raw = layout["data"][
                token_id * layout["row_bytes"]:(token_id + 1) * layout["row_bytes"]
            ]
            want = _expected_row(raw, layout["n_embd"])
            _assert_same(got, want, f"align64 token_id={token_id}")
    finally:
        view.close()


# ---------------------------------------------------------------------------
# 3. 越界与非法输入
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("bad_id", [-1, 64, 65, 1.5, "3", None])
def test_out_of_range_raises_lookup_error(synth_default, bad_id):
    view = _open_view(synth_default)
    try:
        with pytest.raises(GgufLookupError) as exc:
            lookup_token_embedding(view, bad_id)
        msg = str(exc.value)
        assert "[0, 64)" in msg, f"错误信息须含合法范围：{msg}"
        assert repr(bad_id) in msg, f"错误信息须含出错的 token_id：{msg}"
    finally:
        view.close()


# ---------------------------------------------------------------------------
# 4. 未分配整表浮点副本：只读那一行的字节
# ---------------------------------------------------------------------------

def test_reads_only_one_row_of_bytes(synth_default, monkeypatch):
    layout = synth_default
    view = _open_view(layout)
    try:
        calls = []
        orig = view.read_bytes

        def counted(abs_offset, n):
            calls.append((abs_offset, n))
            return orig(abs_offset, n)

        monkeypatch.setattr(view, "read_bytes", counted)

        token_id = 5
        got = lookup_token_embedding(view, token_id)

        want_abs = layout["base"] + token_id * layout["row_bytes"]
        assert calls == [(want_abs, layout["row_bytes"])], (
            f"只应读该行字节，实际读取区间={calls}"
        )
        assert sum(n for _, n in calls) == layout["row_bytes"]
        # 整表字节数远大于单行：确认没有整表读入。
        assert layout["row_bytes"] * layout["n_vocab"] == len(layout["data"])
        assert len(got) == layout["n_embd"]
    finally:
        view.close()


def test_peak_allocation_is_far_below_full_table(synth_default):
    """取一行时的内存峰值远小于「整表浮点副本」的量级。

    整表 = n_vocab × n_embd 个 float（Python float 对象 + 列表指针，约
    32 字节/元素）；单行只需 n_embd 个元素。
    """
    layout = synth_default
    view = _open_view(layout)
    try:
        full_table_bytes = layout["n_vocab"] * layout["n_embd"] * 32
        tracemalloc.start()
        try:
            got = lookup_token_embedding(view, 3)
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        assert len(got) == layout["n_embd"]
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
REAL_LIMIT = 4 * 1024 * 1024      # 峰值分配上限 4 MB（整表约 540 MB）


def _open_token_embd_view():
    """找出持有 ``token_embd.weight`` 的分片并打开其只读视图。"""
    from gguf.view import _parse

    for shard in MAIN_SHARDS:
        path = MODEL_DIR / shard
        if not path.exists():
            continue
        view = _parse(path)
        try:
            view.tensor(TOKEN_EMBD_NAME)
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


@pytest.mark.skipif(
    not os.environ.get("D05_RUN_REAL"),
    reason="设 D05_RUN_REAL=1 且模型就位才跑真模型抽查",
)
def test_real_model_first_and_last_row():
    view = _open_token_embd_view()
    if view is None:
        pytest.skip("主模型里没有 token_embd.weight（结构可能已变）")
    try:
        entry = view.tensor(TOKEN_EMBD_NAME)
        n_embd, n_vocab = int(entry.dims[0]), int(entry.dims[1])
        row_bytes = entry.nbytes // n_vocab
        base = tensor_data_base(view)
        for token_id in (0, n_vocab - 1):
            got = lookup_token_embedding(view, token_id)
            assert len(got) == n_embd
            assert all(isinstance(v, float) for v in got)
            assert all(v == v and abs(v) != float("inf") for v in got), "值必须全部有限"
            abs_offset = base + entry.offset + token_id * row_bytes
            raw = _file_row_bytes(view.path, abs_offset, row_bytes)
            want = _expected_row(raw, n_embd)
            _assert_same(got, want, f"真模型 token_id={token_id}")
    finally:
        view.close()


@pytest.mark.skipif(
    not os.environ.get("D05_RUN_REAL"),
    reason="设 D05_RUN_REAL=1 且模型就位才跑真模型抽查",
)
def test_real_model_reads_one_row_and_small_peak(monkeypatch):
    view = _open_token_embd_view()
    if view is None:
        pytest.skip("主模型里没有 token_embd.weight（结构可能已变）")
    try:
        entry = view.tensor(TOKEN_EMBD_NAME)
        n_vocab = int(entry.dims[1])
        row_bytes = entry.nbytes // n_vocab
        calls = []
        orig = view.read_bytes

        def counted(abs_offset, n):
            calls.append((abs_offset, n))
            return orig(abs_offset, n)

        monkeypatch.setattr(view, "read_bytes", counted)

        for token_id in (0, n_vocab - 1):
            tracemalloc.start()
            try:
                got = lookup_token_embedding(view, token_id)
                _, peak = tracemalloc.get_traced_memory()
            finally:
                tracemalloc.stop()
            assert len(got) == int(entry.dims[0])
            assert peak < REAL_LIMIT, f"峰值分配 {peak} 字节超过 {REAL_LIMIT}"
        assert sum(n for _, n in calls) == 2 * row_bytes, (
            f"两次取数只应读两行字节，实际 {calls}"
        )
    finally:
        view.close()


# ===========================================================================
# D05b：输入嵌入按行取数支持 Q4_1（Q8_0 用例一条未动，以下是新增段）
# ===========================================================================

# Q4_1 的 GGML 类型码与块布局（与 gguf/types/q4_1.py 一致：32 元素 / 20 字节）。
GGML_TYPE_Q4_1 = 3
QK4_1 = 32
Q4_1_BLOCK_BYTES = 20

# 合成表用的类型 → (每块元素数, 每块字节数)：Q4_1（被测）与 Q4_0（不支持的类型）。
_SYNTH_TYPE_BLOCKS = {
    GGML_TYPE_Q4_1: (32, 20),
    2: (32, 18),          # Q4_0：本卡不支持，用于「其它类型一律拒绝」用例
}


def _q4_1_block_bytes(block_index: int) -> bytes:
    """造一个 Q4_1 块（20 字节）：fp16 d + fp16 m + 16 字节 nibble 载荷。

    ``d``、``m`` 取 fp16 可精确表示的二进分数（手算期望值时无舍入歧义）；
    每个 nibble 字节装两个 4-bit 值：低 nibble 对应块内前 16 个元素，
    高 nibble 对应后 16 个元素（与 llama.cpp 的 dequantize_row_q4_1 同口径）。
    """
    d = 0.5 + 0.125 * (block_index % 7)          # 0.5 … 1.25，fp16 精确
    m = -0.5 + 0.0625 * ((block_index * 3) % 9)  # -0.5 … 0.0，fp16 精确
    out = bytearray()
    out += struct.pack("<e", d)
    out += struct.pack("<e", m)
    for j in range(16):
        low = (block_index * 5 + j) % 16
        high = (block_index * 11 + j * 3) % 16
        out.append((high << 4) | low)
    return bytes(out)


def _q4_1_row_bytes(n_embd: int, row_index: int) -> bytes:
    """造一行 Q4_1 量化字节（行内元素数必须是 32 的整数倍）。"""
    out = bytearray()
    for b in range(n_embd // QK4_1):
        out += _q4_1_block_bytes(row_index * 8 + b)
    return bytes(out)


def _expected_q4_1_row_by_hand(raw: bytes, n_embd: int):
    """按 Q4_1 块布局独立手算一行（不引用仓库的解码器）。

    每块 20 字节：``d`` = fp16（前 2 字节）、``m`` = fp16（次 2 字节）、
    其后 16 字节每字节两个 nibble。``y[j] = (qs[j] & 0xF)·d + m``（前 16 个
    元素，低 nibble），``y[j+16] = (qs[j] >> 4)·d + m``（后 16 个，高 nibble）。
    """
    out = []
    for b in range(n_embd // QK4_1):
        off = b * Q4_1_BLOCK_BYTES
        d = struct.unpack_from("<e", raw, off)[0]
        m = struct.unpack_from("<e", raw, off + 2)[0]
        qs = raw[off + 4: off + Q4_1_BLOCK_BYTES]
        out.extend((qs[j] & 0x0F) * d + m for j in range(16))
        out.extend((qs[j] >> 4) * d + m for j in range(16))
    return out


def _write_synth_q4_1(path: Path, *, dims, type_id: int = GGML_TYPE_Q4_1,
                      alignment=None, data: bytes = None):
    """写一个只含 ``token_embd.weight`` 的合成 GGUF（Q4_1 段用）。

    参数：
        dims      — 张量维度（至少两维：行内元素数、行数；可给三维以构造
                    「行宽不自洽」的样例）。
        type_id   — GGML 类型码（Q4_1 = 3；Q4_0 = 2 用于不支持类型的样例）。
        alignment — 写入 ``general.alignment``（不给则缺省 32）。
        data      — 数据区字节（不给则按类型与维度补零，长度够视图解析即可）。

    返回：布局信息 dict（``path`` / ``header_end`` / ``base`` / ``align`` /
    ``dims`` / ``data``）。

    刻意让「张量目录末尾」不是对齐值的倍数，数据落在对齐后的起点上，
    与真实模型（目录末尾后有对齐填充）同一形态。
    """
    dims = list(dims)
    block_elems, block_bytes = _SYNTH_TYPE_BLOCKS[type_id]
    n_elems = 1
    for d in dims:
        n_elems *= int(d)
    n_blocks = (n_elems + block_elems - 1) // block_elems
    if data is None:
        data = b"\x00" * (n_blocks * block_bytes)

    kv_items = []
    if alignment is not None:
        kv_items.append(_kv_u32("general.alignment", alignment))
    kv_items.append(_kv_str("general.name", "synth-d05b-embd"))

    def header(pad_len: int) -> bytes:
        buf = bytearray()
        buf += GGUF_MAGIC
        buf += struct.pack("<I", GGUF_VERSION)
        buf += struct.pack("<Q", 1)                       # n_tensors
        buf += struct.pack("<Q", len(kv_items) + 1)        # n_kv（含填充 KV）
        for item in kv_items:
            buf += item
        buf += _kv_str("test.pad", "p" * pad_len)
        name = TOKEN_EMBD_NAME.encode("utf-8")
        buf += struct.pack("<Q", len(name)) + name
        buf += struct.pack("<I", len(dims))
        for d in dims:
            buf += struct.pack("<Q", int(d))
        buf += struct.pack("<I", type_id)
        buf += struct.pack("<Q", 0)                        # offset 相对数据区起点
        return bytes(buf)

    align = alignment if alignment is not None else DEFAULT_ALIGNMENT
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
    path.write_bytes(chosen + b"\x00" * (base - header_end) + data)
    return {
        "path": path,
        "header_end": header_end,
        "base": base,
        "align": align,
        "dims": dims,
        "data": data,
    }


@pytest.fixture(scope="module")
def synth_q4_1_default(tmp_path_factory):
    """缺省对齐（32）的 Q4_1 合成表：64 元素/行、8 行。"""
    d = tmp_path_factory.mktemp("d05b_embd_q4_1")
    n_embd, n_vocab = 64, 8
    data = b"".join(_q4_1_row_bytes(n_embd, r) for r in range(n_vocab))
    return _write_synth_q4_1(d / "embd_q4_1.gguf", dims=[n_embd, n_vocab], data=data)


@pytest.fixture(scope="module")
def synth_q4_1_align64(tmp_path_factory):
    """带 ``general.alignment=64`` 的 Q4_1 合成表：32 元素/行、16 行。"""
    d = tmp_path_factory.mktemp("d05b_embd_q4_1_align64")
    n_embd, n_vocab = 32, 16
    data = b"".join(_q4_1_row_bytes(n_embd, r) for r in range(n_vocab))
    return _write_synth_q4_1(
        d / "embd_q4_1_align64.gguf", dims=[n_embd, n_vocab],
        alignment=64, data=data)


# ---------------------------------------------------------------------------
# 6. Q4_1：首行 / 末行 / 中间行与独立参照逐值对照
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("token_id", [0, 1, 4, 7])
def test_q4_1_rows_match_independent_decoder(synth_q4_1_default, token_id):
    """Q4_1 行值与「独立切片 + q4_1 解码器」逐值相等。

    参照：按文件布局算出该行的绝对偏移，从文件直接取原始字节，交给
    ``gguf.types.q4_1.dequantize_row_q4_1``（已被 D02 验收的依赖组件，
    不是本卡的被测对象）解出期望值。
    """
    from gguf.types.q4_1 import dequantize_row_q4_1

    layout = synth_q4_1_default
    view = _open_view(layout)
    try:
        got = lookup_token_embedding(view, token_id)
        n_embd, n_vocab = layout["dims"]
        row_bytes = (n_embd // QK4_1) * Q4_1_BLOCK_BYTES
        raw = layout["data"][token_id * row_bytes:(token_id + 1) * row_bytes]
        want = dequantize_row_q4_1(raw, n_embd)
        assert len(got) == n_embd
        _assert_same(got, want, f"Q4_1 token_id={token_id}")
    finally:
        view.close()


def test_q4_1_first_row_matches_hand_computed(synth_q4_1_default):
    """首行按 Q4_1 块布局手算核对（d、m、低/高 nibble 各自对位）。"""
    layout = synth_q4_1_default
    view = _open_view(layout)
    try:
        got = lookup_token_embedding(view, 0)
        n_embd, _ = layout["dims"]
        row_bytes = (n_embd // QK4_1) * Q4_1_BLOCK_BYTES
        want = _expected_q4_1_row_by_hand(layout["data"][:row_bytes], n_embd)
        _assert_same(got, want, "Q4_1 首行手算")
    finally:
        view.close()


def test_q4_1_last_row_matches_independent_decoder(synth_q4_1_default):
    """末行（id=n_vocab-1）。"""
    from gguf.types.q4_1 import dequantize_row_q4_1

    layout = synth_q4_1_default
    view = _open_view(layout)
    try:
        n_embd, n_vocab = layout["dims"]
        last = n_vocab - 1
        got = lookup_token_embedding(view, last)
        row_bytes = (n_embd // QK4_1) * Q4_1_BLOCK_BYTES
        raw = layout["data"][last * row_bytes:(last + 1) * row_bytes]
        want = dequantize_row_q4_1(raw, n_embd)
        _assert_same(got, want, f"Q4_1 末行 token_id={last}")
    finally:
        view.close()


def test_q4_1_middle_row_matches_independent_decoder(synth_q4_1_default):
    """中间行（id=n_vocab//2）。"""
    from gguf.types.q4_1 import dequantize_row_q4_1

    layout = synth_q4_1_default
    view = _open_view(layout)
    try:
        n_embd, n_vocab = layout["dims"]
        mid = n_vocab // 2
        got = lookup_token_embedding(view, mid)
        row_bytes = (n_embd // QK4_1) * Q4_1_BLOCK_BYTES
        raw = layout["data"][mid * row_bytes:(mid + 1) * row_bytes]
        want = dequantize_row_q4_1(raw, n_embd)
        _assert_same(got, want, f"Q4_1 中间行 token_id={mid}")
    finally:
        view.close()


def test_q4_1_rows_match_under_general_alignment_64(synth_q4_1_align64):
    """``general.alignment=64`` 的 Q4_1 表：首末行同样对上（对齐起点生效）。"""
    from gguf.types.q4_1 import dequantize_row_q4_1

    layout = synth_q4_1_align64
    view = _open_view(layout)
    try:
        n_embd, n_vocab = layout["dims"]
        row_bytes = (n_embd // QK4_1) * Q4_1_BLOCK_BYTES
        for token_id in (0, n_vocab - 1):
            got = lookup_token_embedding(view, token_id)
            raw = layout["data"][
                token_id * row_bytes:(token_id + 1) * row_bytes
            ]
            want = dequantize_row_q4_1(raw, n_embd)
            _assert_same(got, want, f"Q4_1 align64 token_id={token_id}")
    finally:
        view.close()


# ---------------------------------------------------------------------------
# 7. Q4_1：只读一行字节（读字节量不随表大小增长）
# ---------------------------------------------------------------------------

def test_q4_1_reads_only_one_row_of_bytes(synth_q4_1_default, monkeypatch):
    """取一行只读该行字节，不整表读入。"""
    layout = synth_q4_1_default
    view = _open_view(layout)
    try:
        calls = []
        orig = view.read_bytes

        def counted(abs_offset, n):
            calls.append((abs_offset, n))
            return orig(abs_offset, n)

        monkeypatch.setattr(view, "read_bytes", counted)

        n_embd, _ = layout["dims"]
        row_bytes = (n_embd // QK4_1) * Q4_1_BLOCK_BYTES
        token_id = 3
        got = lookup_token_embedding(view, token_id)

        want_abs = layout["base"] + token_id * row_bytes
        assert calls == [(want_abs, row_bytes)], (
            f"只应读该行字节，实际读取区间={calls}"
        )
        assert sum(n for _, n in calls) == row_bytes
        assert len(got) == n_embd
    finally:
        view.close()


def test_q4_1_read_volume_does_not_grow_with_table_size(tmp_path_factory):
    """表变大（行数多 8 倍）时，取一行读到的字节数不变。"""
    n_embd = 32
    small_rows, big_rows = 4, 32
    d = tmp_path_factory.mktemp("d05b_embd_q4_1_size")

    def build(name, n_vocab):
        data = b"".join(_q4_1_row_bytes(n_embd, r) for r in range(n_vocab))
        return _write_synth_q4_1(
            d / name, dims=[n_embd, n_vocab], data=data)

    readings = {}
    for name, n_vocab in (("small.gguf", small_rows), ("big.gguf", big_rows)):
        layout = build(name, n_vocab)
        view = _open_view(layout)
        try:
            calls = []
            orig = view.read_bytes

            def counted(abs_offset, n, _calls=calls, _orig=orig):
                _calls.append((abs_offset, n))
                return _orig(abs_offset, n)

            view.read_bytes = counted
            lookup_token_embedding(view, 1)
            readings[name] = sum(n for _, n in calls)
        finally:
            view.close()

    assert readings["small.gguf"] == readings["big.gguf"], (
        f"读字节量随表大小变化：{readings}"
    )
    assert readings["small.gguf"] == (n_embd // QK4_1) * Q4_1_BLOCK_BYTES


# ---------------------------------------------------------------------------
# 8. Q4_1：布局不自洽与不支持的类型
# ---------------------------------------------------------------------------

def test_q4_1_row_elems_not_multiple_of_block_size_raises(tmp_path_factory):
    """行内元素数不是 32 的整数倍 → 报行布局不自洽。"""
    d = tmp_path_factory.mktemp("d05b_embd_q4_1_bad_elems")
    layout = _write_synth_q4_1(d / "bad_elems.gguf", dims=[48, 4])
    view = _open_view(layout)
    try:
        with pytest.raises(GgufLookupError) as exc:
            lookup_token_embedding(view, 0)
        msg = str(exc.value)
        assert "48" in msg, f"错误信息须含行内元素数：{msg}"
        assert "32" in msg, f"错误信息须含块大小：{msg}"
    finally:
        view.close()


def test_q4_1_row_width_inconsistent_raises(tmp_path_factory):
    """行宽与「行内元素数 ÷ 32 × 20 字节」不一致 → 报行宽不自洽。

    样例用三维张量 ``[32, 4, 2]``：按元素总数算出的字节数除以行数得到的
    行宽（40 字节）与按 Q4_1 块布局推出的行宽（20 字节）不一致。
    """
    d = tmp_path_factory.mktemp("d05b_embd_q4_1_bad_width")
    layout = _write_synth_q4_1(d / "bad_width.gguf", dims=[32, 4, 2])
    view = _open_view(layout)
    try:
        with pytest.raises(GgufLookupError) as exc:
            lookup_token_embedding(view, 0)
        msg = str(exc.value)
        assert "行宽" in msg, f"错误信息须指出行宽问题：{msg}"
        assert "40" in msg and "20" in msg, f"错误信息须带实际与应有行宽：{msg}"
    finally:
        view.close()


def test_unsupported_type_raises_and_lists_supported(tmp_path_factory):
    """不支持的量化类型（Q4_0）→ 报 GgufLookupError，文案列出支持的类型。"""
    d = tmp_path_factory.mktemp("d05b_embd_q4_1_bad_type")
    layout = _write_synth_q4_1(d / "bad_type.gguf", dims=[32, 4], type_id=2)
    view = _open_view(layout)
    try:
        with pytest.raises(GgufLookupError) as exc:
            lookup_token_embedding(view, 0)
        msg = str(exc.value)
        assert "Q4_0" in msg, f"错误信息须含实际类型：{msg}"
        assert "Q8_0" in msg and "Q4_1" in msg, f"错误信息须列出支持的类型：{msg}"
    finally:
        view.close()


@pytest.mark.parametrize("bad_id", [-1, 8, 9, 1.5, "3", None])
def test_q4_1_out_of_range_raises_lookup_error(synth_q4_1_default, bad_id):
    """越界 / 非法 token id → GgufLookupError，信息含合法范围。"""
    view = _open_view(synth_q4_1_default)
    try:
        with pytest.raises(GgufLookupError) as exc:
            lookup_token_embedding(view, bad_id)
        msg = str(exc.value)
        assert "[0, 8)" in msg, f"错误信息须含合法范围：{msg}"
        assert repr(bad_id) in msg, f"错误信息须含出错的 token_id：{msg}"
    finally:
        view.close()
