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
