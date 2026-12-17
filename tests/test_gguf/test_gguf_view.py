"""gguf/ 只读视图的专属单测（卡 D01）。

全部用合成 GGUF 假文件跑，不依赖真实模型；真模型只做一次只读解析冒烟
（见 test_gguf_real_models.py，缺文件即跳过）。

覆盖 D01 专属验收：
- 头（magic/version/tensor_count/kv_count）、键值、张量目录正确解析；
- 分片模型逐分片解析、张量目录含分片归属；
- 四类拒绝各一例：截断 / 重复张量名 / 超长字段 / 偏移溢出；
- 错误信息可定位（含出错字段/张量名/偏移值）。
"""
from __future__ import annotations

import pytest

from gguf import (
    GgufView,
    build_sharded_view,
    GgufDuplicateTensorError,
    GgufFieldTooLargeError,
    GgufFormatError,
    GgufOffsetOverflowError,
    GgufTruncatedError,
)
from gguf.spec import tensor_nbytes

from .gguf_synth import build_gguf

pytestmark = pytest.mark.usefixtures("tmp_path")


# --- 正常解析 --------------------------------------------------------------

def test_parse_header_kv_and_tensor_dir(tmp_path):
    p = build_gguf(
        tmp_path / "m.gguf",
        tensors=[
            ("blk.0.attn_q.weight", [4, 8], "F32", 0),
            ("token_embd.weight", [4], "F16", 0),
        ],
        kv={"general.architecture": "qwen4exp", "general.name": "toy", "block_count": 3},
    )
    from gguf.view import _parse
    view = _parse(p)
    try:
        assert view.version == 3
        assert view.n_tensors == 2
        assert view.n_kv == 3
        assert view.kv_get("general.architecture") == "qwen4exp"
        assert view.kv_get("block_count") == 3
        assert view.kv_get("missing", "x") == "x"
        names = [t.name for t in view.tensors]
        assert names == ["blk.0.attn_q.weight", "token_embd.weight"]
        q = view.tensors[0]
        assert q.dims == [4, 8]
        assert q.type == "F32"
        assert q.type_id == 0
        assert q.numel == 32
        assert view.type_counts() == {"F32": 1, "F16": 1}
        assert view.layer_ids() == [0]
        assert "blk.0.attn_q.weight" in view._tensor_index
        with pytest.raises(KeyError):
            view.tensor("nope.weight")
    finally:
        view.close()


def test_tensor_nbytes_known_and_unknown():
    assert tensor_nbytes([4, 8], 0) == 32 * 4       # F32
    assert tensor_nbytes([256, 4], 12) == 144 * 4    # Q4_K: 每 256 元素 144 字节
    assert tensor_nbytes([0], 0) == 0
    # 未知类型（如 IQ4_NL=20 在估算表内，取一个真不在表里的码）
    assert tensor_nbytes([4], 999) is None


def test_tensor_nbytes_block_sizes_match_ggml_source():
    """复核 _BLOCK_TABLE 与权威源 ggml.c type_traits 逐项一致（Q1 返修回归）。

    block_size/type_size 来自 llama.cpp ggml-common.h 各 block 的 static_assert：
      IQ4_NL(20)=(32,18)——QK4_NL=32，half(2)+qs[16]=18（此前错记为 (256,132)）。
      IQ4_XS(23)=(256,136)——half(2)+u16(2)+QK_K/64(4)+QK_K/2(128)=136（此前 144）。
      Q4_0(2)=(32,18)、Q8_0(8)=(32,34)、Q4_K(12)=(256,144) 等逐项核对无误。
    """
    # (type_id, numel, 期望字节)
    cases = [
        (20, 32, 18),        # IQ4_NL 一个块
        (20, 64, 36),        # IQ4_NL 两个块
        (23, 256, 136),      # IQ4_XS 一个超块
        (2, 32, 18),         # Q4_0
        (8, 32, 34),         # Q8_0
        (12, 256, 144),      # Q4_K
        (0, 4, 16),          # F32
        (30, 2, 4),          # BF16
    ]
    for tid, numel, nbytes in cases:
        assert tensor_nbytes([numel], tid) == nbytes, (tid, numel)


def test_bad_magic_and_version(tmp_path):
    from gguf.view import _parse
    bad_magic = build_gguf(tmp_path / "bad.gguf", [], magic=b"XXXX")
    with pytest.raises(GgufFormatError):
        _parse(bad_magic).close()
    bad_ver = build_gguf(tmp_path / "v.gguf", [], version=99)
    with pytest.raises(GgufFormatError):
        _parse(bad_ver).close()


def test_unknown_ggml_type_rejected(tmp_path):
    # 用一个不在 GGML_TYPES 里的类型码：通过直接写张量条目绕过名称表。
    import struct
    from gguf.view import _parse
    buf = bytearray(b"GGUF")
    buf += struct.pack("<I", 3)
    buf += struct.pack("<Q", 1)   # n_tensors
    buf += struct.pack("<Q", 0)   # n_kv
    nb = b"x.weight"
    buf += struct.pack("<Q", len(nb)) + nb
    buf += struct.pack("<I", 1)   # n_dims
    buf += struct.pack("<Q", 4)
    buf += struct.pack("<I", 999)  # unknown type
    buf += struct.pack("<Q", 0)
    p = tmp_path / "ut.gguf"
    p.write_bytes(bytes(buf))
    with pytest.raises(GgufFormatError):
        _parse(p).close()


# --- 四类拒绝：截断 / 重复名 / 超长字段 / 偏移溢出 --------------------------

def test_reject_truncated_header(tmp_path):
    # 只写前 5 字节：magic 读到了，version 读一半 -> 截断
    from gguf.view import _parse
    p = build_gguf(tmp_path / "t.gguf", [("a", [1], "F32", 0)], truncate_to=5)
    with pytest.raises(GgufTruncatedError) as ei:
        _parse(p)
    assert "截断" in str(ei.value)


def test_reject_truncated_tensor_dir(tmp_path):
    # n_tensors 声明 1 个张量，但文件在张量名中途截断
    from gguf.view import _parse
    p = build_gguf(tmp_path / "t.gguf", [("blk.0.attn_q.weight", [4, 8], "F32", 0)],
                   truncate_to=20)
    with pytest.raises(GgufTruncatedError) as ei:
        _parse(p)
    assert "截断" in str(ei.value) or "tensor" in str(ei.value)


def test_reject_kv_count_overstates_file(tmp_path):
    # 头声明 n_kv=5，实际 0 个 KV -> 读键名时截断
    from gguf.view import _parse
    p = build_gguf(tmp_path / "t.gguf", [], n_kv_field=5)
    with pytest.raises(GgufTruncatedError):
        _parse(p).close()


def test_reject_duplicate_tensor_name(tmp_path):
    from gguf.view import _parse
    p = build_gguf(tmp_path / "dup.gguf", [
        ("blk.0.attn_q.weight", [4, 8], "F32", 0),
        ("blk.0.attn_q.weight", [4, 8], "F32", 0),
    ])
    with pytest.raises(GgufDuplicateTensorError) as ei:
        _parse(p)
    msg = str(ei.value)
    assert "blk.0.attn_q.weight" in msg
    assert "重复" in msg


def test_reject_oversized_key_string(tmp_path):
    # 键名长度字段声明一个超大值 -> 超长字符串拒绝
    import struct
    from gguf.view import _parse
    buf = bytearray(b"GGUF")
    buf += struct.pack("<I", 3)
    buf += struct.pack("<Q", 0)   # n_tensors
    buf += struct.pack("<Q", 1)   # n_kv
    buf += struct.pack("<Q", (1 << 30))  # key length huge
    p = tmp_path / "big.gguf"
    p.write_bytes(bytes(buf))
    with pytest.raises(GgufFieldTooLargeError):
        _parse(p).close()


def test_reject_oversized_string_value(tmp_path):
    from gguf.view import _parse
    # 键正常，值类型 str，值长度字段超大
    import struct
    buf = bytearray(b"GGUF")
    buf += struct.pack("<I", 3)
    buf += struct.pack("<Q", 0)
    buf += struct.pack("<Q", 1)
    kb = b"general.name"
    buf += struct.pack("<Q", len(kb)) + kb
    buf += struct.pack("<I", 8)   # str
    buf += struct.pack("<Q", (1 << 33))  # value length huge
    p = tmp_path / "bigval.gguf"
    p.write_bytes(bytes(buf))
    with pytest.raises(GgufFieldTooLargeError):
        _parse(p).close()


def test_reject_offset_overflow(tmp_path):
    # 张量声明的字节数越过文件末尾：offset 很大但文件很小（用 truncate_to 控制）
    from gguf.view import _parse
    p = build_gguf(tmp_path / "ovf.gguf", [
        ("blk.0.attn_q.weight", [4], "F32", 1 << 20),  # offset ~1MB
    ], extra_tail=b"\x00" * 32, truncate_to=90)       # 文件只有 90 字节
    with pytest.raises(GgufOffsetOverflowError) as ei:
        _parse(p)
    assert "blk.0.attn_q.weight" in str(ei.value)


def test_offset_within_file_ok(tmp_path):
    # 反例：offset 在文件内（即便张量数据不全），不报溢出（数据区不读）
    from gguf.view import _parse
    p = build_gguf(tmp_path / "ok.gguf", [
        ("a", [4], "F32", 0),
    ], extra_tail=b"\x00" * 1024)
    view = _parse(p)
    try:
        assert view.overflow == []
    finally:
        view.close()


# --- 分片模型 --------------------------------------------------------------

def test_sharded_view_orders_and_tags_shards(tmp_path):
    main = "/x/main"
    s1 = build_gguf(tmp_path / "m-00001.gguf",
                    [("blk.0.attn_q.weight", [4, 8], "F32", 0)],
                    kv={"general.architecture": "qwen4exp"}, split_no=0, split_count=3)
    s2 = build_gguf(tmp_path / "m-00002.gguf",
                    [("blk.1.attn_q.weight", [4, 8], "F32", 0)],
                    split_no=1, split_count=3)
    s0 = build_gguf(tmp_path / "m-00000.gguf",
                    [("blk.2.attn_q.weight", [4, 8], "F32", 0)],
                    split_no=2, split_count=3)
    # 乱序传入，build 应按 split.no 排序
    sv = build_sharded_view([s2, s0, s1], label="main")
    try:
        assert sv.n_shards == 3
        assert [t.shard_index for t in sv.tensors] == [0, 1, 2]
        assert [t.shard for t in sv.tensors] == [
            s1.name, s2.name, s0.name
        ]
        assert sv.type_counts() == {"F32": 3}
        assert sv.layer_ids() == [0, 1, 2]
        assert len(sv.kv_summary()) == 3
    finally:
        sv.close()


def test_sharded_view_single_file(tmp_path):
    # 单文件无 split KV：自成一组
    p = build_gguf(tmp_path / "single.gguf", [("token_embd.weight", [4], "F16", 0)])
    sv = build_sharded_view([p], label="mtp")
    try:
        assert sv.n_shards == 1
        assert sv.tensors[0].shard == p.name
        assert sv.tensors[0].shard_index is None  # 无 split KV
    finally:
        sv.close()


def test_sharded_view_rejects_cross_file_dup(tmp_path):
    a = build_gguf(tmp_path / "a.gguf", [("blk.0.attn_q.weight", [4], "F32", 0)],
                   split_no=0, split_count=2)
    b = build_gguf(tmp_path / "b.gguf", [("blk.0.attn_q.weight", [4], "F32", 0)],
                   split_no=1, split_count=2)
    with pytest.raises(GgufDuplicateTensorError):
        build_sharded_view([a, b], label="main").close()


def test_shard_count_one_is_single(tmp_path):
    # split.count==1 不算分片成员，按独立文件处理
    p = build_gguf(tmp_path / "solo.gguf", [("a", [4], "F32", 0)], split_no=0, split_count=1)
    sv = build_sharded_view([p], label="mtp")
    try:
        assert sv.n_shards == 1
    finally:
        sv.close()


# --- 分片完整性校验（N1） ---------------------------------------------------

def test_shard_missing_file_rejected(tmp_path):
    # split.count=3 但只给 2 个分片 -> 数量不符，报可定位错误
    s0 = build_gguf(tmp_path / "s0.gguf", [("a", [4], "F32", 0)], split_no=0, split_count=3)
    s1 = build_gguf(tmp_path / "s1.gguf", [("b", [4], "F32", 0)], split_no=1, split_count=3)
    with pytest.raises(GgufFormatError) as ei:
        build_sharded_view([s0, s1], label="main")
    assert "分片数不符" in str(ei.value) and "split.count=3" in str(ei.value)


def test_shard_duplicate_no_rejected(tmp_path):
    # 两个分片都标 split.no=0 -> 编号重复
    a = build_gguf(tmp_path / "a.gguf", [("a", [4], "F32", 0)], split_no=0, split_count=2)
    b = build_gguf(tmp_path / "b.gguf", [("b", [4], "F32", 0)], split_no=0, split_count=2)
    with pytest.raises(GgufFormatError) as ei:
        build_sharded_view([a, b], label="main")
    assert "split.no 重复" in str(ei.value)


def test_shard_noncontiguous_no_rejected(tmp_path):
    # 3 个文件但编号 {0,1,3} 缺 2 -> 数量够、编号不连续
    s0 = build_gguf(tmp_path / "s0.gguf", [("a", [4], "F32", 0)], split_no=0, split_count=3)
    s1 = build_gguf(tmp_path / "s1.gguf", [("b", [4], "F32", 0)], split_no=1, split_count=3)
    s3 = build_gguf(tmp_path / "s3.gguf", [("c", [4], "F32", 0)], split_no=3, split_count=3)
    with pytest.raises(GgufFormatError) as ei:
        build_sharded_view([s0, s1, s3], label="main")
    assert "不连续" in str(ei.value) and "缺失 [2]" in str(ei.value)


def test_shard_out_of_range_no_rejected(tmp_path):
    # 3 个文件编号 {0,1,3}：3 越出 0..2，多余 [3]
    s0 = build_gguf(tmp_path / "s0.gguf", [("a", [4], "F32", 0)], split_no=0, split_count=3)
    s1 = build_gguf(tmp_path / "s1.gguf", [("b", [4], "F32", 0)], split_no=1, split_count=3)
    s3 = build_gguf(tmp_path / "s3.gguf", [("c", [4], "F32", 0)], split_no=3, split_count=3)
    with pytest.raises(GgufFormatError) as ei:
        build_sharded_view([s0, s1, s3], label="main")
    assert "多余 [3]" in str(ei.value)


# --- 只读字节块读取（按需，不整表载入） -----------------------------------

def test_read_bytes_and_reader(tmp_path):
    from gguf.view import _parse, TensorReader
    # 用大张量（offset 占满）使数据区起点紧跟张量目录，payload 即数据区内容。
    payload = bytes(range(256)) * 4  # 1024 bytes
    # 张量 [256] F32 = 1024 字节，offset 0；auto-pad 让文件 = header_end + 1024，
    # 数据区第 0 字节起就是全零（auto-pad），再用 extra_tail 追加 payload 不可控。
    # 改为：直接读 auto-pad 出来的数据区（全零），验证 read_bytes/TensorReader 边界。
    p = build_gguf(tmp_path / "rb.gguf", [("a", [256], "F32", 0)])
    view = _parse(p)
    try:
        tr = TensorReader(view)
        t = view.tensors[0]
        assert t.nbytes == 1024
        # F32 block_size=1, type_size=4：读前 4 个元素 = 16 字节
        raw = tr.read_elements(t, start_elem=0, n=4, ggml_type="F32")
        assert len(raw) == 16
        assert raw == b"\x00" * 16  # auto-pad 区
        # read_bytes 绝对偏移：数据区起点读 16 字节
        assert view.read_bytes(view.data_offset, 16) == b"\x00" * 16
        with pytest.raises(GgufOffsetOverflowError):
            view.read_bytes(view.file_size + 100, 4)
    finally:
        view.close()


def test_unknown_ggml_type_for_reader_raises(tmp_path):
    from gguf.view import _parse, TensorReader
    p = build_gguf(tmp_path / "x.gguf", [("a", [4], "F32", 0)], extra_tail=b"\x00" * 64)
    view = _parse(p)
    try:
        tr = TensorReader(view)
        t = view.tensors[0]
        with pytest.raises(GgufFormatError):
            tr.read_elements(t, 0, 4, ggml_type="NOT_A_TYPE")
    finally:
        view.close()
