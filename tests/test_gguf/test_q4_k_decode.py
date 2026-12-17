"""Q4_K CPU 解码单测（卡 D02 之 Q4_K 类型卡）。

覆盖任务专属验收：
① 手写小样例：构造 1-2 个 Q4_K 块（含非默认刻度与负值），用按
   ggml-quants.c dequantize_row_q4_K 公式独立手算的期望值逐元素比对
   （容差 1e-6）；
② 首末块边界：多块张量只解首块/末块/中间块切片一致；
③ 非整块形状（rows*256 不整）按 GGUF 语义（向上取整到整块、尾块零填充
   后切掉）如实声明并测；
④ stride/nbytes 与 D01 块表一致（交叉断言）：
   q4_k_nbytes / Q4_K_BLOCK_BYTES / Q4_K_BLOCK_SIZE 与 gguf.spec._BLOCK_TABLE[12]
   及 tensor_nbytes 对齐；
⑤ 真模型抽查（D02_RUN_REAL 门控）：从主模型挑 blk.0.ffn_gate_exps.weight
   （Q4_K）读首块+末块解码并与自算比对。

全部用例合成字节，不联网、不装依赖（numpy 为仓库已装依赖，见
tests/test_gguf/conftest.py 之外的仓库依赖）；缺 numpy 时跳过。
"""
from __future__ import annotations

import os
import struct
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from gguf.spec import _BLOCK_TABLE, Q4_K_BLOCK_BYTES, Q4_K_BLOCK_SIZE, Q4_K_TYPE_ID, tensor_nbytes
from gguf.q4_k import (
    Q4_K_BLOCK_SIZE as DEC_BLOCK_SIZE,
    Q4_K_BLOCK_BYTES as DEC_BLOCK_BYTES,
    dequantize_q4_k,
    dequantize_q4_k_block,
    dequantize_q4_k_tensor,
    q4_k_nbytes,
    q4_k_num_blocks,
)
from gguf.view import TensorReader, _parse

pytestmark = pytest.mark.skipif(
    "numpy" not in sys.modules, reason="需要 numpy（仓库已装）"
)


# ---------------------------------------------------------------------------
# 合成块构造器：严格按 ggml-common.h block_q4_K 布局 + ggml-quants.c
# dequantize_row_q4_K 公式打包，期望值由独立手算得出（不复用解码器）。
# ---------------------------------------------------------------------------

def _half(x: float) -> bytes:
    return struct.pack("<e", x)


def _pack_q4_k_block(d: float, dmin: float, scs, ms, nibbles) -> bytes:
    """按 block_q4_K 布局打包一个块。

    nibbles: 256 个 int（0..15），元素 i 的字节位置 = 16 + (i//2)，
    低 nibble（i 偶）在前、高 nibble（i 奇）在后。
    """
    assert len(nibbles) == 256
    scales = bytearray(12)
    for j in range(8):
        if j < 4:
            scales[j] = scs[j] & 0x3F
            scales[j + 4] = ms[j] & 0x3F
        else:
            scales[j + 4] = (scales[j + 4] & 0xC0) | (scs[j] & 0x0F) | ((ms[j] & 0x0F) << 4)
            scales[j - 4] = (scales[j - 4] & 0x3F) | ((scs[j] & 0x30) << 2)
            scales[j] = (scales[j] & 0x3F) | ((ms[j] & 0x30) << 2)
    qs = bytearray(128)
    for i, v in enumerate(nibbles):
        pos = i // 2
        if i % 2 == 0:
            qs[pos] = v & 0x0F
        else:
            qs[pos] |= (v & 0x0F) << 4
    return _half(d) + _half(dmin) + bytes(scales) + bytes(qs)


def _expected_q4_k(d: float, dmin: float, scs, ms, nibbles):
    """独立手算期望值：w = (d*sc[m]) * nibble - (dmin*m[m])，m = i//32。"""
    out = np.empty(256, dtype=np.float32)
    for i in range(256):
        m = i // 32
        out[i] = (d * scs[m]) * nibbles[i] - (dmin * ms[m])
    return out


def _make_block(d=2.0, dmin=0.5, seed=0):
    """构造一个含非默认刻度、覆盖 0..15 全 nibble 域的块（含负值）。"""
    rng = np.random.default_rng(seed)
    scs = [1, 2, 3, 4, 5, 6, 7, 8]
    ms = [0, 1, 0, 2, 1, 0, 3, 2]
    nibbles = [int(x) for x in rng.integers(0, 16, size=256)]
    block = _pack_q4_k_block(d, dmin, scs, ms, nibbles)
    exp = _expected_q4_k(d, dmin, scs, ms, nibbles)
    return block, exp


# ---------------------------------------------------------------------------
# 验收①：手写小样例逐元素比对（容差 1e-6）
# ---------------------------------------------------------------------------

def test_hand_computed_single_block():
    block, exp = _make_block()
    out = dequantize_q4_k_block(block)
    assert out.shape == (256,)
    assert out.dtype == np.float32
    assert np.allclose(out, exp, atol=1e-6), float(np.max(np.abs(out - exp)))


def test_hand_computed_two_blocks():
    b1, e1 = _make_block(d=2.0, dmin=0.5, seed=1)
    b2, e2 = _make_block(d=0.25, dmin=1.0, seed=2)
    out = dequantize_q4_k(b1 + b2)
    assert out.shape == (512,)
    assert np.allclose(out[:256], e1, atol=1e-6)
    assert np.allclose(out[256:], e2, atol=1e-6)


def test_negative_values_present():
    """dmin 足够大时解码值必须出现负数（覆盖减法路径）。"""
    d, dmin = 1.0, 10.0
    scs = [1] * 8
    ms = [1] * 8
    nibbles = [0] * 256  # w = d*1*0 - dmin*1 = -10
    block = _pack_q4_k_block(d, dmin, scs, ms, nibbles)
    out = dequantize_q4_k_block(block)
    assert np.allclose(out, -10.0, atol=1e-6)


def test_zero_block_decodes_to_zero():
    """d=dmin=0 的零块必须全零（刻度为 0 时 w=0）。"""
    block = _pack_q4_k_block(0.0, 0.0, [0] * 8, [0] * 8, [0] * 256)
    out = dequantize_q4_k_block(block)
    assert np.allclose(out, 0.0, atol=1e-6)


def test_block_length_mismatch_raises():
    with pytest.raises(ValueError):
        dequantize_q4_k_block(b"\x00" * 143)
    with pytest.raises(ValueError):
        dequantize_q4_k_block(b"\x00" * 145)


def test_multi_block_length_mismatch_raises():
    with pytest.raises(ValueError):
        dequantize_q4_k(b"\x00" * 143)


# ---------------------------------------------------------------------------
# 验收②：首末块边界（多块张量切片一致）
# ---------------------------------------------------------------------------

def test_first_last_middle_block_slices():
    blocks = []
    exps = []
    for seed in range(5):
        b, e = _make_block(seed=seed)
        blocks.append(b)
        exps.append(e)
    raw = b"".join(blocks)
    full = dequantize_q4_k(raw)
    n_blocks = len(blocks)
    # 首块
    assert np.allclose(full[:256], exps[0], atol=1e-6)
    # 末块
    assert np.allclose(full[(n_blocks - 1) * 256:], exps[-1], atol=1e-6)
    # 中间块（第 3 块）
    assert np.allclose(full[2 * 256:3 * 256], exps[2], atol=1e-6)
    # 逐块一致
    for i, e in enumerate(exps):
        assert np.allclose(full[i * 256:(i + 1) * 256], e, atol=1e-6)


# ---------------------------------------------------------------------------
# 验收③：非整块形状（rows*256 不整）按 GGUF 语义声明并测
# ---------------------------------------------------------------------------

def test_non_multiple_of_block_shape():
    """元素数不是 256 整数倍时：按块向上取整解码，尾块零填充后切掉。

    GGUF/ggml 的张量大小按块计字节（tensor_nbytes 向上取整），解码时尾块
    不足的 256 个元素位置按零填充，最终结果切回 numel 长度。
    """
    # 两个整块 + 100 个元素（尾块只有 100 个有效元素，156 个零填充）
    full_elems = 256 * 2 + 100
    n_blocks = q4_k_num_blocks(full_elems)
    assert n_blocks == 3
    # 构造：前两块正常，第三块前 100 个 nibble=1、其余 0，d=1,dmin=0,sc=1,m=0
    b1, e1 = _make_block(seed=10)
    b2, e2 = _make_block(seed=11)
    tail_nibbles = [1] * 100 + [0] * 156
    b3 = _pack_q4_k_block(1.0, 0.0, [1] * 8, [0] * 8, tail_nibbles)
    e3 = _expected_q4_k(1.0, 0.0, [1] * 8, [0] * 8, tail_nibbles)
    raw = b1 + b2 + b3
    full = dequantize_q4_k(raw)
    assert full.shape == (256 * 3,)
    # 切回 numel
    out = full[:full_elems]
    assert out.shape == (full_elems,)
    assert np.allclose(out[:256], e1, atol=1e-6)
    assert np.allclose(out[256:512], e2, atol=1e-6)
    # 尾块前 100 个 = 1*1*1 - 0 = 1，其后 156 个零填充（被切掉）
    assert np.allclose(out[512:], e3[:100], atol=1e-6)
    assert out[512:].shape == (100,)


# ---------------------------------------------------------------------------
# 验收④：stride/nbytes 与 D01 块表交叉断言
# ---------------------------------------------------------------------------

def test_stride_matches_d01_block_table():
    assert Q4_K_TYPE_ID == 12
    assert DEC_BLOCK_SIZE == 256
    assert DEC_BLOCK_BYTES == 144
    assert _BLOCK_TABLE[12] == (256, 144)
    assert Q4_K_BLOCK_SIZE == 256
    assert Q4_K_BLOCK_BYTES == 144
    # tensor_nbytes 与 q4_k_nbytes 对齐（整块与非整块）
    for numel in (256, 512, 256 * 3 + 100, 2048 * 512 * 256):
        assert q4_k_nbytes(numel) == tensor_nbytes([numel], Q4_K_TYPE_ID)


def test_num_blocks_rounds_up():
    assert q4_k_num_blocks(256) == 1
    assert q4_k_num_blocks(257) == 2
    assert q4_k_num_blocks(0) == 0


# ---------------------------------------------------------------------------
# 张量级解码：经 TensorReader 读真实块字节再解码
# ---------------------------------------------------------------------------

def test_tensor_level_decode_synthetic(tmp_path):
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from gguf_synth import build_gguf

    b1, e1 = _make_block(seed=20)
    b2, e2 = _make_block(seed=21)
    raw = b1 + b2
    # build_gguf 会把张量数据区按 offset 起算补零；offset=0 时数据区就是 raw，
    # 因此直接以 raw 作为文件尾（extra_tail 追加在补零之后，这里用 0 长度）。
    p = build_gguf(tmp_path / "q4k.gguf",
                   [("t", [512], "Q4_K", 0)],
                   kv={"general.architecture": "test"},
                   extra_tail=b"", truncate_to=None)
    # 上面 builder 只补了 288 字节的零，不是我们的 raw；直接把数据区覆写为 raw。
    data = bytearray(p.read_bytes())
    # 数据区从 header_end 开始（= 张量目录结束处），覆写前 288 字节为 raw。
    from gguf.view import _parse as _pp
    v0 = _pp(p)
    header_end = v0.header_end
    v0.close()
    data[header_end:header_end + 288] = raw
    p.write_bytes(bytes(data))
    v = _parse(p)
    try:
        t = v.tensor("t")
        assert t.nbytes == 288
        reader = TensorReader(v)
        out = dequantize_q4_k_tensor(reader, t)
        assert out.shape == (512,)
        assert np.allclose(out[:256], e1, atol=1e-6)
        assert np.allclose(out[256:], e2, atol=1e-6)
    finally:
        v.close()


def test_tensor_level_decode_wrong_type_raises(tmp_path):
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from gguf_synth import build_gguf

    p = build_gguf(tmp_path / "f32.gguf",
                   [("t", [4], "F32", 0)],
                   kv={"general.architecture": "test"})
    v = _parse(p)
    try:
        t = v.tensor("t")
        reader = TensorReader(v)
        with pytest.raises(ValueError):
            dequantize_q4_k_tensor(reader, t)
    finally:
        v.close()


# ---------------------------------------------------------------------------
# 验收⑤：真模型抽查（D02_RUN_REAL 门控）
# ---------------------------------------------------------------------------

_REAL_MODEL = Path("/Users/good/local-ai/models/qwen4-35b-a3b-gguf")
_REAL_SHARDS = [
    "Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf",
    "Qwen4-35B-A3B-Q4_K_M-00002-of-00003.gguf",
    "Qwen4-35B-A3B-Q4_K_M-00003-of-00003.gguf",
]

pytestmark_real = pytest.mark.skipif(
    not os.environ.get("D02_RUN_REAL")
    or not all((_REAL_MODEL / s).exists() for s in _REAL_SHARDS),
    reason="设 D02_RUN_REAL=1 且三主分片就位才跑真模型抽查",
)


@pytestmark_real
def test_real_model_first_last_block(tmp_path):
    """从 blk.0.ffn_gate_exps.weight（Q4_K）读首块+末块，与自算公式比对。"""
    # 该张量在 00002 分片；直接单分片解析拿字节（合并视图不提供跨分片字节读取）。
    shard_view = _parse(_REAL_MODEL / _REAL_SHARDS[1])
    try:
        t = shard_view.tensor("blk.0.ffn_gate_exps.weight")
        assert t.type == "Q4_K"
        reader = TensorReader(shard_view)
        n_blocks = q4_k_num_blocks(t.numel)
        first = reader.read_block(t, 0, Q4_K_BLOCK_BYTES)
        last = reader.read_block(t, n_blocks - 1, Q4_K_BLOCK_BYTES)
        out_first = dequantize_q4_k_block(first)
        out_last = dequantize_q4_k_block(last)
        # 自算公式逐元素复核（不复用解码器内部循环）
        for raw_block, out in ((first, out_first), (last, out_last)):
            d = np.frombuffer(raw_block[0:2], dtype="<f2").astype(np.float32)[0]
            dmin = np.frombuffer(raw_block[2:4], dtype="<f2").astype(np.float32)[0]
            scales = raw_block[4:16]
            sc = np.empty(8, dtype=np.float32)
            m = np.empty(8, dtype=np.float32)
            for j in range(8):
                if j < 4:
                    sc[j] = scales[j] & 0x3F
                    m[j] = scales[j + 4] & 0x3F
                else:
                    sc[j] = (scales[j + 4] & 0x0F) | ((scales[j - 4] >> 6) << 4)
                    m[j] = (scales[j + 4] >> 4) | ((scales[j] >> 6) << 4)
            exp = np.empty(256, dtype=np.float32)
            qs = raw_block[16:144]
            for i in range(256):
                byte = qs[i // 2]
                nib = (byte & 0x0F) if i % 2 == 0 else (byte >> 4)
                mm = i // 32
                exp[i] = (d * sc[mm]) * nib - (dmin * m[mm])
            assert np.allclose(out, exp, atol=1e-6), float(np.max(np.abs(out - exp)))
        # 真块解码结果应是有限 float32（无 NaN/inf）
        assert np.all(np.isfinite(out_first))
        assert np.all(np.isfinite(out_last))
    finally:
        shard_view.close()
