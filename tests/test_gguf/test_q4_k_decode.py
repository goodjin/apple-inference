"""Q4_K CPU 解码单测（卡 D02 之 Q4_K 类型卡，评审返修版）。

评审返修要点（评审 4e5bc34e）：
- 期望值不再与被测代码共用同一错误假设：手算样例按权威源
  llama.cpp ``ggml/src/ggml-quants.c`` ``dequantize_row_q4_K``（第 1529-1551 行）
  与 ``get_scale_min_k4``（第 880 行）的公式独立算，不经被测解码器；
- 新增对官方 ``gguf.quants.Q4_K`` 参考实现的逐块对拍（oracle 独立来源）；
- 真模型抽查对官方参考/独立手算比对。

权威 qs 排布（源码 1541-1548）：4 个 64 元素大组，每组 q[0:32] 低 nibble
共用刻度 scales[is]、q[0:32] 高 nibble 共用刻度 scales[is+1]，随后 q+=32、is+=2。
"""
from __future__ import annotations

import os
import struct
import sys
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from gguf.spec import _BLOCK_TABLE, Q4_K_BLOCK_BYTES, Q4_K_BLOCK_SIZE, Q4_K_TYPE_ID, tensor_nbytes
from gguf.types.q4_k import (
    Q4_K_BLOCK_SIZE as DEC_BLOCK_SIZE,
    Q4_K_BLOCK_BYTES as DEC_BLOCK_BYTES,
    dequantize_q4_k,
    dequantize_q4_k_block,
    dequantize_q4_k_tensor,
    q4_k_num_blocks,
    q4_k_nbytes,
)
from gguf.view import TensorReader, _parse

# 官方参考实现（本机本地源码树，独立 oracle）。不可导入则跳过对拍用例。
_OFFICIAL_GGUF_PY = "/Users/good/local-ai/runtime/strata/install/third_party/llama.cpp/gguf-py"


def _load_official():
    """按文件路径加载官方 gguf/quants.py（绕过本仓 gguf 包名冲突）。

    官方 quants.py 依赖同包的 ``.constants`` 与 ``.lazy``，且两者都叫
    ``gguf``，会被本仓的 ``gguf`` 包遮蔽。这里用 importlib 把官方包的
    ``constants`` / ``lazy`` / ``quants`` 三个子模块以独立名字加载，互不干扰。
    不可用返回 None。
    """
    import importlib.util
    pkg_dir = Path(_OFFICIAL_GGUF_PY) / "gguf"
    quants_path = pkg_dir / "quants.py"
    if not quants_path.exists():
        return None
    try:
        def _load(mod_name, filename):
            spec = importlib.util.spec_from_file_location(mod_name, pkg_dir / filename)
            mod = importlib.util.module_from_spec(spec)
            # 让 .constants / .lazy 这类相对导入解析到 _official_gguf 包下
            mod.__package__ = "_official_gguf"
            sys.modules[mod_name] = mod
            spec.loader.exec_module(mod)
            return mod
        # 先加载被依赖的两个子模块（以官方包名加载，保证 . 相对导入成立）
        _load("_official_gguf.constants", "constants.py")
        _load("_official_gguf.lazy", "lazy.py")
        quants = _load("_official_gguf.quants", "quants.py")
    except Exception:
        return None
    return quants.dequantize, quants.GGMLQuantizationType.Q4_K


_OFFICIAL = _load_official()


# ---------------------------------------------------------------------------
# 合成块构造器：按权威 block_q4_K 布局打包。
# 注意 qs 排布：group g 占字节 [g*32:(g+1)*32]，低 nibble->该组前 32 元素、
# 高 nibble->该组后 32 元素（源码 1546-1547）。
# ---------------------------------------------------------------------------

def _half(x: float) -> bytes:
    return struct.pack("<e", x)


def _pack_q4_k_block(d, dmin, scs, ms, nibbles) -> bytes:
    """nibbles: 256 个 int（0..15），按元素顺序 i 给出。

    元素 i 所属组 g = i // 64；组内位置 p = i % 64：
      p < 32 -> 字节 g*32 + p 的低 nibble
      p >= 32 -> 字节 g*32 + (p-32) 的高 nibble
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
        g = i // 64
        p = i % 64
        if p < 32:
            pos = g * 32 + p
            qs[pos] = v & 0x0F
        else:
            pos = g * 32 + (p - 32)
            qs[pos] |= (v & 0x0F) << 4
    return _half(d) + _half(dmin) + bytes(scales) + bytes(qs)


def _expected_q4_k(d, dmin, scs, ms, nibbles):
    """独立手算：按权威源码 1542-1547 公式，不经被测解码器。

    组 g（0..3）：d1=d*sc[2g], m1=dmin*ms[2g]；d2=d*sc[2g+1], m2=dmin*ms[2g+1]。
    前 32 元素 = d1*nibble - m1；后 32 元素 = d2*nibble - m2。
    """
    out = np.empty(256, dtype=np.float32)
    for g in range(4):
        d1 = d * scs[2 * g]
        m1 = dmin * ms[2 * g]
        d2 = d * scs[2 * g + 1]
        m2 = dmin * ms[2 * g + 1]
        for i in range(32):
            out[g * 64 + i] = d1 * nibbles[g * 64 + i] - m1
            out[g * 64 + 32 + i] = d2 * nibbles[g * 64 + 32 + i] - m2
    return out


def _make_block(d=2.0, dmin=0.5, seed=0):
    rng = np.random.default_rng(seed)
    scs = [1, 2, 3, 4, 5, 6, 7, 8]
    ms = [0, 1, 0, 2, 1, 0, 3, 2]
    nibbles = [int(x) for x in rng.integers(0, 16, size=256)]
    block = _pack_q4_k_block(d, dmin, scs, ms, nibbles)
    exp = _expected_q4_k(d, dmin, scs, ms, nibbles)
    return block, exp


# ---------------------------------------------------------------------------
# ① 手写小样例：独立手算逐元素比对（容差 1e-6）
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


def test_group_scale_boundaries():
    """专门暴露 qs 排布：组间刻度不同，验证高低 nibble 各归其刻度。"""
    d, dmin = 1.0, 0.0
    scs = [1, 2, 3, 4, 5, 6, 7, 8]
    ms = [0] * 8
    nibbles = [0] * 256
    # 组 0 低 nibble=1（刻度 sc[0]=1），组 0 高 nibble=1（刻度 sc[1]=2）
    # 组 1 低 nibble=1（刻度 sc[2]=3），组 1 高 nibble=1（刻度 sc[3]=4）
    for g in range(4):
        nibbles[g * 64 + 0] = 1        # 组 g 第一个元素（低 nibble 段）
        nibbles[g * 64 + 32] = 1       # 组 g 第 33 个元素（高 nibble 段）
    block = _pack_q4_k_block(d, dmin, scs, ms, nibbles)
    out = dequantize_q4_k_block(block)
    exp = _expected_q4_k(d, dmin, scs, ms, nibbles)
    assert np.allclose(out, exp, atol=1e-6)
    # 组 0 前段=sc[0]*1=1，后段=sc[1]*1=2；组 1 前段=3，后段=4
    assert out[0] == 1.0 and out[32] == 2.0
    assert out[64] == 3.0 and out[96] == 4.0


def test_negative_values_present():
    d, dmin = 1.0, 10.0
    scs = [1] * 8
    ms = [1] * 8
    nibbles = [0] * 256  # w = d*1*0 - dmin*1 = -10
    block = _pack_q4_k_block(d, dmin, scs, ms, nibbles)
    out = dequantize_q4_k_block(block)
    assert np.allclose(out, -10.0, atol=1e-6)


def test_zero_block_decodes_to_zero():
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
# ② 首末块边界（多块张量切片一致）
# ---------------------------------------------------------------------------

def test_first_last_middle_block_slices():
    blocks, exps = [], []
    for seed in range(5):
        b, e = _make_block(seed=seed)
        blocks.append(b)
        exps.append(e)
    full = dequantize_q4_k(b"".join(blocks))
    assert np.allclose(full[:256], exps[0], atol=1e-6)
    assert np.allclose(full[-256:], exps[-1], atol=1e-6)
    assert np.allclose(full[2 * 256:3 * 256], exps[2], atol=1e-6)
    for i, e in enumerate(exps):
        assert np.allclose(full[i * 256:(i + 1) * 256], e, atol=1e-6)


# ---------------------------------------------------------------------------
# ③ 非整块形状（rows*256 不整）按 GGUF 语义声明并测
# ---------------------------------------------------------------------------

def test_non_multiple_of_block_shape():
    """元素数非 256 整数倍：按块向上取整解码，尾块零填充后切回 numel。"""
    full_elems = 256 * 2 + 100
    assert q4_k_num_blocks(full_elems) == 3
    b1, e1 = _make_block(seed=10)
    b2, e2 = _make_block(seed=11)
    tail_nibbles = [1] * 100 + [0] * 156
    b3 = _pack_q4_k_block(1.0, 0.0, [1] * 8, [0] * 8, tail_nibbles)
    e3 = _expected_q4_k(1.0, 0.0, [1] * 8, [0] * 8, tail_nibbles)
    raw = b1 + b2 + b3
    full = dequantize_q4_k(raw)
    assert full.shape == (256 * 3,)
    out = full[:full_elems]
    assert out.shape == (full_elems,)
    assert np.allclose(out[:256], e1, atol=1e-6)
    assert np.allclose(out[256:512], e2, atol=1e-6)
    assert np.allclose(out[512:], e3[:100], atol=1e-6)


# ---------------------------------------------------------------------------
# ④ stride/nbytes 与 D01 块表交叉断言
# ---------------------------------------------------------------------------

def test_stride_matches_d01_block_table():
    assert Q4_K_TYPE_ID == 12
    assert DEC_BLOCK_SIZE == 256
    assert DEC_BLOCK_BYTES == 144
    assert _BLOCK_TABLE[12] == (256, 144)
    assert Q4_K_BLOCK_SIZE == 256
    assert Q4_K_BLOCK_BYTES == 144
    for numel in (256, 512, 256 * 3 + 100, 2048 * 512 * 256):
        assert q4_k_nbytes(numel) == tensor_nbytes([numel], Q4_K_TYPE_ID)


def test_num_blocks_rounds_up():
    assert q4_k_num_blocks(256) == 1
    assert q4_k_num_blocks(257) == 2
    assert q4_k_num_blocks(0) == 0


# ---------------------------------------------------------------------------
# 对拍官方 gguf.quants.Q4_K 参考实现（独立 oracle，非被测代码）
# ---------------------------------------------------------------------------

@pytest.mark.skipif(_OFFICIAL is None, reason="官方 gguf.quants 不可导入，跳过对拍")
def test_cross_check_official_reference():
    """与官方 gguf.quants.Q4_K 逐块对拍（独立 oracle）。"""
    dequantize, qtype = _OFFICIAL
    rng = np.random.default_rng(42)
    for seed in range(20):
        b, _ = _make_block(seed=seed)
        arr = np.frombuffer(b, dtype=np.uint8).reshape(1, Q4_K_BLOCK_BYTES)
        ref = dequantize(arr, qtype).ravel()
        out = dequantize_q4_k_block(b)
        assert np.allclose(out, ref, atol=1e-6), (seed, float(np.max(np.abs(out - ref))))


@pytest.mark.skipif(_OFFICIAL is None, reason="官方 gguf.quants 不可导入，跳过对拍")
def test_cross_check_official_realistic_blocks():
    """更接近真值的随机块对拍（随机 d/dmin/scales/nibbles）。"""
    dequantize, qtype = _OFFICIAL
    rng = np.random.default_rng(7)
    for _ in range(20):
        d = float(rng.uniform(0.001, 0.05))
        dmin = float(rng.uniform(0.0, 0.01))
        scs = [int(x) for x in rng.integers(0, 64, size=8)]
        ms = [int(x) for x in rng.integers(0, 64, size=8)]
        nibbles = [int(x) for x in rng.integers(0, 16, size=256)]
        b = _pack_q4_k_block(d, dmin, scs, ms, nibbles)
        arr = np.frombuffer(b, dtype=np.uint8).reshape(1, Q4_K_BLOCK_BYTES)
        ref = dequantize(arr, qtype).ravel()
        out = dequantize_q4_k_block(b)
        assert np.allclose(out, ref, atol=1e-5), float(np.max(np.abs(out - ref)))


# ---------------------------------------------------------------------------
# 张量级解码：经 TensorReader 读真实块字节再解码
# ---------------------------------------------------------------------------

def test_tensor_level_decode_synthetic(tmp_path):
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from gguf_synth import build_gguf

    b1, e1 = _make_block(seed=20)
    b2, e2 = _make_block(seed=21)
    raw = b1 + b2
    p = build_gguf(tmp_path / "q4k.gguf",
                   [("t", [512], "Q4_K", 0)],
                   kv={"general.architecture": "test"},
                   extra_tail=b"", truncate_to=None)
    data = bytearray(p.read_bytes())
    v0 = _parse(p)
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
# ⑤ 真模型抽查（D02_RUN_REAL 门控）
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
def test_real_model_first_last_block():
    """从 blk.0.ffn_gate_exps.weight（Q4_K）读首块+末块，与官方参考/独立手算比对。"""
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

        if _OFFICIAL is not None:
            dequantize, qtype = _OFFICIAL
            for raw_block, out in ((first, out_first), (last, out_last)):
                arr = np.frombuffer(raw_block, dtype=np.uint8).reshape(1, Q4_K_BLOCK_BYTES)
                ref = dequantize(arr, qtype).ravel()
                assert np.allclose(out, ref, atol=1e-5), float(np.max(np.abs(out - ref)))
        else:
            # 官方不可用时退到独立手算（按权威源码公式）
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
                qs = raw_block[16:144]
                exp = np.empty(256, dtype=np.float32)
                for g in range(4):
                    d1 = d * sc[2 * g]; m1 = dmin * m[2 * g]
                    d2 = d * sc[2 * g + 1]; m2 = dmin * m[2 * g + 1]
                    q = qs[g * 32:g * 32 + 32]
                    for i in range(32):
                        exp[g * 64 + i] = d1 * (q[i] & 0x0F) - m1
                        exp[g * 64 + 32 + i] = d2 * (q[i] >> 4) - m2
                assert np.allclose(out, exp, atol=1e-6), float(np.max(np.abs(out - exp)))

        assert np.all(np.isfinite(out_first))
        assert np.all(np.isfinite(out_last))
    finally:
        shard_view.close()
