"""Q4_K CPU 解码单测（卡 D02 之 Q4_K 类型卡，stdlib-only 返修版）。

返修要点（用户 2026-12-17 决定：解码器与测试核心用例只依赖 Python 标准库）：
- 核心用例不再 import numpy：模块顶层只用标准库（struct/math/random），输入与
  期望值不经被测解码器、按权威源 llama.cpp ``ggml/src/ggml-quants.c``
  ``dequantize_row_q4_K``（第 1529-1551 行）与 ``get_scale_min_k4``（第 880 行）
  的公式独立手算；
- 比较口径：|实际 − 参照| ≤ atol + rtol×|参照|，限值为文件顶部常量（见下）；
- 与官方 ``gguf.quants.Q4_K`` 参考实现的逐块对拍（独立 oracle）保留两项，但
  numpy 只在测试函数内 import：缺 numpy 或官方实现不可加载时 pytest.skip 并
  写明原因；
- 真模型抽查保持 D02_RUN_REAL 门控，对官方参考/独立手算比对。

权威 qs 排布（源码 1541-1548）：4 个 64 元素大组，每组 q[0:32] 低 nibble
共用刻度 scales[is]、q[0:32] 高 nibble 共用刻度 scales[is+1]，随后 q+=32、is+=2。
"""
from __future__ import annotations

import math
import os
import random
import struct
import sys
from pathlib import Path

import pytest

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

# ---------------------------------------------------------------------------
# 比较口径（与原 float32 版测试一致）：逐元素判定
#     |实际 − 参照| ≤ atol + rtol×|参照|
#   RTOL=1e-5   —— 沿用原 np.allclose 的默认相对容差；
#   ATOL=1e-6   —— 原手算用例与官方固定刻度对拍的绝对限值；
#   ATOL_LOOSE=1e-5 —— 原官方随机块对拍与真模型抽查的绝对限值。
#   依据：解码器现为双精度算术，参照（官方参考/手算）为 float32 语义，两者
#   之差是 float32 单位舍入量级（相对 ~2^-24），上述限值有量级冗余。
# ---------------------------------------------------------------------------
ATOL = 1e-6
ATOL_LOOSE = 1e-5
RTOL = 1e-5


def _assert_close(actual, expected, *, atol=ATOL, rtol=RTOL, ctx=""):
    """逐元素断言 |actual[i] − expected[i]| ≤ atol + rtol×|expected[i]|。

    返回 (最大绝对误差, 其下标)，供对拍用例打印证据。
    """
    assert isinstance(actual, list), f"{ctx} 返回应为 list[float]，实得 {type(actual)}"
    assert len(actual) == len(expected), f"{ctx} 长度不符：{len(actual)} vs {len(expected)}"
    worst, worst_i = 0.0, -1
    for i, (a, e) in enumerate(zip(actual, expected)):
        diff = abs(a - e)
        if diff > worst:
            worst, worst_i = diff, i
        assert diff <= atol + rtol * abs(e), (
            f"{ctx} 元素 {i}: |{a} − {e}| = {diff} 超限 {atol} + {rtol}×|{e}|"
        )
    return worst, worst_i


# 官方参考实现（本机本地源码树，独立 oracle）。对拍用例内按需加载；
# 缺 numpy 或加载失败则跳过对拍用例（不阻塞核心用例）。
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


def _official_or_skip():
    """对拍前置：缺 numpy 或官方 gguf.quants 不可加载即 pytest.skip（写明原因）。"""
    try:
        import numpy as np  # 官方参考实现与参照数组构造需要 numpy
    except ImportError:
        pytest.skip("官方对拍需要 numpy（本环境未安装 numpy），跳过对拍", allow_module_level=False)
    official = _load_official()
    if official is None:
        pytest.skip("官方 gguf/quants.py 不可加载（文件缺失或加载失败），跳过对拍", allow_module_level=False)
    dequantize, qtype = official
    return np, dequantize, qtype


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
    out = []
    for g in range(4):
        d1 = d * scs[2 * g]
        m1 = dmin * ms[2 * g]
        d2 = d * scs[2 * g + 1]
        m2 = dmin * ms[2 * g + 1]
        for i in range(32):
            out.append(d1 * nibbles[g * 64 + i] - m1)
        for i in range(32):
            out.append(d2 * nibbles[g * 64 + 32 + i] - m2)
    return out


def _ref_unpack_scales(scales: bytes):
    """测试侧独立的 6-bit 刻度拆分（按权威源 get_scale_min_k4，不引用被测代码）。"""
    sc, m = [], []
    for j in range(8):
        if j < 4:
            sc.append(scales[j] & 0x3F)
            m.append(scales[j + 4] & 0x3F)
        else:
            sc.append((scales[j + 4] & 0x0F) | ((scales[j - 4] >> 6) << 4))
            m.append((scales[j + 4] >> 4) | ((scales[j] >> 6) << 4))
    return sc, m


def _ref_expected_from_raw(raw_block: bytes):
    """测试侧独立拆整块手算期望值（官方参考不可用时的退路，不引用被测解码器）。"""
    d = struct.unpack("<e", raw_block[0:2])[0]
    dmin = struct.unpack("<e", raw_block[2:4])[0]
    scs, ms = _ref_unpack_scales(raw_block[4:16])
    nibbles = [0] * Q4_K_BLOCK_SIZE
    qs = raw_block[16:144]
    for g in range(4):
        q = qs[g * 32:(g + 1) * 32]
        for i in range(32):
            nibbles[g * 64 + i] = q[i] & 0x0F
            nibbles[g * 64 + 32 + i] = q[i] >> 4
    return _expected_q4_k(d, dmin, scs, ms, nibbles)


def _make_block(d=2.0, dmin=0.5, seed=0):
    rng = random.Random(seed)
    scs = [1, 2, 3, 4, 5, 6, 7, 8]
    ms = [0, 1, 0, 2, 1, 0, 3, 2]
    nibbles = [rng.randrange(16) for _ in range(256)]
    block = _pack_q4_k_block(d, dmin, scs, ms, nibbles)
    exp = _expected_q4_k(d, dmin, scs, ms, nibbles)
    return block, exp


# ---------------------------------------------------------------------------
# ① 手写小样例：独立手算逐元素比对（atol=1e-6, rtol=1e-5）
# ---------------------------------------------------------------------------

def test_hand_computed_single_block():
    block, exp = _make_block()
    out = dequantize_q4_k_block(block)
    assert isinstance(out, list)
    assert len(out) == 256
    assert all(isinstance(v, float) for v in out)
    _assert_close(out, exp, ctx="手算单块")


def test_hand_computed_two_blocks():
    b1, e1 = _make_block(d=2.0, dmin=0.5, seed=1)
    b2, e2 = _make_block(d=0.25, dmin=1.0, seed=2)
    out = dequantize_q4_k(b1 + b2)
    assert isinstance(out, list)
    assert len(out) == 512
    _assert_close(out[:256], e1, ctx="双块前块")
    _assert_close(out[256:], e2, ctx="双块后块")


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
    _assert_close(out, exp, ctx="刻度边界")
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
    _assert_close(out, [-10.0] * 256, ctx="负值")


def test_zero_block_decodes_to_zero():
    block = _pack_q4_k_block(0.0, 0.0, [0] * 8, [0] * 8, [0] * 256)
    out = dequantize_q4_k_block(block)
    _assert_close(out, [0.0] * 256, ctx="零块")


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
    _assert_close(full[:256], exps[0], ctx="首块")
    _assert_close(full[-256:], exps[-1], ctx="末块")
    _assert_close(full[2 * 256:3 * 256], exps[2], ctx="中块")
    for i, e in enumerate(exps):
        _assert_close(full[i * 256:(i + 1) * 256], e, ctx=f"块 {i}")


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
    assert len(full) == 256 * 3
    out = full[:full_elems]
    assert len(out) == full_elems
    _assert_close(out[:256], e1, ctx="非整块 块1")
    _assert_close(out[256:512], e2, ctx="非整块 块2")
    _assert_close(out[512:], e3[:100], ctx="非整块 尾块")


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
# 对拍官方 gguf.quants.Q4_K 参考实现（独立 oracle，非被测代码）。
# numpy 只在本组测试函数内 import：缺 numpy 或官方实现不可加载即跳过。
# ---------------------------------------------------------------------------

def test_cross_check_official_reference():
    """与官方 gguf.quants.Q4_K 逐块对拍（独立 oracle）。"""
    np, dequantize, qtype = _official_or_skip()
    max_err = 0.0
    for seed in range(20):
        b, _ = _make_block(seed=seed)
        arr = np.frombuffer(b, dtype=np.uint8).reshape(1, Q4_K_BLOCK_BYTES)
        ref = dequantize(arr, qtype).ravel()
        out = dequantize_q4_k_block(b)
        worst, _ = _assert_close(out, ref, ctx=f"官方对拍(固定刻度) seed={seed}")
        max_err = max(max_err, worst)
    print(f"[官方对拍] 固定刻度块 20 块，最大绝对误差 {max_err:.3e}")


def test_cross_check_official_realistic_blocks():
    """更接近真值的随机块对拍（随机 d/dmin/scales/nibbles）。"""
    np, dequantize, qtype = _official_or_skip()
    rng = random.Random(7)
    max_err = 0.0
    for _ in range(20):
        d = rng.uniform(0.001, 0.05)
        dmin = rng.uniform(0.0, 0.01)
        scs = [rng.randrange(64) for _ in range(8)]
        ms = [rng.randrange(64) for _ in range(8)]
        nibbles = [rng.randrange(16) for _ in range(256)]
        b = _pack_q4_k_block(d, dmin, scs, ms, nibbles)
        arr = np.frombuffer(b, dtype=np.uint8).reshape(1, Q4_K_BLOCK_BYTES)
        ref = dequantize(arr, qtype).ravel()
        out = dequantize_q4_k_block(b)
        worst, _ = _assert_close(out, ref, atol=ATOL_LOOSE, ctx="官方对拍(真实随机)")
        max_err = max(max_err, worst)
    print(f"[官方对拍] 随机块 20 块，最大绝对误差 {max_err:.3e}")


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
        assert isinstance(out, list)
        assert len(out) == 512
        _assert_close(out[:256], e1, ctx="张量级 块1")
        _assert_close(out[256:], e2, ctx="张量级 块2")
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

        try:
            import numpy as np  # 官方参考实现需要 numpy；缺则退到独立手算
            official = _load_official()
        except ImportError:
            np, official = None, None
        if official is not None:
            dequantize, qtype = official
            for tag, raw_block, out in (("首块", first, out_first), ("末块", last, out_last)):
                arr = np.frombuffer(raw_block, dtype=np.uint8).reshape(1, Q4_K_BLOCK_BYTES)
                ref = dequantize(arr, qtype).ravel()
                worst, _ = _assert_close(out, ref, atol=ATOL_LOOSE, ctx=f"真模型{tag} vs 官方")
                print(f"[真模型抽查] {tag} vs 官方：最大绝对误差 {worst:.3e}")
        else:
            # 官方参考/numpy 不可用时退到独立手算（按权威源码公式）
            for tag, raw_block, out in (("首块", first, out_first), ("末块", last, out_last)):
                exp = _ref_expected_from_raw(raw_block)
                worst, _ = _assert_close(out, exp, ctx=f"真模型{tag} vs 独立手算")
                print(f"[真模型抽查] {tag} vs 独立手算：最大绝对误差 {worst:.3e}")

        assert all(math.isfinite(v) for v in out_first)
        assert all(math.isfinite(v) for v in out_last)
    finally:
        shard_view.close()
