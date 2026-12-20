"""Q4_1 类型卡（D02）的专属单测。

核心用例全部用合成 Q4_1 字节、只用标准库；官方对拍在函数内延迟加载 numpy 与
官方 gguf-py（本机 llama.cpp 源码树自带，只读导入、不安装），缺任一即
pytest.skip 并写明原因；真模型抽查由 D02_RUN_REAL 门控（缺文件跳过）。

覆盖本卡 8 项验收：
① 手工构造块，期望由测试内**独立抄录**的公式与独立 fp16 解码（struct ``'<e'``）
   手算，不调用被测实现：d 取 1.0、0.5、负值、fp16 最大值 65504、fp16 最小
   次正规数；m 分别取 0、非零、负值；qs 覆盖全部 16 种 nibble 组合且低/高
   nibble 不同（抓「前后 16 个元素接反」）；
② 长度边界 n=1/31/32/33/63/64/65/127/129：末块只产出落在 n 内的元素；
③ 多块相邻块用不同 d/m（抓块步长差一）；块间无填充（stride 恰 20 字节）；
④ 非法输入：n<0、data 不足抛 ValueError（带位置）；data 不是 bytes、n 不是
   整数按现有类型卡的 Python 原生口径抛 TypeError；
⑤ 极值：fp16 d/m 取 ±inf、NaN，传播断言按源码语义（C 端 float 乘加的
   IEEE-754 传播：0×inf=NaN、inf−inf=NaN、NaN 传染）；
⑥ 官方对拍：环境有 numpy 与官方 gguf 时，同一批随机块逐值比对；
⑦ 真模型抽查（D02_RUN_REAL 门控）：小模型（pocket 0.3B，qwen3 架构）路径
   先查 B02 modelmap.json 的 small 条目，找不到即跳过；用 D01 视图确认某
   张量类型码是 3，取首块与末块，期望用 f.seek 直读 20 字节按独立公式手算；
⑧ 失败信息带位置。
"""
from __future__ import annotations

import importlib.util
import json
import math
import os
import struct
import sys
import types
from pathlib import Path

import pytest

from gguf.spec import _BLOCK_TABLE, tensor_nbytes
from gguf.types import (
    Q4_1_BLOCK_ELEMS,
    Q4_1_BLOCK_SIZE,
    Q4_1_TYPE_ID,
    dequantize_row_q4_1,
)

# --- 权威源公式（测试内独立抄录，不 import 被测模块） -------------------------
# ggml-quants.c:479-497 dequantize_row_q4_1：y[i*qk+j] = (qs[j]&0xF)*d + m，
# y[i*qk+j+qk/2] = (qs[j]>>4)*d + m；块布局 ggml-common.h:202-211（d、m 各
# 2 字节 fp16 小端 + qs[16]）。
INDEPENDENT_TOL = 1e-12

# --- 官方对拍限值（文件顶部常量，注明依据） ----------------------------------
# 依据：nibble 整数 × fp16 精确 d 的乘积在 float32/float64 均逐位精确（≤15 位
# 有效位），但加 m 与 C 端 float32 收尾可差 ±1 个 float32 ulp（相对 ~1.2e-7）：
# 本实现用双精度承载、不收尾到 float32，官方 gguf-py 按 float32 计算。
# rtol=1e-6 吸收该 float32 舍入差，不是数值误差预算；atol=0。
Q4_1_ATOL = 0.0
Q4_1_RTOL = 1e-6

# 本机 llama.cpp 源码树自带的官方 gguf-py（只读导入，不安装、不联网）。
_OFFICIAL_GGUF_PY_ROOT = Path(
    "/Users/good/local-ai/runtime/strata/install/third_party/llama.cpp/gguf-py"
)


# --- 合成块工具 ---------------------------------------------------------------

def _pack_block(d_float: float, m_float: float, qs: bytes) -> bytes:
    """把一个块打包成 20 字节：fp16 小端 d + fp16 小端 m + 16 字节 nibble 载荷。"""
    assert len(qs) == Q4_1_BLOCK_SIZE - 4
    return struct.pack("<2e", d_float, m_float) + qs


def _fp16_exact(v: float) -> float:
    """把 float 钉到 fp16 的精确值（先打包再解包），保证手算与实现同源。"""
    return struct.unpack("<e", struct.pack("<e", v))[0]


def _hand_decode(raw: bytes) -> list:
    """独立手算：按块布局用 struct 解 d/m，按独立抄录的公式逐元素算期望。

    与被测实现零共享（不 import、不调用 gguf.types.q4_1 的任何符号）。
    """
    out = []
    for b in range(len(raw) // Q4_1_BLOCK_SIZE):
        base = b * Q4_1_BLOCK_SIZE
        d, m = struct.unpack_from("<2e", raw, base)
        qs = raw[base + 4: base + Q4_1_BLOCK_SIZE]
        for j in range(Q4_1_BLOCK_SIZE - 4):
            out.append((qs[j] & 0xF) * d + m)   # 前 16 个元素：低 nibble
        for j in range(Q4_1_BLOCK_SIZE - 4):
            out.append((qs[j] >> 4) * d + m)    # 后 16 个元素：高 nibble
    return out


def _qs_low_high_diff() -> bytes:
    """16 字节载荷：低 nibble 扫 0..15、高 nibble 扫 15..0（逐字节低≠高）。

    覆盖全部 16 种 nibble 组合，且每个字节的低/高 nibble 不同：若实现把
    「前 16 个元素取低 nibble」错成取高 nibble（前后两半接反），本载荷下
    元素 j 与元素 j+16 的期望互换，逐值比对必失败。
    """
    return bytes(((15 - j) << 4) | j for j in range(16))


def _compare(got, expected, ctx):
    """逐元素比对；NaN 按位相等处理（NaN==NaN 为 False，需显式比）。"""
    assert len(got) == len(expected), ctx
    for i, (g, w) in enumerate(zip(got, expected)):
        if isinstance(w, float) and math.isnan(w):
            assert math.isnan(g), (ctx, i, g, w)
        else:
            assert g == w, (ctx, i, g, w)


# --- 块布局常量与 D01 块表交叉一致 -------------------------------------------

def test_block_constants_cross_check_d01_block_table():
    """D02 Q4_1 的块常量与 D01 块表 _BLOCK_TABLE[3]=(32,20) 逐项一致。"""
    assert Q4_1_TYPE_ID == 3
    assert Q4_1_BLOCK_ELEMS == 32
    assert Q4_1_BLOCK_SIZE == 20
    assert _BLOCK_TABLE[Q4_1_TYPE_ID] == (32, 20)
    # 字节数口径：32 元素 = 1 块 = 20 字节；不足一块按一块计（D01 tensor_nbytes）
    assert tensor_nbytes([32], Q4_1_TYPE_ID) == Q4_1_BLOCK_SIZE == 20
    assert tensor_nbytes([1], Q4_1_TYPE_ID) == 20
    assert tensor_nbytes([64], Q4_1_TYPE_ID) == 2 * Q4_1_BLOCK_SIZE == 40


# --- 验收①：独立手算对照（d × m 代表取值 × 全 nibble 组合） ------------------

_QS_DIFF = _qs_low_high_diff()


@pytest.mark.parametrize(
    "d_raw,m_raw",
    [
        (1.0, 0.0),        # d 基准、m 零
        (0.5, 0.0),        # d 非整数标度
        (1.0, 3.25),       # m 非零
        (1.0, -3.25),      # m 负值
        (-2.0, 0.0),       # d 负值
        (-0.5, 10.0),      # d 负 + m 非零
        (65504.0, -65504.0),  # fp16 最大值 d、负 fp16 最大值 m（乘加不溢出）
        (2.0 ** -24, 1.0),    # fp16 最小正次正规数 d（m 非零可暴露舍入位差）
    ],
)
def test_hand_computed_scale_min_variants(d_raw, m_raw):
    """d/m 代表取值组合：全块 32 元素与独立手算逐元素一致（含 NaN 按位比）。"""
    d, m = _fp16_exact(d_raw), _fp16_exact(m_raw)
    blk = _pack_block(d, m, _QS_DIFF)
    out = dequantize_row_q4_1(blk, Q4_1_BLOCK_ELEMS)
    expected = _hand_decode(blk)
    assert len(out) == Q4_1_BLOCK_ELEMS
    _compare(out, expected, (d_raw, m_raw))
    assert all(isinstance(v, float) for v in out)


def test_all_16_nibble_combos_low_and_high_positions():
    """低 nibble→前半、高 nibble→后半：16 个下标在两个半区逐一命中。"""
    d, m = 1.0, 0.0
    blk = _pack_block(d, m, _QS_DIFF)
    out = dequantize_row_q4_1(blk, Q4_1_BLOCK_ELEMS)
    for j in range(16):
        assert out[j] == float(j), j          # 低 nibble=j 决定前半
        assert out[j + 16] == float(15 - j), j  # 高 nibble=15-j 决定后半
        assert out[j] != out[j + 16], j       # 低≠高：前后接反立即暴露


def test_low_and_high_swapped_would_fail():
    """防回归锚点：若前后 16 个元素接反（高 nibble 在前），期望序列必不匹配。"""
    blk = _pack_block(1.0, 0.0, _QS_DIFF)
    out = dequantize_row_q4_1(blk, Q4_1_BLOCK_ELEMS)
    swapped = [float(15 - j) for j in range(16)] + [float(j) for j in range(16)]
    assert out != swapped  # 实现若某天接反，与本断言一起失败
    assert out == [float(j) for j in range(16)] + [float(15 - j) for j in range(16)]


# --- 验收②：长度边界（末块只产出落在 n 内的元素） -----------------------------

def _five_blocks_bytes() -> bytes:
    """5 个块：相邻块 d/m 逐块不同、nibble 模式逐块可预测（验收②③共用）。"""
    scales = [(1.0, 0.0), (-0.5, 2.0), (0.25, -1.0), (2.0, 0.5), (-1.0, -0.25)]
    blocks = []
    for b, (d_raw, m_raw) in enumerate(scales):
        low = [(b + j) % 16 for j in range(16)]
        high = [(15 - b - j) % 16 for j in range(16)]
        qs = bytes(((h << 4) | l) for l, h in zip(low, high))
        blocks.append(_pack_block(_fp16_exact(d_raw), _fp16_exact(m_raw), qs))
    return b"".join(blocks)


@pytest.mark.parametrize("n", [1, 31, 32, 33, 63, 64, 65, 127, 129])
def test_partial_n_boundaries_independent_expectation(n):
    """n=1..129 边界：期望取自测试内独立手算完整解码的前 n 个元素。

    n=1/31 落在首块内；n=32 整块；n=33 跨到第 2 块；n=63/64/65 跨第 2/3 块；
    n=127 需 4 块（末块产出 31 个元素）；n=129 需 5 块（末块产出 1 个元素）。
    「末块按整块 20 字节读、只产出落在 n 内的元素」在跨块时同样成立：被测
    输出应等于完整解码序列的前 n 个元素；且末块缺 1 字节即拒绝。
    """
    data = _five_blocks_bytes()
    n_blocks_needed = (n + Q4_1_BLOCK_ELEMS - 1) // Q4_1_BLOCK_ELEMS
    assert n_blocks_needed * Q4_1_BLOCK_SIZE <= len(data) == 100

    out = dequantize_row_q4_1(data, n)
    assert len(out) == n
    full = _hand_decode(data)  # 独立手算，与被测实现零共享
    _compare(out, full[:n], n)
    # 字节口径：末块 20 字节必须齐全，缺 1 字节即拒绝（信息带需要/缺与块序号）
    need = n_blocks_needed * Q4_1_BLOCK_SIZE
    with pytest.raises(ValueError) as ei:
        dequantize_row_q4_1(data[:need - 1], n)
    msg = str(ei.value)
    assert f"需要 {need} 字节" in msg and "缺 1" in msg \
        and f"块序号 {n_blocks_needed - 1}" in msg


def test_zero_elements_returns_empty():
    assert dequantize_row_q4_1(b"", 0) == []
    assert dequantize_row_q4_1(_five_blocks_bytes(), 0) == []


# --- 验收③：多块步长与块间无填充 ----------------------------------------------

def test_multi_block_adjacent_blocks_have_distinct_d_m():
    """3 块整行解码与独立手算逐元素一致；相邻块 d/m 不同（抓块步长差一）。"""
    data = _five_blocks_bytes()
    out = dequantize_row_q4_1(data[:60], 96)  # 取前 3 块
    expected = _hand_decode(data[:60])
    _compare(out, expected, "3-blocks")
    # 代表点：三块的块头 d/m 逐块不同，取各块代表元素核对（低 nibble 按块内
    # 模式 (b+p)%16，高 nibble 按 (15-b-p)%16，与 _five_blocks_bytes 一致）
    assert out[0] == 0 * 1.0 + 0.0            # 块0 元素0：低 nibble=(0+0)%16=0
    assert out[15] == 15 * 1.0 + 0.0          # 块0 元素15：低 nibble=15
    assert out[32] == 1 * (-0.5) + 2.0        # 块1 元素0：低 nibble=(1+0)%16=1
    assert out[47] == 0 * (-0.5) + 2.0        # 块1 元素15：低 nibble=(1+15)%16=0
    assert out[64] == 2 * 0.25 + (-1.0)       # 块2 元素0：低 nibble=(2+0)%16=2
    assert out[79] == 1 * 0.25 + (-1.0)       # 块2 元素15：低 nibble=(2+15)%16=1


def test_block_stride_is_exactly_20_no_padding():
    """块间无填充：整行解码与逐块单独解码拼接逐元素一致（stride 恰 20 字节）。"""
    data = _five_blocks_bytes()
    whole = dequantize_row_q4_1(data, 160)
    per_block = []
    for b in range(5):
        per_block.extend(
            dequantize_row_q4_1(data[b * 20:(b + 1) * 20], Q4_1_BLOCK_ELEMS))
    _compare(whole, per_block, "stride-20")
    # 若 stride 被错当 18/22，上面拼接必然错位失败；再锚一个边界字节：
    # 第 20 字节（块1 的 d 低字节）不是块0 载荷的一部分。
    assert data[20] == struct.pack("<e", -0.5)[0]


# --- 验收④：非法输入口径 -------------------------------------------------------

def test_negative_n_raises_with_position():
    """n 为负：抛 ValueError，信息带出问题的 n 本身。"""
    with pytest.raises(ValueError) as ei:
        dequantize_row_q4_1(b"\x00" * Q4_1_BLOCK_SIZE, -1)
    assert "n=-1" in str(ei.value)


def test_insufficient_bytes_raises_with_block_position():
    """data 不足：抛 ValueError，信息带需要/仅/缺与首个出问题的块序号。"""
    # n=32 需 1 块 20 字节，实给 19
    with pytest.raises(ValueError) as ei:
        dequantize_row_q4_1(b"\x00" * 19, 32)
    msg = str(ei.value)
    assert "需要 20 字节" in msg and "仅 19 字节" in msg and "块序号 0" in msg
    # n=64 需 2 块 40 字节，实给 39（末块差 1 字节 → 首个出问题的是块 1）
    with pytest.raises(ValueError) as ei:
        dequantize_row_q4_1(b"\x00" * 39, 64)
    msg = str(ei.value)
    assert "需要 40 字节" in msg and "仅 39 字节" in msg and "块序号 1" in msg
    # n 越界（n 与 data 不匹配）：按 n 所需块数计字节，不足即拒绝
    with pytest.raises(ValueError) as ei:
        dequantize_row_q4_1(b"\x00" * 40, 65)   # 需 3 块 60 字节，实有 40
    assert "需要 60 字节" in str(ei.value) and "仅 40 字节" in str(ei.value)
    # 恰好匹配则不抛
    assert len(dequantize_row_q4_1(b"\x00" * 40, 64)) == 64


def test_non_bytes_data_raises_typeerror():
    """data 不是 bytes：按现有类型卡的 Python 原生口径抛 TypeError。"""
    for bad in (123, None, 3.14, ["\x00"] * 20):
        with pytest.raises(TypeError):
            dequantize_row_q4_1(bad, 32)  # type: ignore[arg-type]


def test_non_integer_n_raises_typeerror():
    """n 不是整数：按现有类型卡的 Python 原生口径抛 TypeError（不做静默截断）。"""
    data = _pack_block(1.0, 0.0, _QS_DIFF)
    for bad in (32.5, "32", None):
        with pytest.raises(TypeError):
            dequantize_row_q4_1(data, bad)  # type: ignore[arg-type]


# --- 验收⑤：fp16 极值（±inf、NaN）的传播 ---------------------------------------
# 依据：权威源在 C 端按 float 做 x0*d + m，IEEE-754 基本运算的传播规则在
# Python 双精度与 C float 上一致：0×inf=NaN、(±inf)×正整数=±inf、
# inf+(−inf)=NaN、任何含 NaN 的运算结果为 NaN。期望按同规则独立手算。

def test_inf_scale_propagation():
    """d=+inf、m=0：nibble 0 → 0×inf=NaN；nibble>0 → +inf（低、高半区都验）。"""
    blk = _pack_block(math.inf, 0.0, _QS_DIFF)
    out = dequantize_row_q4_1(blk, Q4_1_BLOCK_ELEMS)
    _compare(out, _hand_decode(blk), "d=+inf")
    assert math.isnan(out[0])            # 低半 nibble=0（qs[0] 低 4 位）：0*inf+0 = NaN
    assert out[1] == math.inf            # 低半 nibble=1：1*inf+0 = +inf
    assert out[15] == math.inf           # 低半 nibble=15
    assert out[16] == math.inf           # 高半 nibble=15（qs[0] 高 4 位=15）
    assert math.isnan(out[31])           # 高半 nibble=0（qs[15] 高 4 位）：0*inf+0 = NaN


def test_inf_minus_inf_makes_nan():
    """d=+inf、m=-inf：正 nibble → inf−inf=NaN；nibble 0 → 0×inf=NaN；全 NaN。"""
    blk = _pack_block(math.inf, -math.inf, _QS_DIFF)
    out = dequantize_row_q4_1(blk, Q4_1_BLOCK_ELEMS)
    _compare(out, _hand_decode(blk), "d=+inf,m=-inf")
    assert all(math.isnan(v) for v in out)


def test_nan_m_propagates_everywhere():
    """m=NaN：任何 nibble 的乘加都被 NaN 传染，全块 NaN。"""
    for d_raw in (1.0, -0.5, math.inf):
        blk = _pack_block(d_raw, math.nan, _QS_DIFF)
        out = dequantize_row_q4_1(blk, Q4_1_BLOCK_ELEMS)
        _compare(out, _hand_decode(blk), ("m=NaN", d_raw))
        assert all(math.isnan(v) for v in out)


def test_minus_inf_scale_propagation():
    """d=-inf、m=0：nibble 0 → NaN（0×−inf）；nibble>0 → −inf。"""
    blk = _pack_block(-math.inf, 0.0, _QS_DIFF)
    out = dequantize_row_q4_1(blk, Q4_1_BLOCK_ELEMS)
    _compare(out, _hand_decode(blk), "d=-inf")
    assert math.isnan(out[0])
    assert out[1] == -math.inf
    assert out[16] == -math.inf          # 高半 nibble=15


def test_inf_m_with_finite_d():
    """m=+inf、d 有限：nibble 0 → 0+inf=+inf；其余 → 有限+inf=+inf（无 NaN）。"""
    blk = _pack_block(0.5, math.inf, _QS_DIFF)
    out = dequantize_row_q4_1(blk, Q4_1_BLOCK_ELEMS)
    _compare(out, _hand_decode(blk), "m=+inf")
    assert all(v == math.inf for v in out)


# --- 官方 gguf-py 只读加载（函数内延迟导入，缺即跳过并写明原因） --------------

def _load_official():
    """只读加载本机源码树自带的官方 gguf-py quants，返回 (np, mod, reason)。

    成功时 reason 为 None；失败时前两项为 None，reason 写明原因（供 pytest.skip）。
    用合成包名把 constants/quants 挂成独立模块：不进 sys.path、不与本仓库顶层
    ``gguf`` 包冲突、不安装任何东西；只加载这两个子模块，绕开完整包 ``__init__``
    对 tqdm/pyyaml/requests 的依赖。
    """
    try:
        import numpy as np
    except ImportError as e:
        return None, None, f"缺 numpy（{e}）；本环境核心结论由手算对照承担"
    pkg_dir = _OFFICIAL_GGUF_PY_ROOT / "gguf"
    if not (pkg_dir / "quants.py").exists():
        return None, None, f"本机源码树无官方 gguf-py（{_OFFICIAL_GGUF_PY_ROOT}）"
    name = "_official_gguf_q4_1"
    mod = sys.modules.get(name)
    if mod is None:
        try:
            pkg = types.ModuleType(name)
            pkg.__path__ = [str(pkg_dir)]
            sys.modules[name] = pkg
            for sub in ("constants", "quants"):
                spec = importlib.util.spec_from_file_location(
                    f"{name}.{sub}", pkg_dir / f"{sub}.py")
                m = importlib.util.module_from_spec(spec)
                sys.modules[f"{name}.{sub}"] = m
                spec.loader.exec_module(m)
                setattr(pkg, sub, m)
            for _k in dir(pkg.quants):
                if not _k.startswith("_"):
                    setattr(pkg, _k, getattr(pkg.quants, _k))
        except Exception as e:  # noqa: BLE001 —— 任何加载失败都如实转成 skip 原因
            sys.modules.pop(name, None)
            return None, None, f"官方 gguf-py 加载失败（{type(e).__name__}: {e}）"
        mod = pkg
    return np, mod, None


def _official_ref(np, official, data: bytes):
    """官方 dequantize 的参照值（float 列表）。"""
    ref = official.dequantize(
        np.frombuffer(data, dtype=np.uint8),
        official.GGMLQuantizationType.Q4_1,
    )
    return [float(v) for v in ref]


# --- 验收⑥：官方对拍 ---------------------------------------------------------

def test_official_gguf_cross_check():
    """合成 8 块随机字节与官方 gguf-py dequantize 逐值比较（|差| ≤ rtol×|参照|）。"""
    np, official, reason = _load_official()
    if official is None:
        pytest.skip(f"官方对拍跳过：{reason}")
    rng = __import__("random").Random(20261217)  # 固定种子，可复现
    blocks = []
    for _b in range(8):
        d = _fp16_exact(rng.uniform(-8.0, 8.0))
        m = _fp16_exact(rng.uniform(-4.0, 4.0))
        qs = bytes(rng.randrange(256) for _ in range(Q4_1_BLOCK_SIZE - 4))
        blocks.append(_pack_block(d, m, qs))
    data = b"".join(blocks)
    n = 8 * Q4_1_BLOCK_ELEMS
    got = dequantize_row_q4_1(data, n)
    ref = _official_ref(np, official, data)
    assert len(ref) == n
    for i, (g, r) in enumerate(zip(got, ref)):
        assert abs(g - r) <= Q4_1_ATOL + Q4_1_RTOL * abs(r), (i, g, r)


# --- 验收⑦：真模型抽查（D02_RUN_REAL 门控） -----------------------------------
# 小模型路径查证（按任务口径）：先看 B02 modelmap.json 的 small/pocket/qwen3
# 条目；两处 modelmap（主仓 .runs 与 integration worktree .runs）都没有该条目
# 且无 C04 tf-embd 日志可查时，按 oracle/README.md 与 oracle/run_export.sh 写明的
# 小模型标准路径作为最后一个候选兜底；命中即返回，文件不存在时行为不变（跳过
# 并写明查证过程）。

_MODELMAP_CANDIDATES = [
    Path("/Users/good/local-ai/apps/apple-inference/.runs/B02-modelmap/modelmap.json"),
    Path("/Users/good/local-ai/apps/apple-inference/.worktrees/integration/.runs/B02-modelmap/modelmap.json"),
]

# oracle/README.md（表格「小模型」行）与 oracle/run_export.sh（SMALL_MODEL 变量）
# 写明的标准路径，作为 modelmap 查证之后的最后一个候选兜底。
_DOC_SMALL_MODEL_PATH = Path(
    "/Users/good/local-ai/models/mnn-pocket-0.3b-gguf/MNN-Pocket-0.3B-Instruct-Q4_1.gguf"
)


def _find_small_q4_1_model():
    """从 B02 modelmap.json 找 small（pocket 0.3B / qwen3）模型的 gguf 路径。

    返回 (路径, 查证说明)；找不到时 (None, 说明)。只读，不改任何文件。
    """
    trails = []
    for mm in _MODELMAP_CANDIDATES:
        if not mm.exists():
            trails.append(f"{mm} 不存在")
            continue
        try:
            data = json.loads(mm.read_text())
        except (OSError, ValueError) as e:
            trails.append(f"{mm} 读取失败（{type(e).__name__}: {e}）")
            continue
        model_dir = data.get("model_dir", "")
        results = data.get("results", {})
        for fname, info in results.items():
            arch = str(info.get("arch", ""))
            name = str(info.get("name", ""))
            size_label = str(info.get("size_label", ""))
            if arch == "qwen3" or "pocket" in name.lower() or "0.3b" in name.lower() \
                    or "0.3b" in size_label.lower():
                p = Path(model_dir) / fname
                trails.append(f"{mm} 命中 small 条目 {name}（arch={arch}）→ {p}")
                if p.exists():
                    return p, "；".join(trails)
        trails.append(f"{mm} 无 small/pocket/qwen3 条目（arch 集合："
                      f"{sorted({str(v.get('arch', '')) for v in results.values()})}）")
    # modelmap 查证之后，按文档标准路径兜底（oracle/README.md 与 run_export.sh）。
    if _DOC_SMALL_MODEL_PATH.exists():
        trails.append(f"modelmap 无条目，按文档路径命中 → {_DOC_SMALL_MODEL_PATH}")
        return _DOC_SMALL_MODEL_PATH, "；".join(trails)
    trails.append(f"modelmap 无条目，文档标准路径 {_DOC_SMALL_MODEL_PATH} 不存在")
    return None, "；".join(trails)


@pytest.mark.skipif(
    not os.environ.get("D02_RUN_REAL"),
    reason="设 D02_RUN_REAL=1 且小模型就位才跑 Q4_1 真模型抽查",
)
def test_real_small_model_first_and_last_block():
    """小模型某 Q4_1 张量首块与末块：期望用 f.seek 直读 20 字节独立手算。

    张量与块位置由 D01 视图目录推出（只用视图确认类型码与取块），期望不走
    视图：按对齐后的数据区基址 + 张量 offset + 块序号×20 直接 seek 读原始
    字节，与被测实现零共享。找不到小模型文件即跳过并写明查证过程。
    """
    import dataclasses

    from gguf.view import TensorReader, _parse

    path, trail = _find_small_q4_1_model()
    if path is None:
        pytest.skip(f"真模型缺 small/pocket/qwen3 路径，跳过。查证：{trail}")
    view = _parse(path)
    try:
        entry = next((t for t in view.tensors
                      if t.type_id == Q4_1_TYPE_ID and t.type == "Q4_1"
                      and t.numel >= Q4_1_BLOCK_ELEMS), None)
        if entry is None:
            pytest.skip(f"{path.name} 中未找到类型码 3（Q4_1）的张量（结构可能已变）")
        assert entry.dims[0] % Q4_1_BLOCK_ELEMS == 0
        n_blocks = entry.numel // Q4_1_BLOCK_ELEMS
        # 数据区基址：GGUF 张量 offset 以「按 general.alignment（缺省 32）对齐
        # 后的数据区」为基准（view.py 注释 N3：data_offset 未含对齐填充）。
        alignment = int(view.kv_get("general.alignment") or 32)
        base = (view.header_end + alignment - 1) // alignment * alignment
        reading_view = (
            view if base == view.data_offset
            else dataclasses.replace(view, data_offset=base)
        )
        tr = TensorReader(reading_view)
        for label, bi in (("first", 0), ("last", n_blocks - 1)):
            raw = tr.read_block(entry, bi, Q4_1_BLOCK_SIZE)
            assert len(raw) == Q4_1_BLOCK_SIZE
            # 期望不走视图：同一直读口径用 f.seek 从文件再取 20 字节，独立手算
            abs_off = base + entry.offset + bi * Q4_1_BLOCK_SIZE
            with open(path, "rb") as f:
                f.seek(abs_off)
                raw_direct = f.read(Q4_1_BLOCK_SIZE)
            assert raw_direct == raw, (label, bi)
            expected = _hand_decode(raw_direct)
            got = dequantize_row_q4_1(raw, Q4_1_BLOCK_ELEMS)
            assert len(got) == Q4_1_BLOCK_ELEMS
            for i, (g, w) in enumerate(zip(got, expected)):
                assert g == pytest.approx(w, rel=1e-6, abs=0.0), \
                    (path.name, entry.name, label, bi, i, g, w)
            # 官方实现可用时对拍该块（不可用不阻塞真模型抽查本身）
            np, official, _reason = _load_official()
            if official is not None:
                ref = _official_ref(np, official, raw)
                for i, (g, rv) in enumerate(zip(got, ref)):
                    assert abs(g - rv) <= Q4_1_ATOL + Q4_1_RTOL * abs(rv), \
                        (path.name, entry.name, label, bi, i, g, rv)
    finally:
        view.close()
