"""IQ4_NL 类型卡（D02）的专属单测。

核心用例全部用合成 IQ4_NL 字节、只用标准库；官方对拍在函数内延迟加载
numpy 与官方 gguf-py（本机 llama.cpp 源码树自带，只读导入、不安装），
缺任一即 pytest.skip 并写明原因；真模型抽查由 D02_RUN_REAL 门控（缺文件跳过）。

覆盖 D02 IQ4_NL 专属验收：
① LUT 在测试里按源码独立抄录（ggml-common.h:1120-1122），16 个下标分别在
   低 nibble 与高 nibble 位置逐一命中；d 取 1.0、-1.0、0、fp16 最大值 65504、
   fp16 次正规数，期望值独立手算逐元素比对；
② 多块行：首块、末块、中间块逐值对照；
③ 错误口径：块长不符、data 长度非整块（字节不足）、n 越界（含负 n），
   错误信息带首个出问题的位置；n 非 32 整数倍与 Q8_0 同口径（末块只产出
   实际存在的元素，块字节必须齐全）；边界 n=1/31/33/127/129 有专项用例，
   期望由测试内独立手算生成，不调用被测实现；
④ 与 D01 一致：``gguf.spec._BLOCK_TABLE[20] == (32, 18)``；
⑤ 官方对拍：合成若干块与官方 dequantize 逐值比较
   （|实际−参照| ≤ atol + rtol×|参照|，限值为文件顶部常量）；
⑥ 真模型（D02_RUN_REAL 门控）：per_layer_token_embd 第 0 行与最后一行
   各 72 字节，解码得 128 个有限值，手算对照 + 官方对拍（可用时），
   行号/基址全部由张量目录与 KV 推出，不写死偏移。
"""
from __future__ import annotations

import importlib.util
import math
import os
import struct
import sys
import types
from pathlib import Path

import pytest

from gguf.spec import _BLOCK_TABLE, tensor_nbytes
from gguf.types import (
    IQ4_NL_BLOCK_ELEMS,
    IQ4_NL_BLOCK_SIZE,
    IQ4_NL_TYPE_ID,
    dequantize_row_iq4_nl,
)

# --- 权威源 LUT（ggml-common.h:1120-1122，kvalues_iq4nl，16 项 int8）---------
# 测试里独立抄录，不 import 被测模块的表，避免同源错误互相掩盖。
LUT_IQ4_NL = (-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113)

# 手算与实现用同一表达式（fp16 标度 × 整数，逐位精确），容差只吸收比较噪声。
TOL = 1e-12

# --- 官方对拍限值（文件顶部常量，注明依据） ----------------------------------
# 依据：LUT 为整数、标度 d 为 fp16 精确值，d×LUT 乘积有效位 ≤ 18 位，binary32 与
# binary64 均可精确表示，本实现与官方实现理论上逐位相同，故 atol=0；
# rtol=1e-6 只吸收官方实现（np.float32 数组）与本实现（float 列表）之间的
# 表示转换裕量，不是数值误差预算。
IQ4NL_ATOL = 0.0
IQ4NL_RTOL = 1e-6

# 本机 llama.cpp 源码树自带的官方 gguf-py（只读导入，不安装、不联网）。
_OFFICIAL_GGUF_PY_ROOT = Path(
    "/Users/good/local-ai/runtime/strata/install/third_party/llama.cpp/gguf-py"
)


# --- 合成块工具 ---------------------------------------------------------------

def _pack_block(d_float: float, qs: bytes) -> bytes:
    """把一个块打包成 18 字节：fp16 小端标度 d + 16 字节 nibble 载荷。"""
    assert len(qs) == IQ4_NL_BLOCK_SIZE - 2
    return struct.pack("<e", d_float) + qs


def _qs_from_nibbles(low, high) -> bytes:
    """拼 16 字节载荷：qs[j] = high[j] << 4 | low[j]（低 nibble 在低位）。"""
    assert len(low) == len(high) == IQ4_NL_BLOCK_SIZE - 2
    return bytes(((h << 4) | l) for l, h in zip(low, high))


def _fp16_exact(d_float: float) -> float:
    """把 float 钉到 fp16 的精确值（先打包再解包），保证手算与实现同源。"""
    return struct.unpack("<e", struct.pack("<e", d_float))[0]


def _hand_decode_row(raw: bytes) -> list:
    """独立手算：按块布局用 struct 解 d，按权威源公式查 LUT，与被测实现零共享。"""
    out = []
    for b in range(len(raw) // IQ4_NL_BLOCK_SIZE):
        base = b * IQ4_NL_BLOCK_SIZE
        d = struct.unpack_from("<e", raw, base)[0]
        qs = raw[base + 2: base + IQ4_NL_BLOCK_SIZE]
        for j in range(IQ4_NL_BLOCK_SIZE - 2):
            out.append(d * LUT_IQ4_NL[qs[j] & 0xF])   # 前 16 个元素：低 nibble
        for j in range(IQ4_NL_BLOCK_SIZE - 2):
            out.append(d * LUT_IQ4_NL[qs[j] >> 4])    # 后 16 个元素：高 nibble
    return out


# --- 块布局常量与 D01 块表交叉一致 -------------------------------------------

def test_block_constants_cross_check_d01_block_table():
    """D02 的块常量与 D01 块表 _BLOCK_TABLE[20]=(32,18) 逐项一致。"""
    assert IQ4_NL_TYPE_ID == 20
    assert IQ4_NL_BLOCK_ELEMS == 32
    assert IQ4_NL_BLOCK_SIZE == 18
    assert _BLOCK_TABLE[IQ4_NL_TYPE_ID] == (32, 18)
    # D05-prep.02 真模型口径交叉验证：一行 128 元素 = 4 块 = 72 字节；
    # per_layer_token_embd [128,160003584] 的声明字节数应为 11520258048。
    assert tensor_nbytes([128], IQ4_NL_TYPE_ID) == 4 * IQ4_NL_BLOCK_SIZE == 72
    assert tensor_nbytes([128, 160003584], IQ4_NL_TYPE_ID) == 11520258048


# --- 验收①：16 个 LUT 下标在低/高 nibble 位置逐一命中 ------------------------

def test_low_nibble_maps_all_16_lut_indices():
    """低 nibble → 前半（元素 0..15）：16 个下标逐一命中；高 nibble=0 → 后半全为 LUT[0]。"""
    blk = _pack_block(1.0, _qs_from_nibbles(list(range(16)), [0] * 16))
    out = dequantize_row_iq4_nl(blk, IQ4_NL_BLOCK_ELEMS)
    assert len(out) == IQ4_NL_BLOCK_ELEMS
    for j in range(16):
        assert out[j] == float(LUT_IQ4_NL[j]), j          # 低 nibble 在前半
        assert out[j + 16] == float(LUT_IQ4_NL[0]), j     # 高 nibble=0 在后半


def test_high_nibble_maps_all_16_lut_indices():
    """高 nibble → 后半（元素 16..31）：16 个下标逐一命中；低 nibble=0 → 前半全为 LUT[0]。"""
    blk = _pack_block(1.0, _qs_from_nibbles([0] * 16, list(range(16))))
    out = dequantize_row_iq4_nl(blk, IQ4_NL_BLOCK_ELEMS)
    for j in range(16):
        assert out[j] == float(LUT_IQ4_NL[0]), j          # 低 nibble=0 在前半
        assert out[j + 16] == float(LUT_IQ4_NL[j]), j     # 高 nibble 在后半


def test_nibble_order_within_one_byte():
    """同一字节内：低 nibble 决定前半对应元素，高 nibble 决定后半对应元素。"""
    blk = _pack_block(1.0, _qs_from_nibbles([3] + [0] * 15, [9] + [0] * 15))
    out = dequantize_row_iq4_nl(blk, IQ4_NL_BLOCK_ELEMS)
    assert out[0] == float(LUT_IQ4_NL[3])      # qs[0] 低 nibble=3
    assert out[16] == float(LUT_IQ4_NL[9])     # qs[0] 高 nibble=9
    assert out[1] == float(LUT_IQ4_NL[0])      # qs[1] 低 nibble=0


# --- 验收①续：标度 d 的代表取值（含 fp16 最大值与次正规数） ------------------

@pytest.mark.parametrize("d_raw", [1.0, -1.0, 0.0, 65504.0])
def test_scale_variants_hand_computed(d_raw):
    """d=1.0/-1.0/0/fp16 最大值：全块 32 元素与独立手算逐位一致。"""
    d = _fp16_exact(d_raw)
    low = list(range(16))
    high = list(range(15, -1, -1))
    blk = _pack_block(d, _qs_from_nibbles(low, high))
    out = dequantize_row_iq4_nl(blk, IQ4_NL_BLOCK_ELEMS)
    expected = [d * LUT_IQ4_NL[j] for j in range(16)] + \
               [d * LUT_IQ4_NL[15 - j] for j in range(16)]
    assert len(out) == IQ4_NL_BLOCK_ELEMS
    for i, (g, w) in enumerate(zip(out, expected)):
        assert abs(g - w) <= TOL, (d_raw, i, g, w)
    assert all(isinstance(v, float) for v in out)
    assert all(math.isfinite(v) for v in out), d_raw


def test_scale_fp16_subnormal_hand_computed():
    """fp16 次正规数标度：期望值按解包后的精确 d 独立手算。"""
    d = _fp16_exact(2.0 ** -24)  # fp16 最小正次正规数 2^-24
    assert d > 0 and math.isfinite(d)
    low = list(range(16))
    high = [7] * 16
    blk = _pack_block(d, _qs_from_nibbles(low, high))
    out = dequantize_row_iq4_nl(blk, IQ4_NL_BLOCK_ELEMS)
    expected = [d * LUT_IQ4_NL[j] for j in range(16)] + [d * LUT_IQ4_NL[7]] * 16
    for i, (g, w) in enumerate(zip(out, expected)):
        assert abs(g - w) <= TOL, (i, g, w)


# --- 验收②：多块行——首块、末块、中间块逐值对照 -------------------------------

def _three_blocks():
    """3 个块：块0 d=1.0 全下标扫低 nibble；块1 d=-0.5 负值段；块2 d=2.0 高 nibble 扫描。"""
    b0 = _pack_block(1.0, _qs_from_nibbles(list(range(16)), [15] * 16))
    b1 = _pack_block(-0.5, _qs_from_nibbles([0, 1, 2, 3, 4, 5, 6, 7] * 2, [1, 3, 5, 7, 9, 11, 13, 15] * 2))
    b2 = _pack_block(2.0, _qs_from_nibbles([1, 0] * 8, list(range(16))))
    return b0 + b1 + b2, b0, b1, b2


def test_multi_block_first_middle_last_match_hand():
    """3 块整行解码与独立手算逐元素一致；代表点核对首/中/末块。"""
    data, _b0, _b1, _b2 = _three_blocks()
    out = dequantize_row_iq4_nl(data, 96)
    expected = _hand_decode_row(data)
    assert len(out) == 96
    for i, (g, w) in enumerate(zip(out, expected)):
        assert abs(g - w) <= TOL, (i, g, w)
    # 首块首元素 / 中间块首元素 / 末块高 nibble 段的代表点核对
    assert abs(out[0] - 1.0 * LUT_IQ4_NL[0]) <= TOL        # 块0 元素0：低 nibble=0
    assert abs(out[32] - (-0.5) * LUT_IQ4_NL[0]) <= TOL    # 块1 元素0：低 nibble=0
    assert abs(out[80] - 2.0 * LUT_IQ4_NL[0]) <= TOL       # 块2 元素16：高 nibble=0
    assert abs(out[94] - 2.0 * LUT_IQ4_NL[14]) <= TOL      # 块2 元素30：高 nibble=14
    assert abs(out[95] - 2.0 * LUT_IQ4_NL[15]) <= TOL      # 块2 元素31：高 nibble=15


def test_first_and_last_block_slice_consistent():
    """整块行解码与「只切首块 / 只切末块」子切片解码逐元素一致。"""
    data, b0, _b1, b2 = _three_blocks()
    whole = dequantize_row_iq4_nl(data, 96)
    assert whole[:32] == pytest.approx(dequantize_row_iq4_nl(b0, 32), abs=TOL)
    assert whole[64:] == pytest.approx(dequantize_row_iq4_nl(b2, 32), abs=TOL)


def test_middle_block_slice_consistent():
    """中间块：整行中间 32 与单独解码该块逐元素一致。"""
    data, _b0, b1, _b2 = _three_blocks()
    whole = dequantize_row_iq4_nl(data, 96)
    mid = dequantize_row_iq4_nl(b1, 32)
    assert whole[32:64] == pytest.approx(mid, abs=TOL)


# --- 验收③：非整块形状与错误口径 ---------------------------------------------

def test_partial_trailing_block_uses_present_elements():
    """n 非 32 整数倍（同 Q8_0 口径）：末块只解码实际存在的元素，返回长度 n。"""
    data, _b0, _b1, _b2 = _three_blocks()
    out = dequantize_row_iq4_nl(data, 40)   # 32（整块）+ 8（末块前 8 个低 nibble）
    assert len(out) == 40
    exp_tail = [(-0.5) * LUT_IQ4_NL[j] for j in (0, 1, 2, 3, 4, 5, 6, 7)]
    assert out[:32] == pytest.approx(dequantize_row_iq4_nl(data[:18], 32), abs=TOL)
    for i, (g, w) in enumerate(zip(out[32:], exp_tail)):
        assert abs(g - w) <= TOL, (i, g, w)


@pytest.mark.parametrize("n", [1, 31, 33, 127, 129])
def test_partial_n_boundaries_independent_expectation(n):
    """n=1/31/33/127/129 边界：期望取自测试内独立手算完整解码的前 n 个元素，
    不调用被测实现生成期望。

    n=1/31 落在首块内；n=33 跨到第 2 块；n=127 需 4 块（末块产出 31 个元素）；
    n=129 需 5 块（末块产出 1 个元素）。「末块按整块 18 字节读、只产出落在 n
    内的元素」在跨块时同样成立：被测输出应等于完整解码序列的前 n 个元素；
    且末块缺 1 字节即拒绝（需要 need 字节、块序号 blocks-1）。"""
    # 5 个块：标度逐块不同，nibble 模式逐块可预测，总字节 90 ≥ 任一 n 所需
    scales = [1.0, -0.5, 2.0, 0.25, -1.0]
    blocks = []
    for b, d_raw in enumerate(scales):
        low = [(b + j) % 16 for j in range(16)]
        high = [(15 - b - j) % 16 for j in range(16)]
        blocks.append(_pack_block(_fp16_exact(d_raw), _qs_from_nibbles(low, high)))
    data = b"".join(blocks)
    n_blocks_needed = (n + IQ4_NL_BLOCK_ELEMS - 1) // IQ4_NL_BLOCK_ELEMS
    assert n_blocks_needed * IQ4_NL_BLOCK_SIZE <= len(data) == 90

    out = dequantize_row_iq4_nl(data, n)
    assert len(out) == n
    # 独立期望：完整解码（测试内手算，与被测实现零共享）的前 n 个元素——
    # 「完整块全产出 + 末块只产出落在 n 内的元素」两种口径在此重合
    full = _hand_decode_row(data)
    for i, (g, w) in enumerate(zip(out, full[:n])):
        assert abs(g - w) <= TOL, (n, i, g, w)
    # 字节口径：末块 18 字节必须齐全，缺 1 字节即拒绝（信息带需要/缺与块序号）
    need = n_blocks_needed * IQ4_NL_BLOCK_SIZE
    with pytest.raises(ValueError) as ei:
        dequantize_row_iq4_nl(data[:need - 1], n)
    msg = str(ei.value)
    assert f"需要 {need} 字节" in msg and "缺 1" in msg \
        and f"块序号 {n_blocks_needed - 1}" in msg


def test_zero_elements_returns_empty():
    assert dequantize_row_iq4_nl(b"", 0) == []


def test_negative_n_raises_with_position():
    """n 为负：抛 ValueError，信息带出问题的 n 本身。"""
    with pytest.raises(ValueError) as ei:
        dequantize_row_iq4_nl(b"\x00" * IQ4_NL_BLOCK_SIZE, -1)
    assert "n=-1" in str(ei.value)


def test_insufficient_bytes_raises_with_block_position():
    """块长不符 / data 长度非整块（字节不足）：抛 ValueError，信息带需要/仅/缺与首个出问题的块序号。"""
    # n=32 需 1 块 18 字节，实给 17
    with pytest.raises(ValueError) as ei:
        dequantize_row_iq4_nl(b"\x00" * 17, 32)
    msg = str(ei.value)
    assert "需要 18 字节" in msg and "仅 17 字节" in msg and "块序号 0" in msg
    # n=64 需 2 块 36 字节，实给 35（末块差 1 字节 → 首个出问题的是块 1）
    with pytest.raises(ValueError) as ei:
        dequantize_row_iq4_nl(b"\x00" * 35, 64)
    msg = str(ei.value)
    assert "需要 36 字节" in msg and "仅 35 字节" in msg and "块序号 1" in msg
    # 一行 128 元素需 72 字节，实给 71（块长不符）
    with pytest.raises(ValueError) as ei:
        dequantize_row_iq4_nl(b"\x00" * 71, 128)
    assert "需要 72 字节" in str(ei.value) and "仅 71 字节" in str(ei.value)


def test_n_beyond_data_raises():
    """n 与 data 不匹配（n 越界）：按 n 所需块数计字节，不足即拒绝。"""
    two_blocks = b"\x00" * (2 * IQ4_NL_BLOCK_SIZE)  # 36 字节
    with pytest.raises(ValueError) as ei:
        dequantize_row_iq4_nl(two_blocks, 65)   # 需 3 块 54 字节，实有 36
    assert "需要 54 字节" in str(ei.value) and "仅 36 字节" in str(ei.value)
    with pytest.raises(ValueError):
        dequantize_row_iq4_nl(two_blocks, 96)   # 需 3 块，实有 2 块
    # 恰好匹配则不抛
    assert len(dequantize_row_iq4_nl(two_blocks, 64)) == 64


def test_decode_values_are_float():
    data, _b0, _b1, _b2 = _three_blocks()
    out = dequantize_row_iq4_nl(data, 96)
    assert all(isinstance(v, float) for v in out)


# --- 官方 gguf-py 只读加载（函数内延迟导入，缺即跳过并写明原因） --------------

def _load_official():
    """只读加载本机源码树自带的官方 gguf-py quants，返回 (np, mod, reason)。

    成功时 reason 为 None；失败时前两项为 None，reason 写明原因（供 pytest.skip）。
    用合成包名把 constants/quants 挂成独立模块：不进 sys.path、不与本仓库顶层
    ``gguf`` 包冲突、不安装任何东西；只加载这两个子模块，绕开完整包 ``__init__``
    对 tqdm/pyyaml/requests 的依赖（quants 本身只依赖 constants + numpy）。
    """
    try:
        import numpy as np
    except ImportError as e:
        return None, None, f"缺 numpy（{e}）；本环境核心结论由手算对照承担"
    pkg_dir = _OFFICIAL_GGUF_PY_ROOT / "gguf"
    if not (pkg_dir / "quants.py").exists():
        return None, None, f"本机源码树无官方 gguf-py（{_OFFICIAL_GGUF_PY_ROOT}）"
    name = "_official_gguf_iq4nl"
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
            # 仿官方包 ``from .quants import *``：把 quants 的公开名上提到包级，
            # 使 official.dequantize / official.GGMLQuantizationType 可用。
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
        official.GGMLQuantizationType.IQ4_NL,
    )
    return [float(v) for v in ref]


# --- 验收⑤：官方对拍 ---------------------------------------------------------

def _sixteen_blocks_bytes():
    """16 个块：qs 覆盖全部 256 个字节值各一次，d 轮换 4 个代表标度。"""
    all_bytes = bytes(range(256))
    scales = [1.0, -2.5, 65504.0, 2.0 ** -24]
    data = b"".join(
        _pack_block(_fp16_exact(scales[b % 4]), all_bytes[b * 16:(b + 1) * 16])
        for b in range(16)
    )
    return data, 16 * IQ4_NL_BLOCK_ELEMS


def test_official_gguf_cross_check():
    """合成 16 块（256 个字节值 × 4 种标度）与官方 gguf-py dequantize 逐值比较。"""
    np, official, reason = _load_official()
    if official is None:
        pytest.skip(f"官方对拍跳过：{reason}")
    data, n = _sixteen_blocks_bytes()
    got = dequantize_row_iq4_nl(data, n)
    ref = _official_ref(np, official, data)
    assert len(ref) == n
    for i, (g, r) in enumerate(zip(got, ref)):
        assert abs(g - r) <= IQ4NL_ATOL + IQ4NL_RTOL * abs(r), (i, g, r)


# --- 验收⑥：真模型抽查（D02_RUN_REAL 门控） ----------------------------------

MODEL_DIR = Path("/Users/good/local-ai/models/qwen4-35b-a3b-gguf")
_PLE_PREFIX = "per_layer_token_embd"   # 真名 per_layer_token_embd.weight


@pytest.mark.skipif(
    not os.environ.get("D02_RUN_REAL"),
    reason="设 D02_RUN_REAL=1 且模型就位才跑 IQ4_NL 真模型抽查",
)
def test_real_per_layer_token_embd_rows():
    """per_layer_token_embd 第 0 行与最后一行各 72 字节：解码 128 个有限值，
    手算对照；官方实现可用时同时对拍。张量按名查找，行号/基址由目录与 KV 推出，
    不写死偏移。"""
    import dataclasses

    from gguf.view import TensorReader, _parse

    view = entry = None
    if MODEL_DIR.is_dir():
        for path in sorted(MODEL_DIR.glob("*.gguf")):
            v = _parse(path)
            e = next(
                (t for t in v.tensors if t.name.startswith(_PLE_PREFIX)), None)
            if e is not None:
                view, entry = v, e
                break
            v.close()
    if view is None:
        pytest.skip(f"真模型缺文件（{MODEL_DIR} 下未找到 {_PLE_PREFIX} 张量），跳过")
    try:
        assert entry.type_id == IQ4_NL_TYPE_ID and entry.type == "IQ4_NL"
        ne0 = entry.dims[0]
        assert ne0 % IQ4_NL_BLOCK_ELEMS == 0
        row_bytes = (ne0 // IQ4_NL_BLOCK_ELEMS) * IQ4_NL_BLOCK_SIZE
        assert row_bytes == 72   # D05-prep.02 取证：PLE 行宽 72 字节（128 元素 = 4 块）
        rows = entry.numel // ne0
        assert rows >= 1
        # 数据区基址：GGUF 张量 offset 以「按 general.alignment（缺省 32）对齐后的
        # 数据区」为基准；D01 视图的 data_offset=header_end 未含对齐填充
        # （view.py 注释 N3 明留给读取层）。按规范补 align_up 后构造一个仅用于读数
        # 的视图副本交给 D01 的 TensorReader——不改仓库文件、不写死偏移。
        alignment = int(view.kv_get("general.alignment") or 32)
        base = (view.header_end + alignment - 1) // alignment * alignment
        reading_view = (
            view if base == view.data_offset
            else dataclasses.replace(view, data_offset=base)
        )
        tr = TensorReader(reading_view)
        for label, r in (("row0", 0), ("row_last", rows - 1)):
            raw = tr.read_block(entry, r, row_bytes)
            assert len(raw) == row_bytes
            got = dequantize_row_iq4_nl(raw, ne0)
            expected = _hand_decode_row(raw)
            assert len(got) == ne0 == 128
            for i, (g, w) in enumerate(zip(got, expected)):
                assert abs(g - w) <= TOL, (label, r, i, g, w)
            assert all(math.isfinite(v) for v in got), label
            # 官方实现可用时对拍该行（不可用不阻塞真模型抽查本身）
            np, official, _reason = _load_official()
            if official is not None:
                ref = _official_ref(np, official, raw)
                for i, (g, rv) in enumerate(zip(got, ref)):
                    assert abs(g - rv) <= IQ4NL_ATOL + IQ4NL_RTOL * abs(rv), \
                        (label, r, i, g, rv)
    finally:
        view.close()
