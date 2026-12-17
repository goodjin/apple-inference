"""BF16 CPU 解码单测（卡 D02 之 BF16 类型卡，stdlib-only 核心用例）。

被测实现：``gguf/types/bf16.py`` 的 ``dequantize_row_bf16``，逐字照做权威
源 llama.cpp ``ggml/src/ggml-impl.h:604-613`` 的
``ggml_compute_bf16_to_fp32``（``u.i = (uint32_t)h.bits << 16``，无分支）。

测试口径（用户 2026-12-17 决定：解码器与测试核心用例只依赖标准库）：

- 硬编码位型金标准表的期望值**直接写死**在本文件，按 IEEE-754 binary32
  的定义（BF16 位型 = float32 位型的高 16 位）手算，不调用被测实现、不
  调用任何数值库；
- 与官方 ``gguf.quants.BF16`` 的逐位对拍是独立 oracle，但 numpy 只在测试
  函数内 import：缺 numpy 或官方实现不可加载时 ``pytest.skip`` 并写明原因；
- 真模型抽查保持 ``D02_RUN_REAL`` 门控，缺模型目录即跳过。

容差：float32 的位型拼装在 binary64（Python ``float``）下是**精确**的，
故金标准用例用 ``==`` 严格相等；对拍类用例沿用 ``ATOL``/``RTOL`` 限值。
"""
from __future__ import annotations

import math
import os
import struct
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from gguf.spec import _BLOCK_TABLE, type_name
from gguf.types.bf16 import (
    BF16_BLOCK_ELEMS,
    BF16_BLOCK_SIZE,
    BF16_TYPE_ID,
    dequantize_row_bf16,
)

ATOL = 1e-6
RTOL = 1e-5

# 官方 gguf-py（同源码树 gguf-py/gguf/quants.py）与 vendored gguf-py 两处候选。
_GGUF_PY_CANDIDATES = (
    Path("/Users/good/local-ai/runtime/strata/install/third_party/llama.cpp/gguf-py"),
    Path("/Users/good/local-ai/runtime/strata/cache/llama.cpp/gguf-py"),
)


def _pack_bf16(patterns):
    """把 16 位位型列表拼成小端字节流（GGUF 张量数据一律小端）。"""
    return struct.pack("<%dH" % len(patterns), *patterns)


def _f32_bits(x):
    """float -> float32 位型（uint32），只用于金标准表构造与校验期望值。

    这是 IEEE-754 binary32 的定义本身（符号 1 + 指数 8 + 尾数 23），不是被测
    实现：被测实现只做「位型拼接」，本函数用于把人类可读的期望值折成位型。
    """
    return struct.unpack("<I", struct.pack("<f", x))[0]


def _is_nan(x):
    return isinstance(x, float) and math.isnan(x)


def _sign_bit(x):
    return struct.unpack("<I", struct.pack("<f", x))[0] >> 31


# --- 1. 硬编码位型金标准表（期望值写死，按 IEEE-754 binary32 高 16 位手算） ----
# 每条 (bf16 位型, 期望 f32 值或判定)。期望值直接写数字/表达式，不经 _f32_bits。
GOLDEN: list[tuple[int, object]] = [
    (0x3F80, 1.0),                 # 1.0 的位型高 16 位（尾数全 0）
    (0x4000, 2.0),                 # 2.0
    (0xBF80, -1.0),                # -1.0
    (0x3E80, 0.25),                # 2^-2
    (0x42C8, 100.0),               # 1.5625 × 2^6
    (0x0000, 0.0),                 # +0.0
    (0x8000, -0.0),                # -0.0（符号位为 1，值等于 0.0）
    (0x7F80, math.inf),            # +inf
    (0xFF80, -math.inf),           # -inf
    (0x7FC0, "nan"),               # NaN（指数域全 1、尾数最高位 1 -> quiet NaN）
    (0xFFC0, "nan"),               # NaN（负号）
    # 次正规数：exponent 域为 0、尾数非 0。BF16 尾数 7 位，故值 =
    # mantissa × 2^-7 × 2^-126 = mantissa × 2^-133（最小次正规数 = 2^-133）。
    (0x0001, 1 * 2.0 ** -133),     # 最小次正规数：尾数 bit0=1 -> 1×2^-133
    (0x8001, "neg_min_subnormal"),  # 最小次正规数的负值（符号位 1）
    (0x007F, 0x7F * 2.0 ** -133),  # 最大次正规数：尾数全 1（127）× 2^-133
    (0x7F7F, (2.0 - 2.0 ** -7) * 2.0 ** 127),    # 最大有限值：(1+127/128)×2^127
    (0xFF7F, -(2.0 - 2.0 ** -7) * 2.0 ** 127),   # 最小有限值（最负）
    (0x3F81, 1.0 + 2.0 ** -7),     # 1.0078125：尾数 bit0 = 2^-7
]

# 0x8001 的期望值（最小次正规数的负值），写死便于断言。
_NEG_MIN_SUB = -(2.0 ** -133)


@pytest.mark.parametrize("pattern,expected", GOLDEN, ids=[hex(p) for p, _ in GOLDEN])
def test_golden_bit_pattern(pattern, expected):
    """硬编码位型逐个解码，与写死的期望值比对（不经被测实现构造期望）。"""
    (got,) = dequantize_row_bf16(_pack_bf16([pattern]), 1)
    if expected == "nan":
        assert _is_nan(got), f"0x{pattern:04X} 期望 NaN，实得 {got!r}"
        return
    if expected == "neg_min_subnormal":
        expected = _NEG_MIN_SUB
    # 值先比数值，再比 float32 位型（区分 +0.0/-0.0、并确认无多余尾数位）
    assert got == expected, f"0x{pattern:04X} 期望 {expected!r}，实得 {got!r}"
    assert _f32_bits(got) == (pattern << 16), (
        f"0x{pattern:04X} 的 float32 位型应为 0x{pattern << 16:08X}，"
        f"实得 0x{_f32_bits(got):08X}"
    )


def test_golden_zero_sign_bit():
    """0x0000 -> +0.0、0x8000 -> -0.0：符号位随位型透传。"""
    (pos,) = dequantize_row_bf16(_pack_bf16([0x0000]), 1)
    (neg,) = dequantize_row_bf16(_pack_bf16([0x8000]), 1)
    assert pos == 0.0 and math.copysign(1.0, pos) > 0
    assert neg == 0.0 and math.copysign(1.0, neg) < 0
    assert _f32_bits(neg) == 0x80000000


def test_nan_signaling_payload_preserved():
    """signaling NaN（尾数最高位 0）原样透传，不静默化。

    权威源解码侧无任何分支（ggml-impl.h:604-613 只有一句左移），因此
    bit22=0 的 NaN 必须仍是 NaN；CPython 只保证 NaN-ness 与符号位不变，
    不断言具体 payload。
    """
    (snan,) = dequantize_row_bf16(_pack_bf16([0x7F81]), 1)  # 尾数 bit0=1, bit22=0
    assert _is_nan(snan)
    assert _sign_bit(snan) == 0


def test_truncation_not_rounding():
    """截断语义：1.0000001 的 BF16 位型是 0x3F80，解出 1.0（不是四舍五入）。

    说明：BF16 -> f32 是位型拼接、不存在舍入；「截断」发生在 f32 -> BF16
    的量化方向。1.0000001 的 float32 位型是 0x3F800001，其低 16 位落在
    BF16 丢掉的位上，故量化得 0x3F80 = 1.0。本用例用硬编码位型验证解码侧
    照实拼回 0x3F800000。
    """
    assert _f32_bits(1.0000001) == 0x3F800001  # 前提：1.0000001 的 f32 位型
    (got,) = dequantize_row_bf16(_pack_bf16([0x3F80]), 1)
    assert got == 1.0
    assert _f32_bits(got) == 0x3F800000  # 不是 0x3F800001，即没有「补回」低位


# --- 2. 连续位型：0x3F00..0x3F0F 十六个，查表顺序错位会暴露 -------------------
def test_sequential_bit_patterns():
    """十六个连续位型逐个解码，并与按定义手算的期望逐一比对。"""
    patterns = list(range(0x3F00, 0x3F10))
    raw = _pack_bf16(patterns)
    got = dequantize_row_bf16(raw, len(patterns))
    assert len(got) == 16
    for i, (pattern, value) in enumerate(zip(patterns, got)):
        # 期望：把位型当 float32 高 16 位还原。手算路径独立于被测实现：
        # 用 struct 按 IEEE-754 定义拼，再解回——与「查表」无关。
        (expected,) = struct.unpack("<f", struct.pack("<I", pattern << 16))
        assert value == expected, f"第 {i} 个（0x{pattern:04X}）期望 {expected!r}，实得 {value!r}"
        assert _f32_bits(value) == pattern << 16


# --- 3. 长度与边界 -----------------------------------------------------------
@pytest.mark.parametrize("n", [1, 2, 4096])
def test_lengths_and_exact_bytes(n):
    """n=1/2/4096：恰为 n*2 字节时长度与逐位正确性。"""
    patterns = [(0x3F80 + i) & 0xFFFF for i in range(n)]
    raw = _pack_bf16(patterns)
    assert len(raw) == n * 2
    got = dequantize_row_bf16(raw, n)
    assert len(got) == n
    for i, value in enumerate(got):
        assert _f32_bits(value) == patterns[i] << 16


def test_multi_element_with_specials_untouched():
    """多元素输入里夹 NaN/inf/-0.0，其余元素不受影响（逐元素独立）。"""
    patterns = [0x3F80, 0x7FC0, 0xFF80, 0x8000, 0x0000, 0x42C8, 0x7F81]
    got = dequantize_row_bf16(_pack_bf16(patterns), len(patterns))
    assert got[0] == 1.0
    assert _is_nan(got[1])
    assert got[2] == -math.inf
    assert got[3] == 0.0 and math.copysign(1.0, got[3]) < 0
    assert got[4] == 0.0 and math.copysign(1.0, got[4]) > 0
    assert got[5] == 100.0
    assert _is_nan(got[6])


def test_extra_trailing_bytes_ignored():
    """data 恰为 n*2 与多出尾巴字节两种情形结果一致。"""
    patterns = [0x3F80, 0xBF80, 0x4000]
    exact = dequantize_row_bf16(_pack_bf16(patterns), 3)
    padded = dequantize_row_bf16(_pack_bf16(patterns) + b"\xAB" * 7, 3)
    assert exact == padded == [1.0, -1.0, 2.0]


# --- 4. 非法输入 -------------------------------------------------------------
def test_negative_n_raises_with_position():
    with pytest.raises(ValueError) as ei:
        dequantize_row_bf16(b"\x00\x00", -1)
    msg = str(ei.value)
    assert "BF16" in msg and "n=-1" in msg  # 信息带出问题的 n 本身


def test_insufficient_bytes_raises_with_position():
    raw = _pack_bf16([0x3F80, 0x4000, 0xBF80])  # 6 字节，够 3 个元素
    with pytest.raises(ValueError) as ei:
        dequantize_row_bf16(raw[:5], 3)          # 差 1 字节
    msg = str(ei.value)
    for frag in ("需要 6 字节", "仅 5 字节", "缺 1", "元素序号 2"):
        assert frag in msg, f"失败信息缺 {frag!r}：{msg}"


def test_non_bytes_data_raises():
    """data 不是 bytes/bytearray/memoryview：与现有类型卡同口径（无显式类型校验，
    由 struct 抛 TypeError；本卡不因参数类型额外做防御性转换）。"""
    for bad in ("ab", None, 42):
        with pytest.raises(TypeError):
            dequantize_row_bf16(bad, 1)  # type: ignore[arg-type]


def test_zero_elements_returns_empty():
    assert dequantize_row_bf16(b"", 0) == []
    assert dequantize_row_bf16(b"\x01\x02\x03", 0) == []  # n=0 不校验 data


# --- 5/6. 与官方 gguf-py 对拍（独立 oracle；缺依赖显式跳过） -------------------
def _load_official_bf16():
    """加载官方 gguf-py 的 BF16；缺 numpy / 源码树不可用时返回 (None, 原因）。

    conftest 会把仓库根放进 sys.path，本机又可能已装了 PyPI 版 ``gguf``；
    为避免仓库根/已装版遮蔽 llama.cpp 源码树里的 ``gguf`` 包，这里在**独立
    子进程**里按文件路径把源码树插到 sys.path 最前再导入，结果（BF16 类是否
    可导入 + 报错）经 stdout 回传，主进程 sys.path 与已缓存模块完全不受污染。
    """
    root = next((r for r in _GGUF_PY_CANDIDATES if (r / "gguf" / "quants.py").exists()), None)
    if root is None:
        return None, "本机 gguf-py 源码树不存在"
    code = (
        "import sys\n"
        f"sys.path.insert(0, {str(root)!r})\n"
        "try:\n"
        "    import numpy as np\n"
        "    from gguf.quants import BF16\n"
        "    print(repr(BF16))\n"
        "except Exception as exc:\n"
        "    print('IMPORT_FAIL:' + repr(exc))\n"
    )
    import subprocess

    try:
        proc = subprocess.run(  # noqa: F841
            [sys.executable, "-c", code],
            capture_output=True, text=True, timeout=60,
            cwd=str(root),  # 在源码树内解析，避免仓库根遮蔽
        )
    except Exception as exc:  # pragma: no cover - 子进程异常时
        return None, f"子进程探测失败：{exc!r}"
    out = (proc.stdout or "").strip()
    if out.startswith("IMPORT_FAIL:"):
        return None, f"{root} 的 gguf.quants 导入失败：{out[len('IMPORT_FAIL:'):]}"
    if out and out != "None":
        # 子进程里确认源码树可导入 BF16。主进程要在测试函数里用它做对拍，
        # 但仓库自己的 ``gguf``（view/spec）此刻已在 sys.modules 里、且是真实
        # 包不能动。做法：暂存仓库现有 gguf* 模块 -> 清掉缓存的 gguf* -> 把
        # 源码树插到 sys.path 最前导入官方 BF16（此时解析到源码树）-> 把官方
        # 类挂到测试用的私有名 ``_OfficialGGUF`` 下并从 sys.modules 摘出，最后
        # 恢复仓库的 gguf* 模块。这样两边互不干扰：测试用 _OfficialGGUF.BF16，
        # 仓库的 gguf.view / gguf.spec 原样可用。
        saved = {k: v for k, v in sys.modules.items() if k == "gguf" or k.startswith("gguf.")}
        official = None
        err = None
        try:
            for name in list(saved):
                del sys.modules[name]
            sys.path.insert(0, str(root))
            try:
                from gguf.quants import BF16  # type: ignore
                official = BF16
            except Exception as exc:  # pragma: no cover
                err = exc
        finally:
            # 无论成败都恢复仓库的 gguf*，避免污染后续用例
            for name in [m for m in sys.modules if m == "gguf" or m.startswith("gguf.")]:
                if name not in saved:
                    del sys.modules[name]
            sys.modules.update(saved)
            if str(root) in sys.path:
                sys.path.remove(str(root))
        if official is None:
            return None, f"主进程加载官方 BF16 失败：{err!r}"
        return official, None
    return None, f"子进程未回传 BF16（stdout={out!r}, stderr={proc.stderr!r}）"


_OFFICIAL, _OFFICIAL_SKIP = _load_official_bf16()


def _official_dequantize(patterns):
    """官方实现批量解码（numpy 只在函数内 import，缺依赖时上层已 skip）。"""
    import numpy as np

    BF16 = _OFFICIAL
    arr = np.array(patterns, dtype="<u2").view(np.uint8)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 2)
    return [float(v) for v in np.asarray(BF16.dequantize(arr)).ravel()]


@pytest.mark.skipif(_OFFICIAL is None, reason=f"官方 gguf-py BF16 不可用：{_OFFICIAL_SKIP}")
def test_official_gguf_cross_check():
    """与官方 gguf.quants.BF16.dequantize 逐位比对（随机 + 全特殊值）。"""
    import random

    rng = random.Random(0xD02BF16)
    patterns = [rng.randrange(0x10000) for _ in range(512)]
    # 补上全指数域/次正规/边界位型，覆盖特殊路径
    patterns += [0x0000, 0x8000, 0x7F7F, 0xFF7F, 0x007F, 0x8001,
                 0x7F80, 0xFF80, 0x7FC0, 0xFFC0, 0x7F81, 0xFF01]
    got = dequantize_row_bf16(_pack_bf16(patterns), len(patterns))
    expected = _official_dequantize(patterns)
    for i, (g, e) in enumerate(zip(got, expected)):
        if _is_nan(e):
            assert _is_nan(g), f"第 {i} 个（0x{patterns[i]:04X}）官方为 NaN，实得 {g!r}"
            continue
        assert g == e or abs(g - e) <= ATOL + RTOL * abs(e), (
            f"第 {i} 个（0x{patterns[i]:04X}）官方 {e!r}，实得 {g!r}"
        )
        assert _f32_bits(g) == struct.unpack("<I", struct.pack("<f", e))[0], (
            f"第 {i} 个（0x{patterns[i]:04X}）与官方 float32 位型不一致"
        )


def test_official_bit_exact_identity():
    """与官方实现做位型级恒等断言：解码结果即 (bits << 16) 的 float32。"""
    if _OFFICIAL is None:
        pytest.skip(f"官方 gguf-py BF16 不可用：{_OFFICIAL_SKIP}")
    import numpy as np

    rng = np.random.default_rng(0xD02)
    patterns = rng.integers(0, 0x10000, size=256, dtype="<u2")
    got = dequantize_row_bf16(patterns.tobytes(), 256)
    official = _official_dequantize([int(p) for p in patterns])
    for g, e in zip(got, official):
        if _is_nan(e):
            assert _is_nan(g)
        else:
            assert g == e


# --- 7. 真模型抽查（D02_RUN_REAL 门控） --------------------------------------
MODEL_DIR = Path("/Users/good/local-ai/models/qwen4-35b-a3b-gguf")
pytestmark_real = pytest.mark.skipif(
    not os.environ.get("D02_RUN_REAL"),
    reason="设 D02_RUN_REAL=1 且模型目录就位才跑 BF16 真模型抽查",
)


def _hand_decode_bf16_from_file(path: Path, offset: int, elem_off: int) -> float:
    """不走视图、不调被测函数：f.seek 直读 2 字节，按 IEEE-754 高 16 位拼 f32。"""
    with open(path, "rb") as f:
        f.seek(offset + elem_off * BF16_BLOCK_SIZE)
        raw = f.read(BF16_BLOCK_SIZE)
    assert len(raw) == BF16_BLOCK_SIZE
    (bits,) = struct.unpack("<H", raw)
    (val,) = struct.unpack("<f", struct.pack("<I", bits << 16))
    return val


@pytestmark_real
def test_real_bf16_tensor_spot_check():
    """从 Qwen4-35B-A3B 主模型取一个 BF16 张量，抽查首/中/末元素。

    期望值独立算：f.seek 到张量偏移处读 2 字节，按 IEEE-754 binary32 高
    16 位拼成 float32（不经过 gguf.view，也不调用被测函数）。
    """
    from gguf.view import TensorReader, _parse

    shards = [
        "Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf",
        "Qwen4-35B-A3B-Q4_K_M-00002-of-00003.gguf",
        "Qwen4-35B-A3B-Q4_K_M-00003-of-00003.gguf",
    ]
    missing = [s for s in shards if not (MODEL_DIR / s).exists()]
    if missing:
        pytest.skip(f"真模型分片缺失，跳过：{missing}")

    target = None
    view = None
    shard = None
    for s in shards:
        v = _parse(MODEL_DIR / s)
        found = None
        for t in v.tensors:
            # 自己用 D01 视图确认类型码是 30（type_name(30)=="BF16"）
            if t.type_id == BF16_TYPE_ID and t.type == "BF16" and t.numel >= 3:
                found = t
                break
        if found is not None:
            target, view, shard = found, v, s
            break
        v.close()
    if target is None:
        pytest.skip("三分片中未找到类型码 30 的 BF16 张量（结构可能已变）")

    try:
        path = MODEL_DIR / shard
        n = target.numel
        offsets = [0, n // 2, n - 1]
        # 期望值：逐元素独立读字节拼 f32（不经视图、不调被测函数）
        expected = [_hand_decode_bf16_from_file(path, target.offset, off) for off in offsets]
        # 被测：读整段前 max(offsets)+1  个元素交被测函数解码，再取对应下标
        with open(path, "rb") as f:
            f.seek(target.offset)
            span = f.read((max(offsets) + 1) * BF16_BLOCK_SIZE)
        got = dequantize_row_bf16(span, max(offsets) + 1)
        for off, exp in zip(offsets, expected):
            assert got[off] == exp, (
                f"{target.name} 偏移 {off}：独立手算 {exp!r}，实得 {got[off]!r}"
            )
    finally:
        view.close()


# --- 8. 常量与导出 -----------------------------------------------------------
def test_type_constants():
    assert BF16_TYPE_ID == 30
    assert type_name(BF16_TYPE_ID) == "BF16"
    assert BF16_BLOCK_ELEMS == 1
    assert BF16_BLOCK_SIZE == 2
    # 与 D01 块表交叉一致（_BLOCK_TABLE[30] = (1, 2)）
    assert _BLOCK_TABLE[BF16_TYPE_ID] == (BF16_BLOCK_ELEMS, BF16_BLOCK_SIZE)
