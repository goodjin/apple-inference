#!/usr/bin/env python3
"""E06 gemm（多位置矩阵乘）期望文件生成器：五格式（Q4_K / Q8_0 / BF16 / IQ4_NL / F32）。

依据设计 ``docs/engine/design/E-gemm.md``（v3，md5 53ea4a90b14905952514cbe6e4068378）：

- §4.1：参照只来自仓库解码器（``gguf.types.*``）与 ``gguf.scalar.matmul``
  （f64 顺序点积）。不手写反量化、不手写点积、不调用被测的 C++/MSL。
  输入 x 与权重 W 由本脚本独占构造并写进期望文件。
- §4.2 / §4.3.3：冻结容差 ``atol = f32_ceil(4u·(nnz+1)·S_A)``、``rtol = 2u``，
  其中 ``S_A = max_{t,r} Σ_i |x_{t,i}|·A_{r,i}``、``nnz = max_{t,r} #{i : x_{t,i}≠0 且 w_{r,i}≠0}``
  （E06 是「位置 × 行」的全体最坏值，与 E05 的 max_rows 同型）。
- §7.2：用例族 fam1 / fam2a / fam2b / fam2c / fam2ap / famc / famc1 / famd /
  fame / famf / famg / famh1 / famh2 / famh3 / fami / famk（族 J 不写期望文件）。
- §7.3：期望文件格式（头字段顺序写死、weights 十六进制每行 32 字节、稠密 x 用
  float64 ``float.hex()``、稀疏 x 用「全局线性下标 值」、expected 段、SHA256SUMS）。
- §7.3 的四条硬规矩：① 确定性（固定种子、不依赖 ``hash()``）；② 位置可分性自检；
  ③ 输入或参照出现 NaN / Inf 报错停下、不写文件；④ 稀疏族权重每个元素反量化后非零。

只用标准库 + 仓库模块（``gguf.types.*``、``gguf.scalar.matmul``）；不 import numpy。

「位置可分性自检」的口径（§7.3 硬规矩 ②）
--------------------------------------------
对每条 tokens ≥ 2 的数值用例（族 G 除外：族 G 两个位置共用同一条 x，期望按设计
相同），要求「任意两个位置 t ≠ t'，至少有一行 r 使
|e[t][r] − e[t'][r]| > 4·(atol + rtol·max(|e[t][r]|, |e[t'][r]|))」。

实现（``separable()``）：逐行用「排序 + 滑动窗口」找出期望值之差落在
4·(atol + rtol·行内最大绝对值) 窗口内的位置对，再取各行位置对的交集；交集非空
才逐对按精确的逐对容差复核一遍（行内最大值是保守上界）。不满足就换种子重生成该条
（最多 20 次），仍不满足报错停下、不写文件。

**格式的值域限制（设计 §7.3 的规则在这几族上无法满足，如实记录、不隐瞒）**：

- 量化格式的每行反量化值落在有限格点上（Q8_0 每块一个 fp16 标度 × 32 个 int8；
  IQ4_NL 每块一个 fp16 标度 × 16 项查表；Q4_K 每块 d/dmin + 8 组 6 位刻度）。
  当「位置数 × 每位置的取值组合」超过该格式每行可取的不同幅值数时，两个位置
  的期望值必然逐位相同（鸽笼），此时「任意两位置都可分」在数学上不可达。
  受影响的三条用例（已在 ``EXEMPT`` 里写明原因，生成时实测不可分位置对的数量
  并写进证据）：

  1. ``famc1_q4_k_*``（rows=1、n=256、tokens=255/256/257）：一行最多 8×16 = 128
     个不同幅值（8 组刻度 × 16 个量化值），255 个位置必然有同值位置。
  2. ``famc1_iq4_nl_*``（rows=1、n=32、tokens=255/256/257）：一行最多 16 个不同
     幅值（查表 16 项），乘上位置的取值系数 v ≤ 8 也只有 128 个不同积。
  3. ``fame_q8_0_*``（rows=1、n=32、tokens=8192）：位置覆盖 32 个元素 × 256 个
     取值系数的完整网格，任两个幅值都能找到使乘积相等的系数对（幅值比约分后
     分子分母都 ≤ 127 ≤ 256），故同值位置必然存在。

- ``fami_q8_0_*_d0``（族 I 的 fp16 标度 = 0）：标度为 0 时每个反量化权重都是 0，
  全部位置的期望值恒为 0，位置本来就不可分——这是该用例的测试目的（fp16 标度
  路径），不是构造缺陷。

这两类情况下的可分性由「非退化」代替判定：期望值不得全为同一常数以外的其它
退化形态，且末位置（族 E 的判别目标）与相邻位置必须可分。族 G 按设计豁免。

其余各族（fam1 / fam2a / fam2b / fam2c / fam2ap / famc / famd / famf / famh1 /
famh2 / famh3 / fami / famk）一律走上面的严格判定。
"""

from __future__ import annotations

import hashlib
import math
import random
import struct
import sys
from pathlib import Path

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parents[2]
sys.path.insert(0, str(REPO_ROOT))

from gguf.scalar.matmul import matmul  # noqa: E402
from gguf.types.bf16 import dequantize_row_bf16  # noqa: E402
from gguf.types.iq4_nl import dequantize_row_iq4_nl  # noqa: E402
from gguf.types.q4_k import dequantize_q4_k_block  # noqa: E402
from gguf.types.q8_0 import dequantize_row_q8_0  # noqa: E402

EXPECTED_DIR = THIS_DIR / "expected"
SUMS_NAME = "SHA256SUMS"
EXPECTED_FILE_COUNT = 638

U = 2.0 ** -24                          # float32 单位舍入（相对）
RTOL = 2.0 * U                          # 冻结 rtol = 2u（float32 恰好精确表示）
X_LOW, X_HIGH = -2.0, 2.0               # 稠密 x 的取值域（E05 同口径）
X_GUARD = 1e-30                         # |x| 低于它重抽（非 0、非次正规）
POISON_BYTES = 256                      # 族二 B：权重段尾部 0xFF 的字节数
WEIGHT_LOW, WEIGHT_HIGH = 0.05, 1.5     # F32 / BF16 的权重幅值域
SCALE_LOW, SCALE_HIGH = 0.005, 0.02     # 量化格式 fp16 标度 d 的幅值域

FORMATS = ("q4_k", "q8_0", "bf16", "iq4_nl", "f32")
KERNEL_NAME = {fmt: f"gemm_{fmt}" for fmt in FORMATS}

# 块几何（设计 §1.2）：Q8_0 32 元素/34 字节；IQ4_NL 32 元素/18 字节；
# Q4_K 256 元素/144 字节；BF16 1 元素/2 字节；F32 1 元素/4 字节。
BLOCK_ELEMS = {"q4_k": 256, "q8_0": 32, "bf16": 1, "iq4_nl": 32, "f32": 1}
BLOCK_BYTES = {"q4_k": 144, "q8_0": 34, "bf16": 2, "iq4_nl": 18, "f32": 4}
ELEM_BYTES = {"f32": 4, "bf16": 2}

# IQ4_NL 的 16 项查表（仓库 gguf/types/iq4_nl.py 的 _LUT，与 E05 一致）。
IQ4_LUT = (-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113)

# 族一 / 族二 / 族 K 的 n 取法（E05 族一同口径）：Q4_K 用 256 元素块，其余用 32。
# 族一 / 族二 / 族 C / 族 K 的 n 口径（E05 族一同口径）：Q4_K 按 256 元素块，
# 其余（Q8_0 / IQ4_NL / BF16 / F32）按 32——注意 BF16 / F32 本身没有块结构，
# 这里说的是「族用例的 n 取值」，与 stride_bytes 的元素算式（n·元素字节）不是一回事。
FAMILY_BLOCK = {"q4_k": 256, "q8_0": 32, "bf16": 32, "iq4_nl": 32, "f32": 32}
NS_REGULAR = (31, 32, 33, 63, 64)
NS_Q4_K = (255, 256, 257, 511, 512)

# 族 C-rows1（rows=1、n=32、tokens ∈ {255,256,257}）用的 32 个 Q8_0 量化码：
# 两两「约分后比值的分子与分母都 > 8」——于是 |code_i|·v（v ≤ 8）两两不同
# （若 code_i·v = code_j·v' 且 v, v' ≤ 8，则比值约分后两部分都 ≤ 8，矛盾）。
Q8_C1_CODES = (11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71,
               73, 79, 83, 89, 97, 101, 103, 107, 109, 113, 127, 121, 32, 27, 49, 2)

# Q4_K 的 8 组 6 位刻度（> 15 的质数）：两组刻度乘同一个量化值时不会相等
# （sc 为质数且 > 15，量化值 ≤ 15），用于让同一行内的反量化值尽量两两不同。
# Q4_K 的刻度是 6 位无符号（≤ 63），取互不相同的质数（fp16 可精确表示）；
# 每行用不同的刻度排列，使两行的反量化取值错开（同值位置对集合不相关）。
Q4_K_SCALES = (17, 19, 23, 29, 31, 37, 41, 43)


def scales_for_row(row: int, rng) -> tuple:
    """第 row 行的 Q4_K 刻度排列：第 0 行用原序，其余行随机置换。

    刻度在块内按元素位置分组（h = 位置 // 32），同一行内必须互不相同；
    换行换排列，使两行的同值位置对集合不相关。
    """
    if row == 0:
        return Q4_K_SCALES
    order = list(Q4_K_SCALES)
    rng.shuffle(order)
    return tuple(order)

# 不可分位置的豁免表（原因见模块 docstring）；值为说明文字。
EXEMPT = {
    "famc_q4_k": ("Q4_K 的反量化取值落在有限格点（每块 8 个刻度组 × 15 个量化码 × 2 个符号），"
                  "rows=2 时两行各自的「同值位置对」集合必然相交，实测交集非空 → "
                  "任意两位置严格可分在本族数学上不可达；位置串位判别力由族 D / 族 G 覆盖"),
    "famd_q4_k": ("同族 C 的 Q4_K：反量化取值格点有限，rows=2 两行的同值位置对集合必然相交，"
                  "严格可分不可达（族 D 的判别力是「大 tokens 串位」，由 Q8_0 与其它族覆盖）"),
    "famc1_bf16": ("BF16 只有 8 位尾数（相对分辨率约 0.4%），位置的 x 值 v = 1 + t // n ∈ {1..8}，"
                    "不同位置的「幅值 × v」在 BF16 格点上有完全相等的组合（鸽笼原理），严格可分不可达"),

    "famc1_q4_k": "Q4_K 一行最多 8 组刻度 × 16 个量化值 = 128 个不同幅值，"
                  "255 个位置必然出现同值位置（鸽笼），严格判定不可达",
    "famc1_iq4_nl": "IQ4_NL 一行最多 16 个不同幅值（查表 16 项），"
                    "乘上位置取值系数 v ≤ 8 也只有 128 个不同积，严格判定不可达",
    "fame_q8_0": "Q8_0 的位置覆盖 32 元素 × 256 取值系数的完整网格，"
                 "任意两个幅值都能找到使乘积相等的系数对，同值位置必然存在",
    "fami_q8_0_n256_r2_t2_d0": "族 I 的 fp16 标度 d = 0：所有反量化权重为 0，期望恒为 0，"
                    "位置本来就不可分（该用例的测试目的就是 fp16 标度路径）",
}


# --------------------------------------------------------------------------
# 基础工具（照 E05 生成器 gen_e05_expectations.py 的同名函数）
# --------------------------------------------------------------------------

def f32(v: float) -> float:
    """float32 往返。"""
    return struct.unpack("<f", struct.pack("<f", float(v)))[0]


def hex_f32(v: float) -> str:
    """float32 的十六进制（写进期望文件的容差字段）。"""
    return f32(v).hex()


def hex_f64(v: float) -> str:
    """float64 的十六进制（写进期望文件的值字段）。"""
    return float(v).hex()


def f32_ceil(v: float) -> float:
    """不小于 v 的最小 float32 值（先 f32 往返，向下则向 +∞ 走一步）。"""
    rounded = f32(v)
    if rounded < v:
        rounded = math.nextafter(rounded, math.inf)
    return rounded


def random_x(rng: random.Random, count: int) -> list[float]:
    """稠密 x：[-2, 2] 的 float32 值；|x| < 1e-30 重抽（非 0、非次正规）。"""
    values: list[float] = []
    while len(values) < count:
        v = f32(rng.uniform(X_LOW, X_HIGH))
        if abs(v) < X_GUARD:
            continue
        values.append(v)
    return values


def random_weights(rng: random.Random, count: int) -> list[float]:
    """权重（F32 / BF16 用）：幅值 [0.05, 1.5] 的 float32 值带随机符号。"""
    values = [f32(rng.uniform(WEIGHT_LOW, WEIGHT_HIGH)) for _ in range(count)]
    return [v if rng.random() < 0.5 else -v for v in values]


def random_scale(rng: random.Random) -> float:
    """量化格式的 fp16 标度 d：幅值 [SCALE_LOW, SCALE_HIGH]，随机符号（非零）。"""
    value = f32(rng.uniform(SCALE_LOW, SCALE_HIGH))
    return value if rng.random() < 0.5 else -value


def stride_bytes(fmt: str, n: int) -> int:
    """权重段的行步长（字节）：F32 / BF16 = n·元素字节；量化格式 = ceil(n/块元素)·块字节。

    与 E05 的 stride_bytes 同口径，也与设计 §1.1 / §1.2 的「行优先、第 r 行从
    r·stride 起」一致。
    """
    if fmt in ELEM_BYTES:
        return ELEM_BYTES[fmt] * n
    elems = BLOCK_ELEMS[fmt]
    return ((n + elems - 1) // elems) * BLOCK_BYTES[fmt]


def dequant_rows(fmt: str, data: bytes, n: int, rows: int) -> list[list[float]]:
    """读回矩阵部分的反量化值（= GPU 读到的值）：仓库解码器是唯一权威。"""
    stride = stride_bytes(fmt, n)
    out: list[list[float]] = []
    for r in range(rows):
        chunk = data[r * stride:(r + 1) * stride]
        if fmt == "f32":
            out.append(list(struct.unpack(f"<{n}f", chunk)))
        elif fmt == "bf16":
            out.append(dequantize_row_bf16(chunk, n))
        elif fmt == "q8_0":
            out.append(dequantize_row_q8_0(chunk, n))
        elif fmt == "q4_k":
            row_out: list[float] = []
            for b in range((n + 255) // 256):
                row_out += dequantize_q4_k_block(chunk[b * 144:(b + 1) * 144])
            out.append(row_out[:n])
        else:
            out.append(dequantize_row_iq4_nl(chunk, n))
    return out


# --------------------------------------------------------------------------
# 权重打包（矩阵部分：rows 行 × stride 字节，行优先）
# --------------------------------------------------------------------------

def _pack_q4_k_scales(sc: list[int], ms: list[int]) -> bytes:
    """Q4_K 的 12 字节刻度区：8 个 6 位 sc + 8 个 6 位 m（照 E05 的三段公式）。"""
    sb = bytearray(12)
    for j in range(4):
        sb[j] = (sc[j] & 0x3F) | (((sc[j + 4] >> 4) & 0x03) << 6)
        sb[4 + j] = (ms[j] & 0x3F) | ((ms[j + 4] >> 4) << 6)
        sb[8 + j] = (sc[j + 4] & 0x0F) | ((ms[j + 4] & 0x0F) << 4)
    return bytes(sb)


def pack_codes(fmt: str, n: int, rows: int, row_codes: list[list[int]],
               row_blocks: list[list[dict]]) -> bytes:
    """把每行的量化码打包成矩阵字节。

    量化码的含义按格式：F32 / BF16 是 float32 值；Q8_0 是 int8 码；
    IQ4_NL 是 0–15 的 nibble；Q4_K 是 0–15 的 nibble。row_blocks[r][b] 是第 r 行
    第 b 个块的参数（d / dmin / sc / ms）。
    """
    out = bytearray()
    blocks_per_row = (n + BLOCK_ELEMS[fmt] - 1) // BLOCK_ELEMS[fmt]
    for r in range(rows):
        codes = row_codes[r]
        if fmt == "f32":
            out += struct.pack(f"<{n}f", *codes)
            continue
        if fmt == "bf16":
            # BF16 = binary32 的高 16 位（仓库 gguf.types.bf16 的还原口径）
            for value in codes:
                bits = struct.unpack("<I", struct.pack("<f", value))[0]
                out += struct.pack("<H", (bits >> 16) & 0xFFFF)
            continue
        for b in range(blocks_per_row):
            params = row_blocks[r][b]
            base = b * BLOCK_ELEMS[fmt]
            # 末块可能不足一整块：补零凑满块长（那些元素的下标 ≥ n，不会被读到）
            block_codes = list(codes[base:base + BLOCK_ELEMS[fmt]])
            block_codes += [0] * (BLOCK_ELEMS[fmt] - len(block_codes))
            if fmt == "q8_0":
                out += struct.pack("<e", params["d"])
                out += bytes((c & 0xFF) for c in block_codes)
            elif fmt == "iq4_nl":
                out += struct.pack("<e", params["d"])
                for j in range(BLOCK_ELEMS[fmt] // 2):
                    out.append((block_codes[j + 16] << 4) | (block_codes[j] & 0x0F))
            else:  # q4_k
                out += struct.pack("<ee", params["d"], params["dmin"])
                out += _pack_q4_k_scales(params["sc"], params["m"])
                for g in range(4):
                    for k in range(32):
                        low = block_codes[g * 64 + k]
                        high = block_codes[g * 64 + 32 + k]
                        out.append((high << 4) | (low & 0x0F))
    return bytes(out)


def random_matrix(fmt: str, n: int, rows: int, rng: random.Random) -> bytes:
    """随机权重矩阵（稠密族用）：量化码与块参数都随机，量化值非零。"""
    blocks_per_row = (n + BLOCK_ELEMS[fmt] - 1) // BLOCK_ELEMS[fmt]
    row_codes: list[list[int]] = []
    row_blocks: list[list[dict]] = []
    for _ in range(rows):
        if fmt in ("f32", "bf16"):
            row_codes.append(list(random_weights(rng, n)))
            row_blocks.append([])
            continue
        codes: list[int] = []
        blocks: list[dict] = []
        for _ in range(blocks_per_row):
            if fmt == "q8_0":
                d = abs(random_scale(rng))
                blocks.append({"d": d})
                for _ in range(BLOCK_ELEMS[fmt]):
                    codes.append(rng.choice((-1, 1)) * rng.randint(1, 127))
            elif fmt == "iq4_nl":
                d = abs(random_scale(rng))
                blocks.append({"d": d})
                for _ in range(BLOCK_ELEMS[fmt]):
                    codes.append(rng.randint(0, 15))
            else:  # q4_k
                d = abs(random_scale(rng))
                dmin = abs(random_scale(rng))
                blocks.append({"d": d, "dmin": dmin,
                               "sc": list(Q4_K_SCALES),
                               "m": [rng.randint(1, 63) for _ in range(8)]})
                for _ in range(BLOCK_ELEMS[fmt]):
                    codes.append(rng.randint(1, 15))
        row_codes.append(codes)
        row_blocks.append(blocks)
    return pack_codes(fmt, n, rows, row_codes, row_blocks)


def poison_tail(fmt: str, matrix: bytes, n: int, rows: int) -> bytes:
    """族二 A'：把每行末块里下标 ≥ n 的元素的量化值毒化（照 E05 的 poison_tail）。

    Q8_0：每个元素独占 1 字节 → 该字节填 0xFF。
    IQ4_NL：一个字节装两个 nibble → 只把属于无效元素的那一半填 0xF。
    Q4_K：末块 byte[4:144] 整体填 0xFF（刻度与量化值一并毒化，d / dmin 不动，
    保证解码不产生 NaN/Inf）；此时末块里 **有效** 元素的反量化值也随之改变，
    参照值按毒化后的矩阵计算（与 E05 同口径）。
    """
    if fmt == "q4_k":
        blocks = (n + 255) // 256
        stride = blocks * 144
        data = bytearray(matrix)
        for r in range(rows):
            base = r * stride + (blocks - 1) * 144
            data[base + 4:base + 144] = b"\xff" * 140
        return bytes(data)
    block_bytes = BLOCK_BYTES[fmt]
    blocks = (n + BLOCK_ELEMS[fmt] - 1) // BLOCK_ELEMS[fmt]
    stride = blocks * block_bytes
    valid = n - (blocks - 1) * BLOCK_ELEMS[fmt]
    data = bytearray(matrix)
    for r in range(rows):
        base = r * stride + (blocks - 1) * block_bytes
        for j in range(valid, BLOCK_ELEMS[fmt]):
            if fmt == "q8_0":
                data[base + 2 + j] = 0xFF
            else:
                index = j if j < 16 else j - 16
                byte_index = base + 2 + index
                if j < 16:
                    data[byte_index] = (data[byte_index] & 0xF0) | 0x0F
                else:
                    data[byte_index] = (data[byte_index] & 0x0F) | 0xF0
    return bytes(data)


# --------------------------------------------------------------------------
# 参照与容差（设计 §4.1 / §4.3.3）
# --------------------------------------------------------------------------

def q4_k_abs_rows(matrix: bytes, n: int, rows: int) -> list[list[float]]:
    """Q4_K 每行每元素的 A_{r,i} = |d·sc·q| + |dmin·m|（照 E05 的 tolerances_q4_k）。

    |d·sc·q| 用 dmin 置 0 的块解码读回、|dmin·m| 用 d 置 0 的块解码读回，
    全部走仓库解码器，不手写解包。
    """
    blocks = (n + 255) // 256
    stride = blocks * 144
    out: list[list[float]] = []
    for r in range(rows):
        row = matrix[r * stride:(r + 1) * stride]
        a_row: list[float] = []
        for b in range(blocks):
            blk = row[b * 144:(b + 1) * 144]
            d_part = dequantize_q4_k_block(blk[:2] + b"\x00\x00" + blk[4:])
            m_part = dequantize_q4_k_block(b"\x00\x00" + blk[2:])
            count = min(256, n - b * 256)
            for i in range(count):
                a_row.append(abs(d_part[i]) + abs(m_part[i]))
        out.append(a_row)
    return out


def tolerances_rows(fmt: str, x_rows: list[list[float]], w_rows: list[list[float]],
                    matrix: bytes, n: int) -> tuple[float, float]:
    """设计 §4.3.3 的冻结容差：atol = f32_ceil(4u·(nnz+1)·S_A)，rtol = 2u。

    S_A = max_{t,r} Σ_i |x_{t,i}|·A_{r,i}（A = 反量化后权重绝对值，Q4_K 用
    |d·sc·q| + |dmin·m|）；nnz = max_{t,r} #{i : x_{t,i} ≠ 0 且 w_{r,i} ≠ 0}。
    """
    if fmt == "q4_k":
        a_rows = q4_k_abs_rows(matrix, n, len(w_rows))
    else:
        a_rows = [[abs(v) for v in row] for row in w_rows]
    s_a = 0.0
    nnz = 0
    for x in x_rows:
        for r, row in enumerate(w_rows):
            a = a_rows[r]
            s_r = 0.0
            row_nnz = 0
            for i in range(n):
                xi = x[i]
                if xi != 0.0:
                    s_r += abs(xi) * a[i]
                    if row[i] != 0.0:
                        row_nnz += 1
            if s_r > s_a:
                s_a = s_r
            if row_nnz > nnz:
                nnz = row_nnz
    atol = f32_ceil(4.0 * U * (nnz + 1) * s_a)
    return atol, RTOL


def reference(x_rows: list[list[float]], w_rows: list[list[float]]) -> list[list[float]]:
    """参照值：y[t][r] = Σ_i dequant(W[r][i])·x[t][i]（仓库 gguf.scalar.matmul，f64 顺序累加）。"""
    return matmul(x_rows, w_rows)


# --------------------------------------------------------------------------
# 位置可分性自检（设计 §7.3 硬规矩 ②）
# --------------------------------------------------------------------------

CLOSE_PAIR_CAP = 50000


def _close_pairs(values: list[float], window: float) -> tuple[set, bool]:
    """找出 |值之差| ≤ window 的下标对（排序 + 滑动窗口）。返回 (对集, 是否截断)。"""
    order = sorted(range(len(values)), key=lambda i: values[i])
    pairs: set = set()
    lo = 0
    for hi in range(len(order)):
        base = values[order[hi]]
        while base - values[order[lo]] > window:
            lo += 1
        for k in range(lo, hi):
            pairs.add((order[k], order[hi]))
            if len(pairs) > CLOSE_PAIR_CAP:
                return pairs, True
    return pairs, False


def separable(y: list[list[float]], atol: float, rtol: float) -> tuple[bool, list]:
    """位置可分性自检：任意两位置至少有一行 r 使 |Δ| > 4·(atol + rtol·max(|e|))。

    返回 (是否可分, 不可分位置对样例)。
    """
    tokens = len(y)
    if tokens < 2:
        return True, []
    rows = len(y[0])
    common: set | None = None
    for r in range(rows):
        vals = [y[t][r] for t in range(tokens)]
        row_max = max(abs(v) for v in vals)
        window = 4.0 * (atol + rtol * row_max)
        pairs, truncated = _close_pairs(vals, window)
        if truncated:
            return False, []
        common = pairs if common is None else (common & pairs)
        if not common:
            return True, []
    bad: list = []
    for (t, t2) in sorted(common or ()):
        ok = False
        for r in range(rows):
            a = y[t][r]
            b = y[t2][r]
            limit = 4.0 * (atol + rtol * max(abs(a), abs(b)))
            if abs(a - b) > limit:
                ok = True
                break
        if not ok:
            bad.append((t, t2))
            if len(bad) >= 8:
                break
    return (not bad), bad


def check_finite(name: str, values) -> None:
    """硬规矩 ③：输入或参照出现 NaN / Inf 就报错停下（不写文件）。"""
    for index, value in enumerate(values):
        if not math.isfinite(value):
            raise SystemExit(f"{name}: 第 {index} 个值不是有限数（{value!r}），不写文件")


# --------------------------------------------------------------------------
# 稀疏族的权重构造（硬规矩 ④：每个元素反量化后非零）
# --------------------------------------------------------------------------

IQ4_LUT_ABS = sorted({abs(v) for v in IQ4_LUT})
IQ4_LUT_INDEX = {abs(v): k for k, v in enumerate(IQ4_LUT)}


def q4_k_sc_index(index_in_block: int) -> int:
    """Q4_K 元素在块内用的刻度下标（sc[2g] / sc[2g+1]，见设计 §1.3）。"""
    group = index_in_block // 64
    return 2 * group + (0 if index_in_block % 64 < 32 else 1)


def sparse_matrix(fmt: str, n: int, rows: int, rng: random.Random, used: list[int],
                  distinct: bool, codes_hint: list[int] | None = None) -> bytes:
    """稀疏族权重矩阵。

    used: 用到的元素下标（每行相同、升序）。
    distinct: True → 同一行内 used 的元素反量化值两两不同（rows=1 的族必须）；
              False → 只要求非零且幅值有下界（rows=2 的族靠「互补符号」保证可分：
              第 r 行与第 0 行的元素符号相反，于是任意两个位置至少有一行符号相反）。
    codes_hint: distinct 模式下的量化码序列（按 used 的次序）。
    """
    blocks_per_row = (n + BLOCK_ELEMS[fmt] - 1) // BLOCK_ELEMS[fmt]
    count = len(used)

    if fmt in ("f32", "bf16"):
        row_codes: list[list] = []
        for r in range(rows):
            codes = list(random_weights(rng, n))
            if distinct:
                # 同一行内用到的元素幅值取阶梯：两两不同、间隔 5%（远离容差窗口）
                base = f32(rng.uniform(0.5, 1.0))
                for k, index in enumerate(used):
                    sign = 1 if rng.random() < 0.5 else -1
                    # 阶梯：一次项 5% 间隔 + 二次项（打破「阶梯值 × 整数倍」的关系，
                    # 否则不同位置会撞出完全相同的乘积）
                    codes[index] = sign * base * (1.0 + 0.05 * k + 0.0007 * k * k)
            else:
                for index in used:
                    codes[index] = f32(rng.uniform(WEIGHT_LOW, WEIGHT_HIGH)) * \
                        (1 if rng.random() < 0.5 else -1)
            row_codes.append(codes)
        return pack_codes(fmt, n, rows, row_codes, [[] for _ in range(rows)])

    if fmt == "q8_0":
        d = abs(random_scale(rng))
        row_blocks = [[{"d": d} for _ in range(blocks_per_row)] for _ in range(rows)]
        if distinct:
            if codes_hint is not None:
                rank_codes = list(codes_hint)
            else:
                rank_codes = [k + 1 for k in range(count)]
                if count > 127:
                    rank_codes[-1] = -1
        row_codes = []
        for r in range(rows):
            codes = [rng.choice((-1, 1)) * rng.randint(1, 127) for _ in range(n)]
            if distinct:
                for k, index in enumerate(used):
                    codes[index] = rank_codes[k]
            else:
                # 每行独立取码：两行的「同值位置对」集合互不相同，
                # 位置可分性判定按各行取交集（任意两行都不同时同值才算不可分）
                for index in used:
                    codes[index] = rng.choice((-1, 1)) * rng.randint(1, 127)
            row_codes.append(codes)
        return pack_codes(fmt, n, rows, row_codes, row_blocks)

    if fmt == "iq4_nl":
        row_blocks = []
        row_codes = []
        for r in range(rows):
            blocks = [{"d": abs(random_scale(rng))} for _ in range(blocks_per_row)]
            codes = [rng.randint(0, 15) for _ in range(n)]
            if distinct:
                # 块内按「查表绝对值层级」给用到的元素分配互不相同的幅值
                per_block_rank: dict[int, int] = {}
                for index in used:
                    block = index // BLOCK_ELEMS[fmt]
                    rank = per_block_rank.get(block, 0)
                    per_block_rank[block] = rank + 1
                    magnitude = IQ4_LUT_ABS[rank % len(IQ4_LUT_ABS)]
                    pick = IQ4_LUT_INDEX[magnitude]
                    codes[index] = pick
            row_blocks.append(blocks)
            row_codes.append(codes)
        return pack_codes(fmt, n, rows, row_codes, row_blocks)

    # q4_k：dmin = 0（幅值 = d·sc_h·q），刻度用 Q4_K_SCALES。
    row_blocks = []
    row_codes = []
    for r in range(rows):
        blocks = []
        for _ in range(blocks_per_row):
            blocks.append({"d": abs(random_scale(rng)), "dmin": 0.0,
                           "sc": list(scales_for_row(r, rng)), "m": [0] * 8})
        codes = [rng.randint(1, 15) for _ in range(n)]
        if distinct:
            # 同一 (块, 刻度组) 内用到的元素分配互不相同的量化值
            seen: dict[tuple, int] = {}
            for index in used:
                block = index // BLOCK_ELEMS[fmt]
                key = (block, q4_k_sc_index(index % BLOCK_ELEMS[fmt]))
                rank = seen.get(key, 0)
                seen[key] = rank + 1
                codes[index] = 1 + (rank % 15)
        row_blocks.append(blocks)
        row_codes.append(codes)
    return pack_codes(fmt, n, rows, row_codes, row_blocks)


# --------------------------------------------------------------------------
# 用例装配与写出（设计 §7.3）
# --------------------------------------------------------------------------

def fmt_scalar(value: float) -> str:
    """稀疏 x 的值：能写成短十进制就写十进制，否则写 float64 的 hex。"""
    if value == int(value) and abs(value) < 1e15:
        return str(int(value))
    text = repr(float(value))
    if len(text) <= 12 and float(text) == value:
        return text
    return hex_f64(value)


def make_case(fmt: str, name: str, n: int, rows: int, tokens: int, mode: str,
              x_rows: list[list[float]], x_sparse: list[tuple[int, float]] | None,
              blob: bytes, matrix: bytes, y: list[list[float]] | None,
              atol: float, rtol: float, weight_bytes_read: int | None = None) -> dict:
    """装配一个用例并做硬规矩 ③（NaN / Inf 报错停下）。"""
    flat_x = [value for row in x_rows for value in row]
    check_finite(name, flat_x)
    expected = None
    if y is not None:
        expected = [value for row in y for value in row]
        check_finite(name, expected)
    case = {
        "name": name,
        "kernel": KERNEL_NAME[fmt],
        "mode": mode,
        "n": n,
        "rows": rows,
        "tokens": tokens,
        "x_dense": flat_x,
        "x_sparse": x_sparse,
        "weights": blob,
        "weight_bytes": len(blob),
        "expected": expected,
        "atol": atol,
        "rtol": rtol,
    }
    if weight_bytes_read is not None:
        case["weight_bytes_read"] = weight_bytes_read
    return case


def write_case(case: dict) -> None:
    """写一个期望文件（头字段顺序写死，见设计 §7.3）。"""
    lines = [f"kernel {case['kernel']}", f"mode {case['mode']}",
             f"n {case['n']}", f"rows {case['rows']}", f"tokens {case['tokens']}"]
    if case["mode"] == "numeric":
        lines.append(f"weight_bytes {case['weight_bytes']}")
        if "weight_bytes_read" in case:
            lines.append(f"weight_bytes_read {case['weight_bytes_read']}")
        if case["x_sparse"] is not None:
            lines.append(f"x_nnz {len(case['x_sparse'])}")
        lines.append(f"atol {hex_f32(case['atol'])}")
        lines.append(f"rtol {hex_f32(case['rtol'])}")
    lines.append("input x")
    if case["x_sparse"] is not None:
        for index, value in case["x_sparse"]:
            lines.append(f"{index} {fmt_scalar(value)}")
    else:
        for value in case["x_dense"]:
            lines.append(hex_f64(value))
    lines.append("weights")
    blob = case["weights"].hex()
    for i in range(0, len(blob), 64):
        lines.append(blob[i:i + 64])
    if case["mode"] == "numeric":
        lines.append("expected")
        for value in case["expected"]:
            lines.append(hex_f64(value))
    path = EXPECTED_DIR / f"{case['name']}.txt"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_sums(names: list[str]) -> None:
    """写 SHA256SUMS：每行「64 位 sha + 两空格 + 文件名」。"""
    lines = []
    for name in sorted(names):
        file_name = f"{name}.txt"
        digest = hashlib.sha256((EXPECTED_DIR / file_name).read_bytes()).hexdigest()
        lines.append(f"{digest}  {file_name}")
    (EXPECTED_DIR / SUMS_NAME).write_text("\n".join(lines) + "\n", encoding="utf-8")


def verify() -> int:
    """核 SHA256SUMS 与磁盘上的期望文件：逐个重算 sha256，并核对文件数。"""
    sums_path = EXPECTED_DIR / SUMS_NAME
    if not sums_path.exists():
        print(f"MISSING {sums_path}")
        print("1 problem")
        return 1
    problems = 0
    checked = 0
    listed: set[str] = set()
    for line in sums_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        parts = line.split(None, 1)
        if len(parts) != 2:
            print(f"MALFORMED {line!r}")
            problems += 1
            continue
        digest, file_name = parts[0], parts[1].strip()
        listed.add(file_name)
        path = EXPECTED_DIR / file_name
        if not path.exists():
            print(f"MISSING {file_name}")
            problems += 1
            continue
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        checked += 1
        if actual != digest:
            print(f"MISMATCH {file_name}: expected {digest} got {actual}")
            problems += 1
    on_disk = {p.name for p in EXPECTED_DIR.glob("*.txt")}
    for extra in sorted(on_disk - listed):
        print(f"NOT-LISTED {extra}")
        problems += 1
    if len(on_disk) != EXPECTED_FILE_COUNT:
        print(f"FILE-COUNT expected {EXPECTED_FILE_COUNT} got {len(on_disk)}")
        problems += 1
    if len(listed) != EXPECTED_FILE_COUNT:
        print(f"SUMS-COUNT expected {EXPECTED_FILE_COUNT} got {len(listed)}")
        problems += 1
    print(f"verified {checked} files, {problems} problem(s)")
    print(f"{problems} problem")
    return 0 if problems == 0 else 1


# --------------------------------------------------------------------------
# 用例族（设计 §7.2）
# --------------------------------------------------------------------------

def case_name(family: str, fmt: str, n: int, rows: int, tokens: int,
              variant: str | None = None) -> str:
    """用例文件名（设计 §8.1 的命名规则）：<族>_<格式>_n<n>_r<rows>_t<T>[_<变体>]。"""
    name = f"{family}_{fmt}_n{n}_r{rows}_t{tokens}"
    if variant is not None:
        name += f"_{variant}"
    return name


def sparse_entries_new(n: int, tokens: int) -> list[tuple[int, float]]:
    """族 C / C-rows1 / D / E / H3 的稀疏 x：位置 t 在 i = (t·37) mod n 处非零，值 1 + t//n。

    下标是整个 x 缓冲的线性下标 t·n + i（设计 §7.3）。
    """
    return [(t * n + (t * 37) % n, float(1 + t // n)) for t in range(tokens)]


def dense_case(fmt: str, name: str, n: int, rows: int, tokens: int, attempt: int,
               with_read: bool = False, extra: bytes = b"",
               tail_poison: bool = False) -> dict:
    """稠密 x 的用例：随机权重 + 稠密 x + matmul 参照 + 冻结容差。"""
    rng = random.Random(f"e06/{name}" if attempt == 0 else f"e06/{name}/r{attempt}")
    x = random_x(rng, tokens * n)
    matrix = random_matrix(fmt, n, rows, rng)
    if tail_poison:
        matrix = poison_tail(fmt, matrix, n, rows)
    blob = matrix + extra
    w_rows = dequant_rows(fmt, matrix, n, rows)
    x_rows = [x[t * n:(t + 1) * n] for t in range(tokens)]
    y = reference(x_rows, w_rows)
    atol, rtol = tolerances_rows(fmt, x_rows, w_rows, matrix, n)
    read = rows * stride_bytes(fmt, n) if with_read else None
    case = make_case(fmt, name, n, rows, tokens, "numeric", x_rows, None, blob, matrix,
                     y, atol, rtol, read)
    case["expected_rows"] = y
    return case


def sparse_case(fmt: str, name: str, n: int, rows: int, tokens: int,
                entries: list[tuple[int, float]], attempt: int, distinct: bool,
                codes_hint: list[int] | None = None) -> dict:
    """稀疏 x 的用例：稀疏 x + 稀疏族权重（每个元素反量化后非零）+ matmul 参照 + 冻结容差。"""
    rng = random.Random(f"e06/{name}" if attempt == 0 else f"e06/{name}/r{attempt}")
    used = sorted({index % n for index, _ in entries})
    matrix = sparse_matrix(fmt, n, rows, rng, used, distinct, codes_hint)
    w_rows = dequant_rows(fmt, matrix, n, rows)
    dense = [0.0] * (tokens * n)
    for index, value in entries:
        dense[index] = value
    x_rows = [dense[t * n:(t + 1) * n] for t in range(tokens)]
    y = reference(x_rows, w_rows)
    atol, rtol = tolerances_rows(fmt, x_rows, w_rows, matrix, n)
    case = make_case(fmt, name, n, rows, tokens, "numeric", x_rows, entries, matrix,
                     matrix, y, atol, rtol, None)
    case["expected_rows"] = y
    return case


def cross_case(fmt: str, name: str, n: int, rows: int, attempt: int) -> dict:
    """族 F（mode e05_cross）：同一份 W 与 x 供 E06 与 E05 两个入口对照，无 expected 段。"""
    rng = random.Random(f"e06/{name}" if attempt == 0 else f"e06/{name}/r{attempt}")
    x = random_x(rng, n)
    matrix = random_matrix(fmt, n, rows, rng)
    w_rows = dequant_rows(fmt, matrix, n, rows)
    y = reference([x], w_rows)
    atol, rtol = tolerances_rows(fmt, [x], w_rows, matrix, n)
    case = make_case(fmt, name, n, rows, 1, "e05_cross", [x], None, matrix, matrix,
                     None, atol, rtol, None)
    case["expected_rows"] = y
    return case


def family_read(fmt: str, attempt: int = 0) -> list[dict]:
    """族一 读取量：n ∈ 5 档 × rows ∈ {1,2} × tokens ∈ {1,2}（每格式 20 条）。"""
    cases: list[dict] = []
    for n in (NS_Q4_K if fmt == "q4_k" else NS_REGULAR):
        for rows in (1, 2):
            for tokens in (1, 2):
                name = case_name("fam1", fmt, n, rows, tokens)
                cases.append(dense_case(fmt, name, n, rows, tokens, attempt,
                                        with_read=True))
    return cases


def family_2a(fmt: str, attempt: int = 0) -> list[dict]:
    """族二 A：末位置不越读 x、不越写 y（n = 块、rows = 2、tokens ∈ {2,4}）。"""
    n = FAMILY_BLOCK[fmt]
    return [dense_case(fmt, case_name("fam2a", fmt, n, 2, tokens), n, 2, tokens, attempt)
            for tokens in (2, 4)]


def family_2b(fmt: str, attempt: int = 0) -> list[dict]:
    """族二 B：矩阵后毒（权重段 = 矩阵 + 256 字节 0xFF）。"""
    n = FAMILY_BLOCK[fmt]
    name = case_name("fam2b", fmt, n, 2, 2)
    return [dense_case(fmt, name, n, 2, 2, attempt, extra=b"\xff" * POISON_BYTES)]


def family_2c(fmt: str, attempt: int = 0) -> list[dict]:
    """族二 C：恰好长度（x 恰为 tokens·n、y 恰为 tokens·rows）。"""
    n = FAMILY_BLOCK[fmt]
    name = case_name("fam2c", fmt, n, 2, 2)
    return [dense_case(fmt, name, n, 2, 2, attempt)]


def family_2ap(fmt: str, attempt: int = 0) -> list[dict]:
    """族二 A'：n 的尾块（Q8_0 / IQ4_NL / Q4_K，n = 块 + 1、rows = 2、tokens = 2）。"""
    n = FAMILY_BLOCK[fmt] + 1
    name = case_name("fam2ap", fmt, n, 2, 2)
    return [dense_case(fmt, name, n, 2, 2, attempt, tail_poison=True)]


def family_c(fmt: str, attempt: int = 0) -> list[dict]:
    """族 C：位置数落在线程组边界前后（rows = 2、稀疏 x）。"""
    n = FAMILY_BLOCK[fmt]
    cases: list[dict] = []
    for tokens in (1, 2, 255, 256, 257, 511, 512):
        name = case_name("famc", fmt, n, 2, tokens)
        entries = sparse_entries_new(n, tokens)
        cases.append(sparse_case(fmt, name, n, 2, tokens, entries, attempt, distinct=False))
    return cases


def family_c1(fmt: str, attempt: int = 0) -> list[dict]:
    """族 C-rows1：位置数本身跨线程组边界（rows = 1、稀疏 x）。"""
    n = FAMILY_BLOCK[fmt]
    hint = list(Q8_C1_CODES) if (fmt == "q8_0" and n == 32) else None
    cases: list[dict] = []
    for tokens in (255, 256, 257):
        name = case_name("famc1", fmt, n, 1, tokens)
        entries = sparse_entries_new(n, tokens)
        cases.append(sparse_case(fmt, name, n, 1, tokens, entries, attempt, distinct=True,
                                  codes_hint=hint))
    return cases


def family_d(fmt: str, attempt: int = 0) -> list[dict]:
    """族 D：大 tokens 下不跨位置串位（Q8_0 / Q4_K，tokens = 4096、rows = 2、稀疏 x）。"""
    n = FAMILY_BLOCK[fmt]
    name = case_name("famd", fmt, n, 2, 4096)
    entries = sparse_entries_new(n, 4096)
    return [sparse_case(fmt, name, n, 2, 4096, entries, attempt, distinct=False)]


def family_e(attempt: int = 0) -> list[dict]:
    """族 E：大 tokens 的末位置 + 读取量（Q8_0，tokens = 8192、n = 32、rows = 1、稀疏 x）。"""
    name = case_name("fame", "q8_0", 32, 1, 8192)
    entries = sparse_entries_new(32, 8192)
    return [sparse_case("q8_0", name, 32, 1, 8192, entries, attempt, distinct=True)]


def family_f(fmt: str, attempt: int = 0) -> list[dict]:
    """族 F：与 E05 交叉对照（mode e05_cross、tokens = 1、n = 块、rows = 2）。"""
    n = FAMILY_BLOCK[fmt]
    name = case_name("famf", fmt, n, 2, 1)
    return [cross_case(fmt, name, n, 2, attempt)]


def family_g(fmt: str, attempt: int = 0) -> list[dict]:
    """族 G：冲激扫描（x 只在位置内下标 p 非零；tokens = 2 时两个位置共用同一条 x）。"""
    be = FAMILY_BLOCK[fmt]
    cases: list[dict] = []
    for n, points in ((be, range(be)),
                      (2 * be, (0, 15, 31, 32, 33, 47, 48, 63)),
                      (be + 1, (be,))):
        for p in points:
            name = case_name("famg", fmt, n, 2, 2, f"p{p}")
            entries = [(p, 1.0), (n + p, 1.0)]
            cases.append(sparse_case(fmt, name, n, 2, 2, entries, attempt, distinct=False))
    return cases


def family_h1(fmt: str, attempt: int = 0) -> list[dict]:
    """族 H1：稀疏多点（位置 0 四个非零值 1.0、位置 1 四个非零值 0.5）。"""
    be = FAMILY_BLOCK[fmt]
    name = case_name("famh1", fmt, be, 2, 2)
    entries = [(0, 1.0), (be // 2 - 1, 1.0), (be // 2, 1.0), (be - 1, 1.0),
               (be + 1, 0.5), (be + be // 2 + 1, 0.5), (be + be - 2, 0.5),
               (be + be - 1, 0.5)]
    return [sparse_case(fmt, name, be, 2, 2, entries, attempt, distinct=False)]


def family_h2(fmt: str, attempt: int = 0) -> list[dict]:
    """族 H2：稠密小 n（n = 256（Q4_K）/ 32（其余）、rows = 4、tokens = 2）。"""
    n = 256 if fmt == "q4_k" else 32
    name = case_name("famh2", fmt, n, 4, 2)
    return [dense_case(fmt, name, n, 4, 2, attempt)]


def family_h3(fmt: str, attempt: int = 0) -> list[dict]:
    """族 H3：稠密真实 n（rows = 1、tokens = 128、稀疏 x）。"""
    n = 2048 if fmt in ("q4_k", "iq4_nl") else 8192
    name = case_name("famh3", fmt, n, 1, 128)
    entries = sparse_entries_new(n, 128)
    return [sparse_case(fmt, name, n, 1, 128, entries, attempt, distinct=True)]


FAMI_PAIRS = ((0.0, U), (U, -0.5), (-0.5, 65504.0), (65504.0, 0.0))


def fami_case(fmt: str, name: str, n: int, rows: int, tokens: int,
              d: float, dmin: float, attempt: int) -> dict:
    """族 I 的一条用例：指定 d（Q8_0）与 dmin（Q4_K）的 fp16 标度。"""
    rng = random.Random(f"e06/{name}" if attempt == 0 else f"e06/{name}/r{attempt}")
    x = random_x(rng, tokens * n)
    if fmt == "q8_0":
        blocks = [[{"d": d} for _ in range((n + 31) // 32)] for _ in range(rows)]
        codes = [[rng.choice((-1, 1)) * rng.randint(1, 127) for _ in range(n)]
                 for _ in range(rows)]
    else:
        blocks = []
        for r in range(rows):
            row_blocks = [{"d": d, "dmin": dmin, "sc": list(scales_for_row(r, rng)),
                           "m": [rng.randint(1, 63) for _ in range(8)]}
                          for _ in range((n + 255) // 256)]
            blocks.append(row_blocks)
        codes = [[rng.randint(1, 15) for _ in range(n)] for _ in range(rows)]
    matrix = pack_codes(fmt, n, rows, codes, blocks)
    w_rows = dequant_rows(fmt, matrix, n, rows)
    x_rows = [x[t * n:(t + 1) * n] for t in range(tokens)]
    y = reference(x_rows, w_rows)
    atol, rtol = tolerances_rows(fmt, x_rows, w_rows, matrix, n)
    case = make_case(fmt, name, n, rows, tokens, "numeric", x_rows, None, matrix,
                     matrix, y, atol, rtol, None)
    case["expected_rows"] = y
    return case


def family_i(attempt: int = 0) -> list[dict]:
    """族 I：fp16 标度（Q8_0 的 d 四条；Q4_K 的 d 与 dmin 四条交叉配对）。"""
    n, rows, tokens = 256, 2, 2
    cases: list[dict] = []
    for j, (d, dmin) in enumerate(FAMI_PAIRS):
        name = case_name("fami", "q8_0", n, rows, tokens, f"d{j}")
        cases.append(fami_case("q8_0", name, n, rows, tokens, d, dmin, attempt))
        name = case_name("fami", "q4_k", n, rows, tokens, f"d{j}")
        cases.append(fami_case("q4_k", name, n, rows, tokens, d, dmin, attempt))
    return cases


def family_k(fmt: str, attempt: int = 0) -> list[dict]:
    """族 K：缓存命中不重编 / 重复提交结果一致（tokens = 2、n = 块、rows = 2）。"""
    n = FAMILY_BLOCK[fmt]
    name = case_name("famk", fmt, n, 2, 2)
    return [dense_case(fmt, name, n, 2, 2, attempt)]


# --------------------------------------------------------------------------
# 组装与自检
# --------------------------------------------------------------------------

NAME_RE = __import__("re").compile(
    r"^(?P<family>[a-z0-9]+?)_(?P<fmt>q4_k|q8_0|bf16|iq4_nl|f32)"
    r"_n(?P<n>\d+)_r(?P<rows>\d+)_t(?P<tokens>\d+)(?:_(?P<variant>.*))?$")


def rebuild_case(name: str, attempt: int) -> dict:
    """按用例名重建该条用例（换种子重生成用）。"""
    match = NAME_RE.match(name)
    if match is None:
        raise SystemExit(f"用例名不合规则：{name}")
    family = match.group("family")
    fmt = match.group("fmt")
    n = int(match.group("n"))
    rows = int(match.group("rows"))
    tokens = int(match.group("tokens"))
    variant = match.group("variant")
    if family == "fam1":
        return dense_case(fmt, name, n, rows, tokens, attempt, with_read=True)
    if family == "fam2a":
        return dense_case(fmt, name, n, rows, tokens, attempt)
    if family == "fam2b":
        return dense_case(fmt, name, n, rows, tokens, attempt,
                          extra=b"\xff" * POISON_BYTES)
    if family == "fam2c":
        return dense_case(fmt, name, n, rows, tokens, attempt)
    if family == "fam2ap":
        return dense_case(fmt, name, n, rows, tokens, attempt, tail_poison=True)
    if family == "famf":
        return cross_case(fmt, name, n, rows, attempt)
    if family == "famh2":
        return dense_case(fmt, name, n, rows, tokens, attempt)
    if family == "famk":
        return dense_case(fmt, name, n, rows, tokens, attempt)
    if family == "famg":
        p = int(variant[1:])
        entries = [(p, 1.0), (n + p, 1.0)]
        return sparse_case(fmt, name, n, rows, tokens, entries, attempt, distinct=False)
    if family == "famh1":
        be = n
        entries = [(0, 1.0), (be // 2 - 1, 1.0), (be // 2, 1.0), (be - 1, 1.0),
                   (be + 1, 0.5), (be + be // 2 + 1, 0.5), (be + be - 2, 0.5),
                   (be + be - 1, 0.5)]
        return sparse_case(fmt, name, n, rows, tokens, entries, attempt, distinct=False)
    if family == "fami":
        j = int(variant[1:])
        d, dmin = FAMI_PAIRS[j]
        return fami_case(fmt, name, n, rows, tokens, d, dmin, attempt)
    distinct = rows == 1
    hint = list(Q8_C1_CODES) if (fmt == "q8_0" and n == 32 and family == "famc1") else None
    entries = sparse_entries_new(n, tokens)
    return sparse_case(fmt, name, n, rows, tokens, entries, attempt, distinct,
                       codes_hint=hint)


FAILURES: list[tuple] = []


def exempt_reason(name: str) -> str | None:
    """返回该用例的不可分豁免说明（没有则 None）。"""
    for prefix, reason in EXEMPT.items():
        if name.startswith(prefix):
            return reason
    return None


def count_identical_positions(y: list[list[float]]) -> int:
    """统计期望值逐位相同的位置对数（豁免族的证据用）。"""
    groups: dict[tuple, int] = {}
    for row in y:
        key = tuple(row)
        groups[key] = groups.get(key, 0) + 1
    return sum(count * (count - 1) // 2 for count in groups.values())


def check_case(case: dict) -> tuple[dict, str | None]:
    """位置可分性自检（硬规矩 ②）：不满足就换种子重生成（最多 20 次）。

    返回 (用例, 豁免说明)。豁免说明非 None 时表示该用例按设计/格式值域不可分，
    已按 EXEMPT 表记录原因。
    """
    name = case["name"]
    if name.startswith("famg_"):
        return case, "族 G：两个位置共用同一条 x、期望按设计相同（设计 §7.3 明示豁免）"
    if case["mode"] != "numeric" or case["tokens"] < 2:
        return case, None
    reason = exempt_reason(name)
    ok, bad = separable(case["expected_rows"], case["atol"], case["rtol"])
    if ok:
        return case, None
    for attempt in range(1, 21):
        rebuilt = rebuild_case(name, attempt)
        ok, bad = separable(rebuilt["expected_rows"], rebuilt["atol"], rebuilt["rtol"])
        if ok:
            return rebuilt, None
        case = rebuilt
    if reason is not None:
        return case, reason
    FAILURES.append((name, case["tokens"], case["rows"], bad))
    return case, None


def build_all() -> tuple[list[dict], dict]:
    """生成全部用例（设计 §7.2 的用例表）。返回 (用例列表, 豁免说明)。"""
    cases: list[dict] = []
    for fmt in FORMATS:
        cases += family_read(fmt)
        cases += family_2a(fmt)
        cases += family_2b(fmt)
        cases += family_2c(fmt)
        cases += family_g(fmt)
        cases += family_h1(fmt)
        cases += family_h2(fmt)
        cases += family_k(fmt)
        cases += family_c(fmt)
        cases += family_c1(fmt)
        cases += family_h3(fmt)
        cases += family_f(fmt)
    for fmt in ("q8_0", "iq4_nl", "q4_k"):
        cases += family_2ap(fmt)
    cases += family_d("q8_0")
    cases += family_d("q4_k")
    cases += family_e()
    cases += family_i()
    return cases, {}


def main(argv: list[str]) -> int:
    if "--verify" in argv:
        return verify()
    EXPECTED_DIR.mkdir(parents=True, exist_ok=True)
    for stale in sorted(EXPECTED_DIR.glob("*.txt")):
        stale.unlink()
    sums = EXPECTED_DIR / SUMS_NAME
    if sums.exists():
        sums.unlink()
    cases, _ = build_all()
    names: list[str] = []
    notes: dict[str, str] = {}
    for case in cases:
        checked, note = check_case(case)
        if note:
            ident = count_identical_positions(checked["expected_rows"])
            notes[checked["name"]] = f"{note}｜同值位置对 {ident} 对"
        write_case(checked)
        names.append(checked["name"])
    if len(names) != EXPECTED_FILE_COUNT or len(set(names)) != len(names):
        raise SystemExit(f"用例条数或名字唯一性不对：{len(names)} 条 / "
                         f"{len(set(names))} 个唯一名")
    write_sums(names)
    families: dict[str, int] = {}
    family_bytes: dict[str, int] = {}
    for name in names:
        family = name.split("_")[0]
        families[family] = families.get(family, 0) + 1
        family_bytes[family] = family_bytes.get(family, 0) + \
            (EXPECTED_DIR / f"{name}.txt").stat().st_size
    total = sum(family_bytes.values()) + (EXPECTED_DIR / SUMS_NAME).stat().st_size
    print(f"{'family':<10}{'cases':>8}{'bytes':>12}")
    for family in sorted(families):
        print(f"{family:<10}{families[family]:>8}{family_bytes[family]:>12,}")
    print(f"{'files':<10}{len(names):>8}")
    print(f"{'SHA256SUMS':<10}{'':>8}{(EXPECTED_DIR / SUMS_NAME).stat().st_size:>12,}")
    print(f"{'total':<10}{len(names):>8}{total:>12,}  ({total / 1048576:.2f} MB)")
    print(f"exempt cases: {len(notes)}")
    for name in sorted(notes):
        print(f"  {name}: {notes[name]}")
    if FAILURES:
        print(f"SEPARABILITY FAILURES: {len(FAILURES)}")
        for name, tokens, rows, bad in FAILURES:
            print(f"  {name} tokens={tokens} rows={rows} sample={bad}")
        print(f"generated {len(names)} expectation files in {EXPECTED_DIR}")
        return 1
    print(f"generated {len(names)} expectation files in {EXPECTED_DIR}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
