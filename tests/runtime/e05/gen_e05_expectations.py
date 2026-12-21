#!/usr/bin/env python3
"""E05 gemv 期望文件生成器：F32 + BF16（E05.01）+ Q8_0 + IQ4_NL（E05.02）+ Q4_K（E05.03）。

依据设计 docs/engine/design/E-gemv.md（v2.3）：

- §4.1 / §7.3：参照只来自仓库已合入的 gguf.scalar.matmul（f64 顺序点积）
  与 gguf.types.bf16.dequantize_row_bf16（BF16 权重读回值 = GPU 读到的
  值），不手写点积、不手写反量化、不调用被测的 C++/MSL；输入与权重由
  本脚本独占构造并写进期望文件，C++ 自测只读文件。
- §4.2 / §4.4：atol / rtol 逐用例按公式算好写进文件（atol 向上取到
  float32；rtol = 2u 恰为 float32 精确值），自测不重算公式。
- §7.3：每用例一个 .txt；头字段不含 name（加载器只认固定字段表，未知
  key 报错——这是与 gen_e04 有意不同的一处）；weights 段是十六进制字节
  流，每行 64 个字符（32 字节）。
- SHA256SUMS 的写法与 --verify 语义照 gen_e04：只追加新行；verify 逐行
  核对，末行打印 verified N files, N problem(s)，有问题退出 1。

取值域（不含次正规）：
- 权重幅值 [0.05, 1.5] 带随机符号；先 f32 往返再打包（F32 打包 '<f'，
  BF16 打包 '<e'，读回值即 GPU 读到的值）。
- x 稠密 [-2, 2] 先 f32 往返，|x| < 1e-30 重抽（保证非 0、非次正规）；
  乘积 |x|·|w| ≥ 5e-32，远离 float32 最小正规数 1.18e-38。
- 种子 random.Random(f"e05/{name}")：str 种子的确定性有文档保证。

用例族（设计 §7.2；F32 / BF16 无尾块，族 A 跳过；族八非法形状不落
期望文件）：
- 族一 f{fmt}_read_n{n}_r{rows}：n ∈ {31,32,33,63,64} × rows ∈ {1,2}
  共 10 条，n ∈ {31,32} × rows = 257 共 2 条 → 12 条/格式；
- 族二 {fmt}_poison_after（权重段 = 矩阵 + 256 字节 0xFF，参照只用矩阵
  部分）与 {fmt}_exact_len → 2 条/格式（族 B / C 的最小配置 n=32、
  rows=2 已定）；
- 族三 {fmt}_impulse_p{p}（n=32，p=0..31）、{fmt}_impulse2_p{p}（n=64，
  p ∈ {0,15,31,32,33,47,48,63}）、{fmt}_impulse_tail_p32（n=33，p=32），
  x 稀疏 x_nnz=1、x[p]=1.0 → 41 条/格式；
- 族四 {fmt}_sparse_multi：n=96、rows=2、x_nnz=8 → 1 条/格式；
- 族五 {fmt}_dense_small：n=100、rows=3（§7.2 允许 rows 1–4）→ 1 条/格式；
- 族六 {fmt}_dense_real：n=8192、rows=1，x 稠密 → 1 条/格式；
- 族九 {fmt}_cache_repeat：n=32、rows=2，供自测做缓存命中与重复提交
  → 1 条/格式。
每格式 12+2+41+1+1+1+1 = 59 条，两格式共 118 条。

E05.02 追加 Q8_0 + IQ4_NL（设计 §7.2 的族表，量化格式的块元素数 = 32）：
- 族一 {fmt}_read_n{n}_r{rows}：n ∈ {31,32,33,63,64} × rows ∈ {1,2} 共 10 条，
  n ∈ {31,32} × rows = 257 共 2 条 → 12 条/格式；
- 族二 {fmt}_tail_poison（族 A 尾块毒，n=31、rows=2）、{fmt}_poison_after（族 B
  矩阵后 256 字节 0xFF）、{fmt}_exact_len（族 C 恰好长度）→ 3 条/格式；
- 族三 {fmt}_impulse_p{p}（n=32，p=0..31）、{fmt}_impulse2_p{p}（n=64，
  p ∈ {0,15,31,32,33,47,48,63}）、{fmt}_impulse_tail_p32（n=33，p=32），
  x 稀疏 x_nnz=1、x[p]=1.0 → 41 条/格式；
- 族四 {fmt}_sparse_multi：n=96、rows=2、x_nnz=8 → 1 条/格式；
- 族五 {fmt}_dense_small：n=100、rows=3 → 1 条/格式；
- 族六 {fmt}_dense_real：Q8_0 n=8192、IQ4_NL n=2048、rows=1、x 稠密
  → 1 条/格式；
- 族七 {fmt}_scale_{zero,subnormal,negative,max}（只 Q8_0 的 d：0 / 次正规
  2^-24 / 负值 / 最大有限 65504）→ 4 条（只 Q8_0）；
- 族九 {fmt}_cache_repeat：n=32、rows=2 → 1 条/格式。
Q8_0 = 12+3+41+1+1+1+4+1 = 64 条，IQ4_NL = 12+3+41+1+1+1+1 = 60 条，
本卡共 124 条；连同 .01 的 118 条共 242 个期望文件。

E05.03 追加 Q4_K（设计 §7.2 的族表，块元素数 = 256、块字节 = 144）：
- 族一 q4_k_read_n{n}_r{rows}：n ∈ {255,256,257,511,512} × rows ∈ {1,2} 共 10 条，
  n ∈ {255,256} × rows = 257 共 2 条 → 12 条；
- 族二 q4_k_tail_poison（族 A 尾块毒，n=255：末块 scales 与 qs 填 0xFF、
  d/dmin 非零）、q4_k_poison_after（族 B 矩阵后毒）、q4_k_exact_len（族 C
  恰好长度），后两条 n=256、rows=2（与 .02 同族口径）→ 3 条；
- 族三 q4_k_impulse_p{p}（n=256，p=0..255）、q4_k_impulse2_p{p}（n=512，
  p ∈ {0,15,31,32,33,47,48,63}）、q4_k_impulse_tail_p256（n=257，p=256），
  x 稀疏 x_nnz=1、x[p]=1.0，nibble ∈ [1,15] → 265 条；
- 族四 q4_k_sparse_multi：n=96、rows=2、x_nnz=8 → 1 条；
- 族五 q4_k_dense_small：n=100、rows=3 → 1 条；
- 族六 q4_k_dense_real：n=2048、rows=1、x 稠密 → 1 条；
- 族七 q4_k_scale_*：d 与 dmin 交叉配对（设计 v2.3）：① d=0、dmin=2^-24；
  ② d=2^-24、dmin=-0.5；③ d=-0.5、dmin=65504；④ d=65504、dmin=0 → 4 条；
- 族九 q4_k_cache_repeat：n=32、rows=2 → 1 条。
Q4_K = 12+3+265+1+1+1+4+1 = 288 条；连同 .01 的 118 条与 .02 的 124 条共 530 个
期望文件。Q4_K 的容差按设计 §4.2 用 A_i = |d·sc·q| + |dmin·m|（float64 算、
f32_ceil；A 与 nnz 都从毒化后的最终矩阵字节算），其余格式仍是 tolerances()
的 |w| 口径。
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

U = 2.0**-24                          # float32 单位舍入（相对）
RTOL = 2.0 * U                        # 冻结 rtol = 2u（float32 恰好精确表示）
WEIGHT_LOW, WEIGHT_HIGH = 0.05, 1.5   # 权重幅值域（带随机符号）
X_LOW, X_HIGH = -2.0, 2.0             # x 取值域
X_GUARD = 1e-30                       # |x| 低于它重抽（非 0、非次正规）
POISON_BYTES = 256                    # 族二 B：权重段尾部 0xFF 的字节数

ELEM_BYTES = {"f32": 4, "bf16": 2}
KERNEL_NAME = {"f32": "gemv_f32", "bf16": "gemv_bf16", "q4_k": "gemv_q4_k",
               "q8_0": "gemv_q8_0", "iq4_nl": "gemv_iq4_nl"}

# 量化格式块几何（设计 §1.2）：Q8_0 = 32 元素 / 34 字节；IQ4_NL = 32 元素 / 18 字节；
# Q4_K = 256 元素 / 144 字节。QUANT_BLOCK_ELEMS 仅供 Q8_0 / IQ4_NL 的打包函数用。
QUANT_BLOCK_ELEMS = 32
QUANT_BLOCK_ELEMS_BY_FMT = {"q8_0": 32, "iq4_nl": 32, "q4_k": 256}
QUANT_BLOCK_BYTES = {"q8_0": 34, "iq4_nl": 18, "q4_k": 144}
# 量化格式的 fp16 标度 d 的幅值域（|w| = |d|·|量化值| 落在 O(1)）。
SCALE_LOW, SCALE_HIGH = 0.005, 0.02
# 族七的四个 fp16 标度（设计 §4.2 R13）：0 / 次正规 2^-24 / 负值 / 最大有限 65504。
SCALE_CASES = (
    ("zero", 0.0),
    ("subnormal", 2.0**-24),
    ("negative", -0.5),
    ("max", 65504.0),
)


def f32(v: float) -> float:
    return struct.unpack("<f", struct.pack("<f", float(v)))[0]


def hex_f32(v: float) -> str:
    return f32(v).hex()


def hex_f64(v: float) -> str:
    return float(v).hex()


def f32_ceil(v: float) -> float:
    """不小于 v 的最小 float32 值（先 f32 往返，向下则向 +∞ 走一步）。"""
    rounded = f32(v)
    if rounded < v:
        rounded = math.nextafter(rounded, math.inf)
    return rounded


def random_values(rng: random.Random, count: int, low: float, high: float) -> list[float]:
    return [f32(rng.uniform(low, high)) for _ in range(count)]


def random_x(rng: random.Random, count: int) -> list[float]:
    """稠密 x：[-2, 2] 的 float32 值；|x| < 1e-30 重抽。"""
    values: list[float] = []
    while len(values) < count:
        v = f32(rng.uniform(X_LOW, X_HIGH))
        if abs(v) < X_GUARD:
            continue
        values.append(v)
    return values


def random_weights(rng: random.Random, count: int) -> list[float]:
    """权重：幅值 [0.05, 1.5] 的 float32 值带随机符号（乘符号后仍 f32 精确）。"""
    values = random_values(rng, count, WEIGHT_LOW, WEIGHT_HIGH)
    return [v if rng.random() < 0.5 else -v for v in values]


def stride_bytes(fmt: str, n: int) -> int:
    """权重段的行步长（字节）：F32 / BF16 = n·元素字节；量化格式 = ceil(n/块元素)·块字节。"""
    if fmt in ELEM_BYTES:
        return ELEM_BYTES[fmt] * n
    elems = QUANT_BLOCK_ELEMS_BY_FMT[fmt]
    return ((n + elems - 1) // elems) * QUANT_BLOCK_BYTES[fmt]


def pack_weights(fmt: str, values: list[float]) -> bytes:
    if fmt == "f32":
        return b"".join(struct.pack("<f", v) for v in values)
    return b"".join(struct.pack("<e", v) for v in values)


def dequant_rows(fmt: str, data: bytes, n: int, rows: int) -> list[list[float]]:
    """读回矩阵部分字节：F32 直接 unpack，其余走仓库解码器（= GPU 读到的值）。"""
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


def tolerances(x: list[float], w_rows: list[list[float]]) -> tuple[float, float]:
    """设计 §4.2 的冻结容差：atol = f32_ceil(4u·(nnz+1)·S_A)，rtol = 2u。

    S_r = Σ_i |x_i|·A_{r,i}（A = 反量化后权重绝对值，float64 算）；
    S_A = max_r S_r；nnz = max_r #{i : x_i ≠ 0 且 w_{r,i} ≠ 0}。
    """
    s_a = 0.0
    nnz = 0
    for row in w_rows:
        s_r = 0.0
        row_nnz = 0
        for xi, wi in zip(x, row):
            s_r += abs(xi) * abs(wi)
            if xi != 0.0 and wi != 0.0:
                row_nnz += 1
        s_a = max(s_a, s_r)
        nnz = max(nnz, row_nnz)
    atol = f32_ceil(4.0 * U * (nnz + 1) * s_a)
    return atol, RTOL


def tolerances_q4_k(x: list[float], matrix: bytes, n: int, rows: int) -> tuple[float, float]:
    """Q4_K 的冻结容差（设计 §4.2）：atol = f32_ceil(4u·(nnz+1)·S_A)，rtol = 2u。

    Q4_K 的 A_{r,i} = |d·sc·q| + |dmin·m|（反量化各项绝对值之和，float64 算）；
    S_A = max_r Σ_i |x_i|·A_{r,i}；nnz = max_r #{i : x_i ≠ 0 且 w ≠ 0}（w 是反量化
    后的值）。A 与 nnz 都从毒化后的最终矩阵字节算：|d·sc·q| 用 dmin 置 0 的块解码
    读回、|dmin·m| 用 d 置 0 的块解码读回，全部走仓库解码器，不手写解包。
    """
    blocks = (n + 255) // 256
    stride = blocks * 144
    s_a = 0.0
    nnz = 0
    for r in range(rows):
        row = matrix[r * stride:(r + 1) * stride]
        w_row = dequant_rows("q4_k", row, n, 1)[0]
        a_row: list[float] = []
        for b in range(blocks):
            blk = row[b * 144:(b + 1) * 144]
            d_part = dequantize_q4_k_block(blk[:2] + b"\x00\x00" + blk[4:])
            m_part = dequantize_q4_k_block(b"\x00\x00" + blk[2:])
            count = min(256, n - b * 256)
            for i in range(count):
                a_row.append(abs(d_part[i]) + abs(m_part[i]))
        s_r = 0.0
        row_nnz = 0
        for xi, wi, ai in zip(x, w_row, a_row):
            s_r += abs(xi) * ai
            if xi != 0.0 and wi != 0.0:
                row_nnz += 1
        s_a = max(s_a, s_r)
        nnz = max(nnz, row_nnz)
    atol = f32_ceil(4.0 * U * (nnz + 1) * s_a)
    return atol, RTOL


def make_case(fmt: str, name: str, n: int, rows: int, x: list[float],
              weight_values: list[float], extra_weight_bytes: bytes = b"",
              with_read: bool = False) -> dict:
    """装配一个用例：打包权重 → 读回 → matmul 参照 → 容差。"""
    matrix = pack_weights(fmt, weight_values)
    blob = matrix + extra_weight_bytes
    w_rows = dequant_rows(fmt, matrix, n, rows)
    y = matmul([list(x)], w_rows)[0]
    atol, rtol = tolerances(x, w_rows)
    case = {
        "name": name,
        "kernel": KERNEL_NAME[fmt],
        "n": n,
        "rows": rows,
        "x": list(x),
        "x_nnz": sum(1 for v in x if v != 0.0),
        "weights": blob,
        "expected": list(y),
        "atol": atol,
        "rtol": rtol,
        "weight_bytes": len(blob),
    }
    if with_read:
        # GPU 只应读矩阵部分；毒化用例的 0xFF 尾巴不计入 weightBytesRead。
        case["weight_bytes_read"] = len(matrix)
    return case


def write_case(case: dict) -> None:
    lines = [
        f"kernel {case['kernel']}",
        f"n {case['n']}",
        f"rows {case['rows']}",
        f"weight_bytes {case['weight_bytes']}",
    ]
    if "weight_bytes_read" in case:
        lines.append(f"weight_bytes_read {case['weight_bytes_read']}")
    if case["x_nnz"] > 0:
        lines.append(f"x_nnz {case['x_nnz']}")
    lines.append(f"atol {hex_f32(case['atol'])}")
    lines.append(f"rtol {hex_f32(case['rtol'])}")
    lines.append("input x")
    if case["x_nnz"] > 0:
        for index, value in enumerate(case["x"]):
            if value != 0.0:
                lines.append(f"{index} {hex_f64(value)}")
    else:
        for value in case["x"]:
            lines.append(hex_f64(value))
    lines.append("weights")
    blob = case["weights"].hex()
    for i in range(0, len(blob), 64):
        lines.append(blob[i:i + 64])
    lines.append("expected")
    for value in case["expected"]:
        lines.append(hex_f64(value))
    (EXPECTED_DIR / f"{case['name']}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---- 量化格式（Q8_0 / IQ4_NL）的输入构造（E05.02） ----


def random_scale(rng: random.Random) -> float:
    """量化格式的 fp16 标度 d：幅值 [SCALE_LOW, SCALE_HIGH]，随机符号（非零）。"""
    value = f32(rng.uniform(SCALE_LOW, SCALE_HIGH))
    return value if rng.random() < 0.5 else -value


def pack_q8_0_blocks(rng: random.Random, block_count: int, scale: float | None = None,
                     quant_range: tuple[int, int] = (-127, 127)) -> bytes:
    """Q8_0 块字节流：每块 34 字节 = fp16 标度 d（[0:2]）+ 32 个有符号 int8。"""
    out = bytearray()
    for _ in range(block_count):
        d = random_scale(rng) if scale is None else scale
        out += struct.pack("<e", d)
        for _ in range(QUANT_BLOCK_ELEMS):
            out.append(rng.randint(quant_range[0], quant_range[1]) & 0xFF)
    return bytes(out)


def pack_iq4_nl_blocks(rng: random.Random, block_count: int, scale: float | None = None,
                       nibble_range: tuple[int, int] = (0, 15)) -> bytes:
    """IQ4_NL 块字节流：每块 18 字节 = fp16 标度 d（[0:2]）+ 16 字节。

    每个字节装两个 nibble：低半给块内前 16 个元素、高半给后 16 个元素
    （设计 §6.3.4）。
    """
    out = bytearray()
    for _ in range(block_count):
        d = random_scale(rng) if scale is None else scale
        out += struct.pack("<e", d)
        for _ in range(QUANT_BLOCK_ELEMS // 2):
            low = rng.randint(nibble_range[0], nibble_range[1])
            high = rng.randint(nibble_range[0], nibble_range[1])
            out.append((high << 4) | low)
    return bytes(out)


def pack_q4_k_blocks(rng: random.Random, block_count: int, d: float | None = None,
                     dmin: float | None = None,
                     nibble_range: tuple[int, int] = (0, 15)) -> bytes:
    """Q4_K 块字节流：每块 144 字节（E-gemv.md §1.2 / llama.cpp q4_K 布局）。

    布局：d（fp16, [0:2]）、dmin（fp16, [2:4]）、scales（12 字节, [4:16]）、qs（128 字节,
    [16:144]）。元素 e 的量化值 q ∈ [0,15]，反量化 w = d·sc[q%4?] − dmin·ms[...]：仓库
    解码器是唯一权威，本函数只保证「字节流 ↔ 解码器」一致，不做自己的语义解释。

    scales 的 12 字节来自 8 个 6 位 sc 与 8 个 6 位 ms 的位拼接（j = 0..3）：
        block[4+j]  = sc[j]   的低 6 位 | sc[j+4] 的高 2 位（<<6）
        block[8+j]  = ms[j]   的低 6 位 | ms[j+4] 的高 2 位（<<6）
        block[12+j] = sc[j+4] 的低 4 位 | ms[j+4] 的低 4 位（<<4）

    qs 的 128 字节装 256 个 nibble：组 g = 0..3、组内 k = 0..31 每字节装元素
    64g+k（低半）与 64g+32+k（高半），字节下标 16+g·32+k，值 = (high<<4)|low。
    """
    out = bytearray()
    for _ in range(block_count):
        dv = random_scale(rng) if d is None else d
        mn = random_scale(rng) if dmin is None else dmin
        out += struct.pack("<ee", dv, mn)
        sc = [rng.randint(0, 63) for _ in range(8)]
        ms = [rng.randint(0, 63) for _ in range(8)]
        # scales 12 字节按块内偏移 4..15 自然序写（与 docstring 的三段公式、
        # 解码器 _unpack_scales 及 llama.cpp get_scale_min_k4 的读取顺序一致；
        # 不能按 j 逐轮 append 三字节，那会把三段交错打乱）。
        sb = bytearray(12)
        for j in range(4):
            sb[j] = (sc[j] & 0x3F) | ((sc[j + 4] >> 4) << 6)
            sb[4 + j] = (ms[j] & 0x3F) | ((ms[j + 4] >> 4) << 6)
            sb[8 + j] = (sc[j + 4] & 0x0F) | ((ms[j + 4] & 0x0F) << 4)
        out += sb
        for g in range(4):
            for k in range(32):
                low = rng.randint(nibble_range[0], nibble_range[1])   # 元素 64g+k
                high = rng.randint(nibble_range[0], nibble_range[1])  # 元素 64g+32+k
                out.append((high << 4) | low)
    return bytes(out)


def quant_matrix(fmt: str, rng: random.Random, n: int, rows: int, scale: float | None = None,
                 dmin: float | None = None,
                 quant_range: tuple[int, int] = (-127, 127),
                 nibble_range: tuple[int, int] = (0, 15)) -> bytes:
    """量化格式的矩阵字节（rows 行 × stride 字节，连续存放）。"""
    blocks_per_row = (n + QUANT_BLOCK_ELEMS_BY_FMT[fmt] - 1) // QUANT_BLOCK_ELEMS_BY_FMT[fmt]
    block_count = blocks_per_row * rows
    if fmt == "q8_0":
        return pack_q8_0_blocks(rng, block_count, scale, quant_range)
    if fmt == "q4_k":
        return pack_q4_k_blocks(rng, block_count, scale, dmin, nibble_range)
    return pack_iq4_nl_blocks(rng, block_count, scale, nibble_range)


def poison_tail(fmt: str, matrix: bytes, n: int, rows: int) -> bytes:
    """族二 A：把每行最后一个块里下标 ≥ n 的元素的量化值毒化（设计 §7.2）。

    Q8_0：每个元素独占 1 字节 → 该字节填 0xFF。
    IQ4_NL：一个字节装两个 nibble（块内 0–15 用低半、16–31 用高半）→ 只把属于
    无效元素的那一半填 0xF，同字节的另一半保留原值（否则会连带改到有效元素）。
    Q4_K（E05.03）：末块 byte[4:144] 整体填 0xFF（140 字节，scales + qs 一并毒化，
    设计 §7.2 族 A「qs 与 scales 填 0xFF 且 d、dmin 非零」）；块头的 d、dmin
    （byte[0:4]）不动，保证解码不产生 NaN/Inf。
    """
    if fmt == "q4_k":
        blocks = (n + 255) // 256
        stride = blocks * 144
        data = bytearray(matrix)
        for r in range(rows):
            base = r * stride + (blocks - 1) * 144
            data[base + 4:base + 144] = b"\xff" * 140
        return bytes(data)
    block_bytes = QUANT_BLOCK_BYTES[fmt]
    blocks = (n + QUANT_BLOCK_ELEMS - 1) // QUANT_BLOCK_ELEMS
    stride = blocks * block_bytes
    valid = n - (blocks - 1) * QUANT_BLOCK_ELEMS  # 末块里的有效元素数
    data = bytearray(matrix)
    for r in range(rows):
        base = r * stride + (blocks - 1) * block_bytes
        for j in range(valid, QUANT_BLOCK_ELEMS):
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


def make_quant_case(fmt: str, name: str, n: int, rows: int, x: list[float], matrix: bytes,
                     extra_weight_bytes: bytes = b"", with_read: bool = False) -> dict:
    """量化格式用例：矩阵字节 → 仓库解码器读回 → matmul 参照 → 冻结容差。"""
    blob = matrix + extra_weight_bytes
    w_rows = dequant_rows(fmt, matrix, n, rows)
    y = matmul([list(x)], w_rows)[0]
    if fmt == "q4_k":
        atol, rtol = tolerances_q4_k(x, matrix, n, rows)
    else:
        atol, rtol = tolerances(x, w_rows)
    case = {
        "name": name,
        "kernel": KERNEL_NAME[fmt],
        "n": n,
        "rows": rows,
        "x": list(x),
        "x_nnz": sum(1 for v in x if v != 0.0),
        "weights": blob,
        "expected": list(y),
        "atol": atol,
        "rtol": rtol,
        "weight_bytes": len(blob),
    }
    if with_read:
        # GPU 只应读矩阵部分；毒化用例的 0xFF 尾巴不计入 weightBytesRead。
        case["weight_bytes_read"] = len(matrix)
    return case


def family_read_quant(fmt: str) -> list[dict]:
    """族一 读取量：n ∈ {31,32,33,63,64} × rows ∈ {1,2} + rows=257 的两条。"""
    cases: list[dict] = []
    for n in (31, 32, 33, 63, 64):
        for rows in (1, 2):
            name = f"{fmt}_read_n{n}_r{rows}"
            rng = random.Random(f"e05/{name}")
            x = random_x(rng, n)
            matrix = quant_matrix(fmt, rng, n, rows)
            cases.append(make_quant_case(fmt, name, n, rows, x, matrix, with_read=True))
    for n in (31, 32):
        name = f"{fmt}_read_n{n}_r257"
        rng = random.Random(f"e05/{name}")
        x = random_x(rng, n)
        matrix = quant_matrix(fmt, rng, n, 257)
        cases.append(make_quant_case(fmt, name, n, 257, x, matrix, with_read=True))
    return cases


def family_poison_quant(fmt: str) -> list[dict]:
    """族二 越界：族 A 尾块毒 / 族 B 矩阵后毒 / 族 C 恰好长度。"""
    cases: list[dict] = []
    # 族 A：n=31 → 末块里有 1 个下标 ≥ n 的元素（元素 31）。
    n, rows = 31, 2
    name = f"{fmt}_tail_poison"
    rng = random.Random(f"e05/{name}")
    x = random_x(rng, n)
    matrix = quant_matrix(fmt, rng, n, rows, quant_range=(1, 127), nibble_range=(0, 14))
    matrix = poison_tail(fmt, matrix, n, rows)
    cases.append(make_quant_case(fmt, name, n, rows, x, matrix, with_read=True))
    # 族 B：权重段 = rows×stride 矩阵 + 256 字节 0xFF。
    n, rows = 32, 2
    name = f"{fmt}_poison_after"
    rng = random.Random(f"e05/{name}")
    x = random_x(rng, n)
    matrix = quant_matrix(fmt, rng, n, rows)
    cases.append(make_quant_case(fmt, name, n, rows, x, matrix,
                                 extra_weight_bytes=b"\xff" * POISON_BYTES, with_read=True))
    # 族 C：缓冲长度恰为 rows×stride。
    name = f"{fmt}_exact_len"
    rng = random.Random(f"e05/{name}")
    x = random_x(rng, n)
    matrix = quant_matrix(fmt, rng, n, rows)
    cases.append(make_quant_case(fmt, name, n, rows, x, matrix, with_read=True))
    return cases


def family_impulse_quant(fmt: str) -> list[dict]:
    """族三：单点冲激，x 稀疏 x_nnz=1、x[p]=1.0（float32 精确）。"""
    cases: list[dict] = []

    def impulse(name: str, n: int, p: int) -> None:
        rows = 2
        rng = random.Random(f"e05/{name}")
        x = [0.0] * n
        x[p] = 1.0
        # 量化值非 0 → 反量化后的权重非 0，保证 nnz = 1（设计 §4.2 的容差口径）。
        matrix = quant_matrix(fmt, rng, n, rows, quant_range=(1, 127), nibble_range=(0, 15))
        cases.append(make_quant_case(fmt, name, n, rows, x, matrix))

    for p in range(32):
        impulse(f"{fmt}_impulse_p{p}", 32, p)
    for p in (0, 15, 31, 32, 33, 47, 48, 63):
        impulse(f"{fmt}_impulse2_p{p}", 64, p)
    impulse(f"{fmt}_impulse_tail_p32", 33, 32)
    return cases


def family_sparse_multi_quant(fmt: str) -> list[dict]:
    name = f"{fmt}_sparse_multi"
    n, rows = 96, 2
    rng = random.Random(f"e05/{name}")
    x = [0.0] * n
    for i, v in zip((0, 1, 30, 31, 32, 63, 64, 95), random_x(rng, 8)):
        x[i] = v
    matrix = quant_matrix(fmt, rng, n, rows)
    return [make_quant_case(fmt, name, n, rows, x, matrix)]


def family_dense_small_quant(fmt: str) -> list[dict]:
    name = f"{fmt}_dense_small"
    n, rows = 100, 3
    rng = random.Random(f"e05/{name}")
    x = random_x(rng, n)
    matrix = quant_matrix(fmt, rng, n, rows)
    return [make_quant_case(fmt, name, n, rows, x, matrix)]


def family_dense_real_quant(fmt: str) -> list[dict]:
    """族六：n 取该格式在主模型里的最大行长（Q8_0 = 8192、IQ4_NL 合成 = 2048、Q4_K = 2048）。"""
    name = f"{fmt}_dense_real"
    n = 8192 if fmt == "q8_0" else 2048
    rows = 1
    rng = random.Random(f"e05/{name}")
    x = random_x(rng, n)
    matrix = quant_matrix(fmt, rng, n, rows)
    return [make_quant_case(fmt, name, n, rows, x, matrix)]


def family_scale_q8_0() -> list[dict]:
    """族七（只 Q8_0）：d = 0 / 次正规 2^-24 / 负值 / 最大有限 65504。"""
    cases: list[dict] = []
    n, rows = 32, 2
    for label, scale in SCALE_CASES:
        name = f"q8_0_scale_{label}"
        rng = random.Random(f"e05/{name}")
        x = random_x(rng, n)
        matrix = quant_matrix("q8_0", rng, n, rows, scale=scale, quant_range=(1, 127))
        cases.append(make_quant_case("q8_0", name, n, rows, x, matrix))
    return cases


def family_cache_repeat_quant(fmt: str) -> list[dict]:
    name = f"{fmt}_cache_repeat"
    n, rows = 32, 2
    rng = random.Random(f"e05/{name}")
    x = random_x(rng, n)
    matrix = quant_matrix(fmt, rng, n, rows)
    return [make_quant_case(fmt, name, n, rows, x, matrix)]


def family_read_q4_k() -> list[dict]:
    """族一（Q4_K）：n ∈ {255,256,257,511,512} × rows ∈ {1,2} + rows=257 的两条。"""
    cases: list[dict] = []
    for n in (255, 256, 257, 511, 512):
        for rows in (1, 2):
            name = f"q4_k_read_n{n}_r{rows}"
            rng = random.Random(f"e05/{name}")
            x = random_x(rng, n)
            matrix = quant_matrix("q4_k", rng, n, rows)
            cases.append(make_quant_case("q4_k", name, n, rows, x, matrix, with_read=True))
    for n in (255, 256):
        name = f"q4_k_read_n{n}_r257"
        rng = random.Random(f"e05/{name}")
        x = random_x(rng, n)
        matrix = quant_matrix("q4_k", rng, n, 257)
        cases.append(make_quant_case("q4_k", name, n, 257, x, matrix, with_read=True))
    return cases


def family_poison_q4_k() -> list[dict]:
    """族二（Q4_K）：族 A 尾块毒 / 族 B 矩阵后毒 / 族 C 恰好长度。"""
    cases: list[dict] = []
    # 族 A：n=255 → 末块里有 1 个下标 ≥ n 的元素；0xFF 覆盖 byte[4:144]，d/dmin 不动。
    n, rows = 255, 2
    name = "q4_k_tail_poison"
    rng = random.Random(f"e05/{name}")
    x = random_x(rng, n)
    matrix = quant_matrix("q4_k", rng, n, rows)
    matrix = poison_tail("q4_k", matrix, n, rows)
    cases.append(make_quant_case("q4_k", name, n, rows, x, matrix, with_read=True))
    # 族 B：权重段 = rows×stride 矩阵 + 256 字节 0xFF。
    n, rows = 256, 2
    name = "q4_k_poison_after"
    rng = random.Random(f"e05/{name}")
    x = random_x(rng, n)
    matrix = quant_matrix("q4_k", rng, n, rows)
    cases.append(make_quant_case("q4_k", name, n, rows, x, matrix,
                                 extra_weight_bytes=b"\xff" * POISON_BYTES, with_read=True))
    # 族 C：缓冲长度恰为 rows×stride。
    name = "q4_k_exact_len"
    rng = random.Random(f"e05/{name}")
    x = random_x(rng, n)
    matrix = quant_matrix("q4_k", rng, n, rows)
    cases.append(make_quant_case("q4_k", name, n, rows, x, matrix, with_read=True))
    return cases


def family_impulse_q4_k() -> list[dict]:
    """族三（Q4_K）：单点冲激，x 稀疏 x_nnz=1、x[p]=1.0（float32 精确）。"""
    cases: list[dict] = []

    def impulse(name: str, n: int, p: int) -> None:
        rows = 2
        rng = random.Random(f"e05/{name}")
        x = [0.0] * n
        x[p] = 1.0
        # 量化值非 0 → 反量化后的权重非 0，保证 nnz = 1（设计 §4.2 的容差口径）。
        matrix = quant_matrix("q4_k", rng, n, rows, nibble_range=(1, 15))
        cases.append(make_quant_case("q4_k", name, n, rows, x, matrix))

    for p in range(256):
        impulse(f"q4_k_impulse_p{p}", 256, p)
    for p in (0, 15, 31, 32, 33, 47, 48, 63):
        impulse(f"q4_k_impulse2_p{p}", 512, p)
    impulse("q4_k_impulse_tail_p256", 257, 256)
    return cases


def family_scale_q4_k() -> list[dict]:
    """族七（Q4_K）：d 与 dmin 交叉配对（设计 v2.3）。"""
    cases: list[dict] = []
    n, rows = 256, 2
    pairs = (
        ("d_zero_dmin_subnormal", 0.0, 2.0 ** -24),
        ("d_subnormal_dmin_negative", 2.0 ** -24, -0.5),
        ("d_negative_dmin_max", -0.5, 65504.0),
        ("d_max_dmin_zero", 65504.0, 0.0),
    )
    for label, scale, dmin in pairs:
        name = f"q4_k_scale_{label}"
        rng = random.Random(f"e05/{name}")
        x = random_x(rng, n)
        matrix = quant_matrix("q4_k", rng, n, rows, scale=scale, dmin=dmin,
                              nibble_range=(1, 15))
        cases.append(make_quant_case("q4_k", name, n, rows, x, matrix))
    return cases


def family_read(fmt: str) -> list[dict]:
    cases: list[dict] = []
    for n in (31, 32, 33, 63, 64):
        for rows in (1, 2):
            name = f"{fmt}_read_n{n}_r{rows}"
            rng = random.Random(f"e05/{name}")
            x = random_x(rng, n)
            wv = random_weights(rng, n * rows)
            cases.append(make_case(fmt, name, n, rows, x, wv, with_read=True))
    for n in (31, 32):
        name = f"{fmt}_read_n{n}_r257"
        rng = random.Random(f"e05/{name}")
        x = random_x(rng, n)
        wv = random_weights(rng, n * 257)
        cases.append(make_case(fmt, name, n, 257, x, wv, with_read=True))
    return cases


def family_poison(fmt: str) -> list[dict]:
    """族二 B / C（族 A 无尾块，F32 / BF16 跳过）。"""
    cases: list[dict] = []
    n, rows = 32, 2
    name = f"{fmt}_poison_after"
    rng = random.Random(f"e05/{name}")
    x = random_x(rng, n)
    wv = random_weights(rng, n * rows)
    cases.append(make_case(fmt, name, n, rows, x, wv,
                           extra_weight_bytes=b"\xff" * POISON_BYTES, with_read=True))
    name = f"{fmt}_exact_len"
    rng = random.Random(f"e05/{name}")
    x = random_x(rng, n)
    wv = random_weights(rng, n * rows)
    cases.append(make_case(fmt, name, n, rows, x, wv, with_read=True))
    return cases


def family_impulse(fmt: str) -> list[dict]:
    """族三：单点冲激，x 稀疏 x_nnz=1、x[p]=1.0（float32 精确）。"""
    cases: list[dict] = []

    def impulse(name: str, n: int, p: int) -> None:
        rows = 2
        rng = random.Random(f"e05/{name}")
        x = [0.0] * n
        x[p] = 1.0
        wv = random_weights(rng, n * rows)  # 权重全非 0，保证 nnz = 1
        cases.append(make_case(fmt, name, n, rows, x, wv))

    for p in range(32):
        impulse(f"{fmt}_impulse_p{p}", 32, p)
    for p in (0, 15, 31, 32, 33, 47, 48, 63):
        impulse(f"{fmt}_impulse2_p{p}", 64, p)
    impulse(f"{fmt}_impulse_tail_p32", 33, 32)
    return cases


def family_sparse_multi(fmt: str) -> list[dict]:
    name = f"{fmt}_sparse_multi"
    n, rows = 96, 2
    rng = random.Random(f"e05/{name}")
    x = [0.0] * n
    for i, v in zip((0, 1, 30, 31, 32, 63, 64, 95), random_x(rng, 8)):
        x[i] = v
    wv = random_weights(rng, n * rows)
    return [make_case(fmt, name, n, rows, x, wv)]


def family_dense_small(fmt: str) -> list[dict]:
    name = f"{fmt}_dense_small"
    n, rows = 100, 3
    rng = random.Random(f"e05/{name}")
    x = random_x(rng, n)
    wv = random_weights(rng, n * rows)
    return [make_case(fmt, name, n, rows, x, wv)]


def family_dense_real(fmt: str) -> list[dict]:
    name = f"{fmt}_dense_real"
    n, rows = 8192, 1
    rng = random.Random(f"e05/{name}")
    x = random_x(rng, n)
    wv = random_weights(rng, n * rows)
    return [make_case(fmt, name, n, rows, x, wv)]


def family_cache_repeat(fmt: str) -> list[dict]:
    name = f"{fmt}_cache_repeat"
    n, rows = 32, 2
    rng = random.Random(f"e05/{name}")
    x = random_x(rng, n)
    wv = random_weights(rng, n * rows)
    return [make_case(fmt, name, n, rows, x, wv)]


def build_all() -> list[str]:
    cases: list[dict] = []
    for fmt in ("f32", "bf16"):
        cases += family_read(fmt)
        cases += family_poison(fmt)
        cases += family_impulse(fmt)
        cases += family_sparse_multi(fmt)
        cases += family_dense_small(fmt)
        cases += family_dense_real(fmt)
        cases += family_cache_repeat(fmt)
    for fmt in ("q8_0", "iq4_nl"):
        cases += family_read_quant(fmt)
        cases += family_poison_quant(fmt)
        cases += family_impulse_quant(fmt)
        cases += family_sparse_multi_quant(fmt)
        cases += family_dense_small_quant(fmt)
        cases += family_dense_real_quant(fmt)
        cases += family_cache_repeat_quant(fmt)
    cases += family_scale_q8_0()  # 族七（只 Q8_0 的 d）
    # Q4_K（E05.03）：族一到族七全做，n 按 256 元素块对齐。
    cases += family_read_q4_k()
    cases += family_poison_q4_k()
    cases += family_impulse_q4_k()
    cases += family_sparse_multi_quant("q4_k")
    cases += family_dense_small_quant("q4_k")
    cases += family_dense_real_quant("q4_k")
    cases += family_cache_repeat_quant("q4_k")
    cases += family_scale_q4_k()
    names = [case["name"] for case in cases]
    # .01 的 118 条 + .02 的 124 条（Q8_0 64 + IQ4_NL 60）+ .03 的 288 条（Q4_K）。
    if len(names) != 530 or len(set(names)) != len(names):
        raise SystemExit(
            f"用例条数或名字唯一性不对：{len(names)} 条 / {len(set(names))} 个唯一名")
    for case in cases:
        write_case(case)
    return names


def write_sums(names: list[str]) -> None:
    """写 SHA256SUMS：保留已有行，只追加新用例的行。"""
    sums_path = EXPECTED_DIR / SUMS_NAME
    existing: list[str] = []
    if sums_path.exists():
        existing = [line for line in sums_path.read_text(encoding="utf-8").splitlines()
                    if line.strip()]
    known = set()
    for line in existing:
        _, file_name = line.split(None, 1)
        known.add(file_name.strip())
    added: list[str] = []
    for name in sorted(names):
        file_name = f"{name}.txt"
        if file_name in known:
            continue
        digest = hashlib.sha256((EXPECTED_DIR / file_name).read_bytes()).hexdigest()
        added.append(f"{digest}  {file_name}")
    lines = existing + added
    sums_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def verify() -> int:
    """核 SHA256SUMS 与磁盘上的期望文件是否一致。"""
    sums_path = EXPECTED_DIR / SUMS_NAME
    if not sums_path.exists():
        print(f"missing {sums_path}")
        return 1
    bad = 0
    checked = 0
    for line in sums_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        digest, file_name = line.split(None, 1)
        file_name = file_name.strip()
        path = EXPECTED_DIR / file_name
        if not path.exists():
            print(f"MISSING {file_name}")
            bad += 1
            continue
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        checked += 1
        if actual != digest:
            print(f"MISMATCH {file_name}: expected {digest} got {actual}")
            bad += 1
    print(f"verified {checked} files, {bad} problem(s)")
    return 0 if bad == 0 else 1


def main(argv: list[str]) -> int:
    if "--verify" in argv:
        return verify()
    names = build_all()
    write_sums(names)
    print(f"generated {len(names)} expectation files in {EXPECTED_DIR}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
