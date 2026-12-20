#!/usr/bin/env python3
"""E05 gemv 期望文件生成器：F32 + BF16（实现卡 E05.01）。

依据设计 docs/engine/design/E-gemv.md（v2）：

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
- 族五 {fmt}_dense_small：n=100、rows=3（§7.2 正文口径 rows 1–4 与
  §7.4 的 rows ≤ 2 矛盾，按正文取 3）→ 1 条/格式；
- 族六 {fmt}_dense_real：n=8192、rows=1，x 稠密 → 1 条/格式；
- 族九 {fmt}_cache_repeat：n=32、rows=2，供自测做缓存命中与重复提交
  → 1 条/格式。
每格式 12+2+41+1+1+1+1 = 59 条，两格式共 118 条。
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

EXPECTED_DIR = THIS_DIR / "expected"
SUMS_NAME = "SHA256SUMS"

U = 2.0**-24                          # float32 单位舍入（相对）
RTOL = 2.0 * U                        # 冻结 rtol = 2u（float32 恰好精确表示）
WEIGHT_LOW, WEIGHT_HIGH = 0.05, 1.5   # 权重幅值域（带随机符号）
X_LOW, X_HIGH = -2.0, 2.0             # x 取值域
X_GUARD = 1e-30                       # |x| 低于它重抽（非 0、非次正规）
POISON_BYTES = 256                    # 族二 B：权重段尾部 0xFF 的字节数

ELEM_BYTES = {"f32": 4, "bf16": 2}
KERNEL_NAME = {"f32": "gemv_f32", "bf16": "gemv_bf16"}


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
    return ELEM_BYTES[fmt] * n


def pack_weights(fmt: str, values: list[float]) -> bytes:
    if fmt == "f32":
        return b"".join(struct.pack("<f", v) for v in values)
    return b"".join(struct.pack("<e", v) for v in values)


def dequant_rows(fmt: str, data: bytes, n: int, rows: int) -> list[list[float]]:
    """读回矩阵部分字节：F32 直接 unpack，BF16 走仓库解码器（= GPU 读到的值）。"""
    stride = stride_bytes(fmt, n)
    out: list[list[float]] = []
    for r in range(rows):
        chunk = data[r * stride:(r + 1) * stride]
        if fmt == "f32":
            out.append(list(struct.unpack(f"<{n}f", chunk)))
        else:
            out.append(dequantize_row_bf16(chunk, n))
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
    names = [case["name"] for case in cases]
    if len(names) != 118 or len(set(names)) != len(names):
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
