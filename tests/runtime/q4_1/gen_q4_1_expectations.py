#!/usr/bin/env python3
"""F03-pre.Q4_1.gemm.01 的期望数据生成器（Q4_1 gemm + CPU 解码辅助）。

权威设计：``docs/engine/design/F-engine.md``（v2.1）§5.1（Q4_1 内核决策与
验收两句）、§1.4（CPU 解码辅助的落点与验收）。

口径（与 E06 生成器同型）：

- 参照只来自仓库解码器（``gguf.types.q4_1.dequantize_row_q4_1``）与
  ``gguf.scalar.matmul``（f64 顺序点积）。不手写反量化、不手写点积、不调用
  被测的 C++/MSL。输入 x 与权重 W 由本脚本独占构造并写进期望目录。
- 容差先分析后冻结（§5.1）：Python 参照全程 f64，GPU 侧全程 f32。
  误差来源三条：① 权重反量化（值 = nibble·d + m，f32 下两次舍入，相对
  ~2u，其中 u = 2^-24）；② 乘积舍入（~u）；③ 顺序累加（每步加法舍入
  ~u，nnz 步累计 ~nnz·u）。累加的部分和绝对值不超过
  ``S_A = max_{t,r} Σ_i |x_{t,i}|·|A_{r,i}|``，故绝对误差上界
  ``(nnz + 2)·u·S_A``；取 ``atol = f32_ceil(4u·(nnz+1)·S_A)``、
  ``rtol = 2u``（与 E06 §4.3.3 同式）。阈值先算出来写进文件，再测；不因失败
  而放宽。
- 期望文件里存的是 f64 参照值（十六进制浮点），C++ 侧解析成 float32 后比对，
  参照自身的 f64→f32 舍入（≤0.5u）落在同一容差内。
- 权重走独立的二进制文件（``<用例名>.bin``）：Q4_1 的大用例权重有 MB 级，
  十六进制内嵌会让期望目录翻倍，超出 ≤2 MB 的预算。

只用标准库 + 仓库模块（``gguf.types.q4_1``、``gguf.scalar.matmul``）；不 import numpy。

用法：

    python3 tests/runtime/q4_1/gen_q4_1_expectations.py            # 生成
    python3 tests/runtime/q4_1/gen_q4_1_expectations.py --verify   # 校验 SHA256
    python3 tests/runtime/q4_1/gen_q4_1_expectations.py --real-check <gguf> <outdir> [rows]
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
from gguf.types.q4_1 import (  # noqa: E402
    Q4_1_BLOCK_SIZE,
    Q4_1_BLOCK_ELEMS,
    dequantize_row_q4_1,
)

EXPECTED_DIR = THIS_DIR / "expected"
SUMS_NAME = "SHA256SUMS"

U = 2.0 ** -24          # float32 单位舍入（相对）
RTOL = 2.0 * U          # 冻结 rtol = 2u
X_LOW, X_HIGH = -2.0, 2.0
X_GUARD = 1.0e-30       # |x| 低于它重抽（非 0、非次正规）
SCALE_LOW, SCALE_HIGH = 0.005, 0.02   # 量化块 fp16 标度 d 的幅值域
MIN_LOW, MIN_HIGH = -0.05, 0.05       # 量化块 fp16 下限 m 的幅值域
BLOCK_ELEMS = Q4_1_BLOCK_ELEMS
BLOCK_BYTES = Q4_1_BLOCK_SIZE

# 数值用例的形状矩阵（n / rows / tokens）。覆盖 n ∈ {32, 64, 896, 2560}、
# rows ∈ {1, 2, 14, 896, 2560}、T ∈ {1, 2, 5, 16}；重量大的形状受期望目录
# ≤ 2 MB 的预算限制：(896, 2560) 与 (2560, 2560) 两个形状的权重分别是
# 1.43 MB / 4.10 MB，装不下两个，故此处取 (2560, 896)（小模型的 ffn_down 真实
# 形状：in = 2560、out = 896），(896, 2560)（ffn_gate/up 的真实形状）由真权重
# 对拍（--real-check）覆盖同样的解码路径。
CASES = [
    (32, 1, 1),
    (32, 2, 2),
    (32, 14, 5),
    (32, 896, 1),
    (32, 2560, 1),
    (64, 1, 1),
    (64, 2, 16),
    (64, 14, 2),
    (64, 896, 1),
    (64, 2560, 1),
    (896, 1, 1),
    (896, 2, 5),
    (896, 14, 16),
    (2560, 1, 1),
    (2560, 2, 2),
    (2560, 14, 5),
    (2560, 896, 1),
]

# CPU 解码辅助用例：合成块，n = 96（3 个块），覆盖 d=0、m 为负、nibble 极值。
DECANT_N = 96


def f32(v: float) -> float:
    """float32 往返。"""
    return struct.unpack("<f", struct.pack("<f", float(v)))[0]


def f32_ceil(v: float) -> float:
    """不小于 v 的最小 float32 值（先 f32 往返，向下则向 +∞ 走一步）。"""
    rounded = f32(v)
    if rounded < v:
        rounded = math.nextafter(rounded, math.inf)
    return rounded


def fp16(value: float) -> bytes:
    """float → 小端 fp16（IEEE-754 binary16）的 2 字节。"""
    return struct.pack("<e", float(value))


def random_x(rng: random.Random, count: int) -> list[float]:
    """稠密 x：[-2, 2] 的 float32 值；|x| < 1e-30 重抽（非 0、非次正规）。"""
    values: list[float] = []
    while len(values) < count:
        v = f32(rng.uniform(X_LOW, X_HIGH))
        if abs(v) < X_GUARD:
            continue
        values.append(v)
    return values


def make_weight_bytes(rng: random.Random, n: int, rows: int) -> bytes:
    """造 Q4_1 权重：每块 20 字节（fp16 d、fp16 m、16 字节 qs）。"""
    out = bytearray()
    blocks = n // BLOCK_ELEMS
    for _ in range(rows):
        for _ in range(blocks):
            d = rng.uniform(SCALE_LOW, SCALE_HIGH)
            m = rng.uniform(MIN_LOW, MIN_HIGH)
            out += fp16(d)
            out += fp16(m)
            out += bytes(rng.randrange(256) for _ in range(BLOCK_BYTES - 4))
    return bytes(out)


def dequant_rows(weights: bytes, n: int, rows: int) -> list[list[float]]:
    """把权重按行解码（用仓库解码器）。"""
    row_bytes = (n // BLOCK_ELEMS) * BLOCK_BYTES
    decoded: list[list[float]] = []
    for r in range(rows):
        raw = weights[r * row_bytes:(r + 1) * row_bytes]
        decoded.append(dequantize_row_q4_1(raw, n))
    return decoded


def tolerance_for(x_rows: list[list[float]], decoded: list[list[float]]) -> tuple[float, float]:
    """冻结容差：atol = f32_ceil(4u·(nnz+1)·S_A)，rtol = 2u。

    S_A = max_{t,r} Σ_i |x_{t,i}|·|A_{r,i}|（绝对值和的上界）；
    nnz = max_{t,r} #{i : x_{t,i}≠0 且 A_{r,i}≠0}（参与累加的非零项数）。
    """
    s_a = 0.0
    nnz = 0
    for x_row in x_rows:
        for a_row in decoded:
            total = 0.0
            count = 0
            for xv, av in zip(x_row, a_row):
                if xv != 0.0 and av != 0.0:
                    total += abs(xv) * abs(av)
                    count += 1
            if total > s_a:
                s_a = total
            if count > nnz:
                nnz = count
    atol = f32_ceil(4.0 * U * (nnz + 1) * s_a)
    return atol, RTOL


def dequant_tolerance(values: list[float]) -> tuple[float, float]:
    """CPU 解码辅助的容差：atol = f32_ceil(4u·S_A)，rtol = 4u。

    参照是 f64（Python），实现是 f32：单元素误差 ≤ 2u（两次舍入），相对误差
    ≤ 2u；用 4u 的相对容差 + 4u·S_A 的绝对容差覆盖。
    """
    s_a = max((abs(v) for v in values), default=0.0)
    return f32_ceil(4.0 * U * s_a), 4.0 * U


def write_case(directory: Path, name: str, n: int, rows: int, tokens: int, seed: int) -> int:
    """写一条数值用例（权重 / x / 期望各一个二进制文件 + 一份元数据文本）。

    期望值存成 f64 的原始字节（float64 little-endian），x 存成 f32 的原始
    字节：Q4_1 的大用例数据量在 MB 级，文本化会让期望目录超出 ≤2 MB 的预算。
    """
    rng = random.Random(seed)
    weights = make_weight_bytes(rng, n, rows)
    decoded = dequant_rows(weights, n, rows)
    x_rows = [random_x(rng, n) for _ in range(tokens)]
    reference = matmul(x_rows, decoded)  # f64 顺序点积，形状 [tokens][rows]
    atol, rtol = tolerance_for(x_rows, decoded)

    weight_name = f"{name}.w.bin"
    x_name = f"{name}.x.bin"
    y_name = f"{name}.y.bin"
    (directory / weight_name).write_bytes(weights)
    (directory / x_name).write_bytes(struct.pack("<%df" % (tokens * n),
                                                *[v for row in x_rows for v in row]))
    (directory / y_name).write_bytes(struct.pack("<%dd" % (tokens * rows),
                                                *[v for row in reference for v in row]))

    lines = [
        "kernel gemm_q4_1",
        "mode numeric",
        f"n {n}",
        f"rows {rows}",
        f"tokens {tokens}",
        f"weights_file {weight_name}",
        f"weight_bytes {len(weights)}",
        f"x_file {x_name}",
        f"x_bytes {tokens * n * 4}",
        f"y_file {y_name}",
        f"y_bytes {tokens * rows * 8}",
        f"weight_bytes_read {len(weights)}",
        f"atol {atol.hex()}",
        f"rtol {rtol.hex()}",
    ]
    (directory / f"{name}.txt").write_text("\n".join(lines) + "\n")
    return len(weights)


def write_dequant_case(directory: Path) -> int:
    """写 CPU 解码辅助用例（合成块，含 d=0 / m 为负 / nibble 极值）。"""
    n = DECANT_N
    blocks = n // BLOCK_ELEMS
    raw = bytearray()
    for b in range(blocks):
        if b == 0:
            d = 0.0          # 标度为 0：值恒等于 m
            m = 0.25
        elif b == 1:
            d = 0.5
            m = -0.125       # 负下限
        else:
            d = 0.0078125    # 2^-7：fp16 可精确表示
            m = 0.0
        raw += fp16(d)
        raw += fp16(m)
        if b == 2:
            raw += bytes([0xFF, 0x00, 0x0F, 0xF0, 0xA5, 0x5A, 0x3C, 0xC3,
                          0x11, 0xEE, 0x22, 0xDD, 0x33, 0xCC, 0x44, 0xBB])
        else:
            raw += bytes((i * 37 + b * 11) & 0xFF for i in range(BLOCK_BYTES - 4))
    raw = bytes(raw)
    name = f"dequant_synth_n{n}"
    (directory / f"{name}.w.bin").write_bytes(raw)
    decoded = dequantize_row_q4_1(raw, n)
    atol, rtol = dequant_tolerance(decoded)
    (directory / f"{name}.y.bin").write_bytes(struct.pack("<%dd" % n, *decoded))
    lines = [
        "kernel gemm_q4_1",
        "mode dequant",
        f"n {n}",
        f"weights_file {name}.w.bin",
        f"weight_bytes {len(raw)}",
        f"y_file {name}.y.bin",
        f"y_bytes {n * 8}",
        f"atol {atol.hex()}",
        f"rtol {rtol.hex()}",
    ]
    (directory / f"{name}.txt").write_text("\n".join(lines) + "\n")
    return len(raw)


def write_sums(directory: Path) -> None:
    """写 SHA256SUMS（覆盖目录里的每个文件，按名字排序）。"""
    entries = []
    for path in sorted(directory.iterdir()):
        if path.name == SUMS_NAME or not path.is_file():
            continue
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        entries.append(f"{digest}  {path.name}")
    (directory / SUMS_NAME).write_text("\n".join(entries) + "\n")


def verify_sums(directory: Path) -> int:
    """校验 SHA256SUMS。返回失败条数。"""
    sums_path = directory / SUMS_NAME
    if not sums_path.exists():
        print("missing SHA256SUMS", file=sys.stderr)
        return 1
    failures = 0
    checked = 0
    for line in sums_path.read_text().splitlines():
        if not line.strip():
            continue
        digest, _, name = line.partition("  ")
        path = directory / name
        if not path.exists():
            print(f"missing file: {name}", file=sys.stderr)
            failures += 1
            continue
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        checked += 1
        if actual != digest:
            print(f"checksum mismatch: {name}", file=sys.stderr)
            failures += 1
    print(f"verified={checked} failures={failures}")
    return failures


def real_check(model_path: str, out_dir: str, rows: int) -> int:
    """真权重对拍的数据准备：小模型 token_embd.weight 的前若干行。

    产出（给 C++ 自测的 argv[2] 目录）：
      weights.bin   —— rows 行 × 560 字节（n = 896）的 Q4_1 原始字节
      dequant.txt   —— rows×896 个十六进制浮点（Python 解码参照）
      x.bin         —— n 个 float32 的原始字节
      y.txt         —— rows 个十六进制浮点（Python matmul 参照）
      tolerance.txt —— atol / rtol
    """
    from gguf import view as gguf_view  # noqa: PLC0415

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    # 只关已打开的对象（评审意见 4）：视图没打开成功时不会拿未定义的变量去 close，
    # close 时的异常也不会盖掉真正的错误。GgufView 自带 __enter__/__exit__，用 with。
    with gguf_view._parse(Path(model_path)) as view:  # 仓库没有公开的单文件视图入口
        entry = view.tensor("token_embd.weight")
        n = int(entry.dims[0])
        n_vocab = int(entry.dims[1])
        alignment = int(view.kv_get("general.alignment", 32) or 32)
        base = (int(view.data_offset) + alignment - 1) // alignment * alignment
        row_bytes = int(entry.nbytes) // n_vocab
        if row_bytes * n_vocab != int(entry.nbytes):
            raise SystemExit("token_embd.weight 字节数除不尽行数")
        if rows > n_vocab:
            raise SystemExit("rows 超过词表行数")
        raw = bytearray()
        decoded_rows = []
        for r in range(rows):
            chunk = view.read_bytes(base + int(entry.offset) + r * row_bytes, row_bytes)
            raw += chunk
            decoded_rows.append(dequantize_row_q4_1(chunk, n))
        rng = random.Random(20261222)
        x_row = random_x(rng, n)
        reference = matmul([x_row], decoded_rows)[0]
        # 真权重对拍的容差是「端到端 sanity」的量级（atol 到 1e-3 量级，因为真实
        # 权重的 Σ|x|·|A| 远大于合成用例），不是精度验收判据——精度判据在合成用例
        # （容差 1e-6 量级）。见设计 §5.1。
        atol, rtol = tolerance_for([x_row], decoded_rows)

    (out / "weights.bin").write_bytes(bytes(raw))
    with (out / "dequant.txt").open("w") as stream:
        for row in decoded_rows:
            for value in row:
                stream.write(float(value).hex() + "\n")
    (out / "x.bin").write_bytes(struct.pack("<%df" % n, *x_row))
    with (out / "y.txt").open("w") as stream:
        for value in reference:
            stream.write(float(value).hex() + "\n")
    (out / "tolerance.txt").write_text(f"atol {atol.hex()}\nrtol {rtol.hex()}\n")
    print(f"real-check: rows={rows} n={n} row_bytes={row_bytes} "
          f"weights_bytes={len(raw)} atol={atol.hex()} rtol={rtol.hex()}")
    return 0


def main(argv: list[str]) -> int:
    if "--verify" in argv:
        return 1 if verify_sums(EXPECTED_DIR) else 0
    if "--real-check" in argv:
        index = argv.index("--real-check")
        model = argv[index + 1]
        out_dir = argv[index + 2]
        rows = int(argv[index + 3]) if len(argv) > index + 3 else 4
        return real_check(model, out_dir, rows)

    EXPECTED_DIR.mkdir(parents=True, exist_ok=True)
    for stale in EXPECTED_DIR.iterdir():
        if stale.is_file():
            stale.unlink()
    total = 0
    for index, (n, rows, tokens) in enumerate(CASES):
        name = f"q4_1_n{n}_r{rows}_t{tokens}"
        total += write_case(EXPECTED_DIR, name, n, rows, tokens, seed=1000 + index)
    total += write_dequant_case(EXPECTED_DIR)
    write_sums(EXPECTED_DIR)

    directory_bytes = sum(p.stat().st_size for p in EXPECTED_DIR.iterdir() if p.is_file())
    print(f"cases={len(CASES) + 1} weight_bytes={total} expected_dir_bytes={directory_bytes}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
