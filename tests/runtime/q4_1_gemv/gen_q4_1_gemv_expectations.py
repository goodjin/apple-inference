#!/usr/bin/env python3
"""F03-pre.Q4_1.gemv.01 的期望数据生成器（Q4_1 gemv，T=1）。

权威设计：``docs/engine/design/F-engine.md``（v2.3）§5.1（Q4_1 内核决策与
验收两句：对 Python 参照落在冻结容差内；与 gemm_q4_1 T=1 逐位相同）、§11.1
（F03-pre.Q4_1.gemv.01 行）。

口径（与 F03-pre.Q4_1.gemm.01 的生成器同型）：

- 参照只来自仓库解码器（``gguf.types.q4_1.dequantize_row_q4_1``）与
  ``gguf.scalar.matmul``（f64 顺序点积）。不手写反量化、不手写点积、不调用
  被测的 C++/MSL。输入 x 与权重 W 由本脚本独占构造并写进期望目录。
- 容差先分析后冻结（§5.1）：Python 参照全程 f64，GPU 侧全程 f32。
  误差来源三条：① 权重反量化（值 = nibble·d + m，f32 下两次舍入，相对
  ~2u，其中 u = 2^-24）；② 乘积舍入（~u）；③ 顺序累加（每步加法舍入
  ~u，nnz 步累计 ~nnz·u）。累加的部分和绝对值不超过
  ``S_A = max_r Σ_i |x_i|·|A_{r,i}|``，故绝对误差上界
  ``(nnz + 2)·u·S_A``；取 ``atol = f32_ceil(4u·(nnz+1)·S_A)``、
  ``rtol = 2u``（与 F03-pre.Q4_1.gemm.01 同式）。阈值先算出来写进文件，再测；
  不因失败而放宽。典型单点相对误差在 1e-6~1e-5 量级，冻结的 atol 是严格
  误差界（随 S_A 与 nnz 增长），不是观测误差的估计。
- 期望文件里存的是 f64 参照值（原始 float64 little-endian），x 存 float32
  原始字节，权重走独立二进制文件 ``<用例名>.w.bin``；期望目录总大小 ≤ 1 MB
  （见 CASES 的说明）。
- 每个 ``.txt`` 头部有 ``#`` 注释行，写明容差推导式与用例口径；C++ 侧解析
  时跳过 ``#`` 行。

只用标准库 + 仓库模块（``gguf.types.q4_1``、``gguf.scalar.matmul``）；不 import numpy。

用法：

    python3 tests/runtime/q4_1_gemv/gen_q4_1_gemv_expectations.py            # 生成
    python3 tests/runtime/q4_1_gemv/gen_q4_1_gemv_expectations.py --verify   # 校验 SHA256/内容
    python3 tests/runtime/q4_1_gemv/gen_q4_1_gemv_expectations.py --real-check <gguf> <outdir> [rows] [tensor]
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

# 数值用例的形状矩阵（n / rows；gemv 固定 T=1）。覆盖 n ∈ {32, 64, 896, 2560}、
# rows ∈ {1, 2, 14, 896, 2560} 的 4×5 网格代表点：
#   - n=32 与 n=64 覆盖全部 5 个 rows 值（权重小，含 rows=2560）；
#   - n=896 覆盖 rows 1/2/14/896（(896,896) 权重 501,760 B，占预算的大头）；
#   - n=2560 覆盖 rows 1/2/14（(2560,896) 权重 1,433,600 B 单条就超过 1 MB
#     预算，不放进版本化期望目录；该形状的 ffn_down 真权重由 --real-check
#     对拍覆盖同样的解码路径）。
# 合计 17 条：5 + 5 + 4 + 3。期望目录总大小约 0.86 MB ≤ 1 MB。
CASES = [
    (32, 1),
    (32, 2),
    (32, 14),
    (32, 896),
    (32, 2560),
    (64, 1),
    (64, 2),
    (64, 14),
    (64, 896),
    (64, 2560),
    (896, 1),
    (896, 2),
    (896, 14),
    (896, 896),
    (2560, 1),
    (2560, 2),
    (2560, 14),
]

HEADER_NOTE = (
    "# Q4_1 gemv expectation (T=1). tolerance frozen before test: "
    "atol = f32_ceil(4u*(nnz+1)*S_A), rtol = 2u, u = 2^-24, "
    "S_A = max_r sum_i |x_i|*|A[r,i]|, nnz = max_r #{i: x_i!=0 and A[r,i]!=0}; "
    "see tests/runtime/q4_1_gemv/gen_q4_1_gemv_expectations.py"
)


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


def tolerance_for(x_row: list[float], decoded: list[list[float]]) -> tuple[float, float]:
    """冻结容差：atol = f32_ceil(4u·(nnz+1)·S_A)，rtol = 2u。

    S_A = max_r Σ_i |x_i|·|A_{r,i}|（绝对值和的上界）；
    nnz = max_r #{i : x_i≠0 且 A_{r,i}≠0}（参与累加的非零项数）。
    """
    s_a = 0.0
    nnz = 0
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


def write_case(directory: Path, name: str, n: int, rows: int, seed: int) -> int:
    """写一条数值用例（权重 / x / 期望各一个二进制文件 + 一份元数据文本）。"""
    rng = random.Random(seed)
    weights = make_weight_bytes(rng, n, rows)
    decoded = dequant_rows(weights, n, rows)
    x_row = random_x(rng, n)
    reference = matmul([x_row], decoded)[0]  # f64 顺序点积，形状 [rows]
    atol, rtol = tolerance_for(x_row, decoded)

    weight_name = f"{name}.w.bin"
    x_name = f"{name}.x.bin"
    y_name = f"{name}.y.bin"
    (directory / weight_name).write_bytes(weights)
    (directory / x_name).write_bytes(struct.pack("<%df" % n, *x_row))
    (directory / y_name).write_bytes(struct.pack("<%dd" % rows, *reference))

    lines = [
        HEADER_NOTE,
        "# gemv_q4_1, T=1, rows outputs; n must be a multiple of 32",
        "kernel gemv_q4_1",
        "mode numeric",
        f"n {n}",
        f"rows {rows}",
        f"weights_file {weight_name}",
        f"weight_bytes {len(weights)}",
        f"x_file {x_name}",
        f"x_bytes {n * 4}",
        f"y_file {y_name}",
        f"y_bytes {rows * 8}",
        f"atol {atol.hex()}",
        f"rtol {rtol.hex()}",
    ]
    (directory / f"{name}.txt").write_text("\n".join(lines) + "\n")
    return len(weights)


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
    """校验 SHA256SUMS 与目录内容：哈希一致、无缺失、无未列出的文件。"""
    sums_path = directory / SUMS_NAME
    if not sums_path.exists():
        print("missing SHA256SUMS", file=sys.stderr)
        return 1
    failures = 0
    checked = 0
    listed: set[str] = set()
    for line in sums_path.read_text().splitlines():
        if not line.strip():
            continue
        digest, _, name = line.partition("  ")
        listed.add(name)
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
    for path in sorted(directory.iterdir()):
        if path.name == SUMS_NAME or not path.is_file():
            continue
        if path.name not in listed:
            print(f"unlisted file: {path.name}", file=sys.stderr)
            failures += 1
    print(f"verified={checked} failures={failures}")
    return failures


def real_check(model_path: str, out_dir: str, rows: int, tensor: str = "token_embd.weight") -> int:
    """真权重对拍的数据准备：小模型某个 Q4_1 权重张量的前若干行。

    默认张量 token_embd.weight（n = 896）；也可传 blk.0.ffn_down.weight
    （n = 2560、rows = 896，覆盖合成期望目录因 ≤1 MB 预算放不下的 (2560,896) 形状）。

    产出（给 C++ 自测的 argv[2] 目录）：
      meta.txt      —— n / rows / tensor 三行
      weights.bin   —— rows 行 × 560 字节（n = 896）的 Q4_1 原始字节
      dequant.txt   —— rows×896 个十六进制浮点（Python 解码参照）
      x.bin         —— n 个 float32 的原始字节
      y.txt         —— rows 个十六进制浮点（Python matmul 参照）
      tolerance.txt —— atol / rtol
    """
    from gguf import view as gguf_view  # noqa: PLC0415

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    # 异常路径（评审 N2）：用 with 上下文管理器持有视图——进入失败时不会走到
    # 后续清理，with 体内抛错时由 __exit__ 只关已打开的视图并原样传播原异常；
    # 没有 finally 块，也没有在异常路径引用未赋值的局部变量。
    with gguf_view._parse(Path(model_path)) as view:  # 仓库没有公开的单文件视图入口
        entry = view.tensor(tensor)
        n = int(entry.dims[0])
        n_vocab = int(entry.dims[1])
        alignment = int(view.kv_get("general.alignment", 32) or 32)
        base = (int(view.data_offset) + alignment - 1) // alignment * alignment
        row_bytes = int(entry.nbytes) // n_vocab
        if row_bytes * n_vocab != int(entry.nbytes):
            raise SystemExit(tensor + " 字节数除不尽行数")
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
        atol, rtol = tolerance_for(x_row, decoded_rows)

    (out / "meta.txt").write_text(f"n {n}\nrows {rows}\ntensor {tensor}\n")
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
    print(f"real-check: tensor={tensor} rows={rows} n={n} row_bytes={row_bytes} "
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
        tensor = argv[index + 4] if len(argv) > index + 4 else "token_embd.weight"
        return real_check(model, out_dir, rows, tensor)

    EXPECTED_DIR.mkdir(parents=True, exist_ok=True)
    for stale in EXPECTED_DIR.iterdir():
        if stale.is_file():
            stale.unlink()
    total = 0
    for index, (n, rows) in enumerate(CASES):
        name = f"q4_1_gemv_n{n}_r{rows}"
        total += write_case(EXPECTED_DIR, name, n, rows, seed=2000 + index)
    write_sums(EXPECTED_DIR)

    directory_bytes = sum(p.stat().st_size for p in EXPECTED_DIR.iterdir() if p.is_file())
    print(f"cases={len(CASES)} weight_bytes={total} expected_dir_bytes={directory_bytes}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
