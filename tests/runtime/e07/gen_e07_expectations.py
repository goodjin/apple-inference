#!/usr/bin/env python3
"""E07 逐轮参照生成脚本（卡 E07.01：重复提交压力）。

权威设计：docs/engine/design/E-stress.md（v2.1）§1.1–§1.2（负载与几何）、
§2.1（压力一的造法与判据）、§6.1–§6.2（文件与用例表）、§8（拆卡）、§9（定案 3：
逐轮参照随仓库版本化，变体下标 =（轮 × 4 + 轮内批序号）mod 16）。

参照与容差一律复用 E04 / E05 生成脚本里的现成实现，不手写解码、不新设容差：
  - 逐点内核（rmsnorm / l2norm / silu / swiglu / residual / rope）的参照函数与
    冻结容差来自 tests/runtime/e04/gen_e04_expectations.py（它调用仓库的
    gguf/scalar/*.py，float64 下计算）；
  - gemv 五个入口的参照（gguf.scalar.matmul + gguf.types.* 解码器）与冻结容差
    来自 tests/runtime/e05/gen_e05_expectations.py；
  - 本脚本只做「组装输入 + 调现成参照 + 写文件 + 核哈希」。

产物：tests/runtime/e07/expected/<load>_v<00..15>（11 个负载 × 16 个变体 =
176 个文件）+ SHA256SUMS。

文件格式（行式文本，照 E04 / E05 的文本格式）：
  头几行 `key value`，之后按段 `input <名字>` / `weights` / `expected`，段内每行
  一个浮点记号（float.hex()，十六进制浮点，C++ 侧用 strtod 解析，不依赖 locale）
  或一段十六进制字节（weights 段）。十六进制浮点由 E04 / E05 的现成函数给出。

变体口径（设计 §2.1 / §9 定案 3）：变体下标 vv =（轮 × 4 + 轮内批序号）mod 16；
每轮固定 4 批；
第 r 轮第 b 批的输入 x 是「基线 x + vv × 步长」的线性递增序列（步长 1/64），
其余输入（权重 / up / b）与权重矩阵在 16 个变体间保持不变。参照值由同一个
变体下标现算，所以每批输出都对得上自己的参照。

用法：
  python tests/runtime/e07/gen_e07_expectations.py            # 生成全部文件 + SHA256SUMS
  python tests/runtime/e07/gen_e07_expectations.py --verify   # 只核哈希，不写文件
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
# 复用 E04 / E05 生成脚本里的现成参照与容差（作为模块导入；两个脚本的模块级
# 代码只做路径与常量准备，不写文件）。
sys.path.insert(0, str(REPO_ROOT / "tests" / "runtime" / "e04"))
sys.path.insert(0, str(REPO_ROOT / "tests" / "runtime" / "e05"))

import gen_e04_expectations as e04  # noqa: E402
import gen_e05_expectations as e05  # noqa: E402

EXPECTED_DIR = THIS_DIR / "expected"
SUMS_NAME = "SHA256SUMS"

VARIANTS = 16            # 变体数（设计 §9 定案 3：下标 =（轮 × 4 + 批序号）mod 16；每轮固定 4 批）
STEP = 1.0 / 64.0        # x 的逐变体步长（线性递增；步长是 2 的幂，float32 可精确表示）

# 几何（设计 §1.2）：gemv 小负载批 n=256、rows=4；E04 批的逐点几何取 n=1024
# （rmsnorm 的 x / weight 各 1 块），rope 取 n=256（n_heads=2 × head_dim=128）。
POINT_N = 1024
ROPE_N = 256
ROPE_HEADS = 2
ROPE_HEAD_DIM = 128
ROPE_DIMS_ROT = 64
ROPE_SECTIONS = (11, 11, 10, 0)   # 和 = 32 = n_dims_rot / 2（设计 §1.4 的三条件）
ROPE_FREQ = 1e7
ROPE_POS = (1, 2, 3, 4)
GEMV_N = 256
GEMV_ROWS = 4

# 负载清单（11 个：E04 六入口 + E05 五入口）。
POINT_LOADS = ("rmsnorm", "l2norm", "silu", "swiglu", "residual", "rope")
GEMV_LOADS = ("gemv_f32", "gemv_bf16", "gemv_q8_0", "gemv_iq4_nl", "gemv_q4_k")
ALL_LOADS = POINT_LOADS + GEMV_LOADS

# E05 侧的格式名（gemv 生成脚本内部用短名）。
GEMV_FMT = {"gemv_f32": "f32", "gemv_bf16": "bf16", "gemv_q8_0": "q8_0",
             "gemv_iq4_nl": "iq4_nl", "gemv_q4_k": "q4_k"}


def variant_name(load: str, variant: int) -> str:
    """期望文件名：<load>_v<00..15>（设计 §6.1）。"""
    return f"{load}_v{variant:02d}"


def variant_values(base: list[float], variant: int) -> list[float]:
    """第 variant 个变体的输入：基线 + variant × 步长（逐元素，float32 精确）。"""
    return [e04.f32(value + variant * STEP) for value in base]


def write_case(name: str, load: str, kernel: str, n: int, rows: int, eps: float,
               extra: dict[str, object], inputs: list[tuple[str, list[float]]],
               weights: bytes, expected: list[float], atol: float, rtol: float) -> None:
    """写一个期望文件（统一格式；头字段 + 段）。"""
    lines = [f"name {name}", f"load {load}", f"kernel {kernel}", f"n {n}"]
    if rows:
        lines.append(f"rows {rows}")
    if eps:
        lines.append(f"eps {e04.hex_f32(eps)}")
    for key in ("n_heads", "head_dim", "n_dims_rot"):
        if key in extra:
            lines.append(f"{key} {extra[key]}")
    if "sections" in extra:
        lines.append("sections " + " ".join(str(v) for v in extra["sections"]))
    if "pos" in extra:
        lines.append("pos " + " ".join(str(v) for v in extra["pos"]))
    if "freq_base" in extra:
        lines.append(f"freq_base {e04.hex_f32(float(extra['freq_base']))}")
    lines.append(f"atol {e04.hex_f32(atol)}")
    lines.append(f"rtol {e04.hex_f32(rtol)}")
    for label, values in inputs:
        lines.append(f"input {label}")
        lines.extend(e04.hex_f64(v) for v in values)
    if weights:
        lines.append("weights")
        blob = weights.hex()
        for i in range(0, len(blob), 64):
            lines.append(blob[i:i + 64])
    lines.append("expected")
    lines.extend(e04.hex_f64(v) for v in expected)
    (EXPECTED_DIR / name).write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_point_load(load: str) -> None:
    """一个逐点内核负载的 16 个变体（E04 六入口）。"""
    rng = random.Random(7000 + POINT_LOADS.index(load))
    count = ROPE_N if load == "rope" else POINT_N
    base = e04.random_values(rng, count, -1.0, 1.0)
    if load == "rmsnorm":
        weight = e04.random_values(rng, POINT_N, 0.5, 1.5)
    elif load == "swiglu":
        weight = e04.random_values(rng, POINT_N, -1.0, 1.0)
    elif load == "residual":
        weight = e04.random_values(rng, POINT_N, -1.0, 1.0)
    else:
        weight = []

    for variant in range(VARIANTS):
        name = variant_name(load, variant)
        x = variant_values(base, variant)
        extra: dict[str, object] = {}
        if load == "rmsnorm":
            eps = e04.f32(e04.EPS)
            expected = e04.rms_norm(x, eps, weight)
            inputs = [("x", x), ("w", weight)]
            atol, rtol = e04.ATOL, e04.RTOL
        elif load == "l2norm":
            eps = e04.f32(e04.EPS)
            expected = e04.l2_norm(x, eps)
            inputs = [("x", x)]
            atol, rtol = e04.ATOL, e04.RTOL
        elif load == "silu":
            expected = e04.silu(x)
            inputs = [("x", x)]
            atol, rtol = e04.POINT_ATOL, e04.POINT_RTOL
        elif load == "swiglu":
            expected = e04.swiglu(x, weight)
            inputs = [("x", x), ("up", weight)]
            atol, rtol = e04.POINT_ATOL, e04.POINT_RTOL
        elif load == "residual":
            expected = [a + b for a, b in zip(x, weight)]
            inputs = [("x", x), ("b", weight)]
            atol, rtol = e04.RESIDUAL_ATOL, e04.RESIDUAL_RTOL
        else:  # rope
            extra = {"n_heads": ROPE_HEADS, "head_dim": ROPE_HEAD_DIM,
                     "n_dims_rot": ROPE_DIMS_ROT, "sections": ROPE_SECTIONS,
                     "pos": ROPE_POS, "freq_base": ROPE_FREQ}
            expected = []
            for head in range(ROPE_HEADS):
                chunk = x[head * ROPE_HEAD_DIM:(head + 1) * ROPE_HEAD_DIM]
                expected.extend(e04.rope(chunk, ROPE_POS, ROPE_DIMS_ROT, ROPE_FREQ,
                                        list(ROPE_SECTIONS)))
            inputs = [("x", x)]
            theta_max = e04.rope_theta_max(ROPE_DIMS_ROT, ROPE_SECTIONS, ROPE_POS,
                                           e04.f32(ROPE_FREQ))
            x_max = max(abs(v) for v in x)
            y_max = max(abs(v) for v in expected)
            atol = e04.f32_ceil((2.0 * theta_max + 6.0) * e04.U * (x_max + y_max))
            rtol = e04.ROPE_RTOL
        write_case(name, load, load, POINT_N if load != "rope" else ROPE_N, 0,
                   e04.f32(e04.EPS) if load in ("rmsnorm", "l2norm") else 0.0,
                   extra, inputs, b"", expected, atol, rtol)


def build_gemv_load(load: str) -> None:
    """一个 gemv 入口的 16 个变体（E05 五入口）。"""
    fmt = GEMV_FMT[load]
    rng = random.Random(8000 + GEMV_LOADS.index(load))
    if fmt in ("f32", "bf16"):
        values = e05.random_weights(rng, GEMV_N * GEMV_ROWS)
        matrix = e05.pack_weights(fmt, values)
    else:
        matrix = e05.quant_matrix(fmt, rng, GEMV_N, GEMV_ROWS)
    w_rows = e05.dequant_rows(fmt, matrix, GEMV_N, GEMV_ROWS)
    base = e05.random_x(rng, GEMV_N)

    for variant in range(VARIANTS):
        name = variant_name(load, variant)
        x = variant_values(base, variant)
        expected = e05.matmul([x], w_rows)[0]
        if fmt == "q4_k":
            atol, rtol = e05.tolerances_q4_k(x, matrix, GEMV_N, GEMV_ROWS)
        else:
            atol, rtol = e05.tolerances(x, w_rows)
        write_case(name, load, load, GEMV_N, GEMV_ROWS, 0.0, {},
                   [("x", x)], matrix, expected, atol, rtol)


def build_all() -> list[str]:
    """生成全部期望文件（11 个负载 × 16 个变体）。"""
    EXPECTED_DIR.mkdir(parents=True, exist_ok=True)
    names: list[str] = []
    for load in ALL_LOADS:
        if load in GEMV_LOADS:
            build_gemv_load(load)
        else:
            build_point_load(load)
        for variant in range(VARIANTS):
            names.append(variant_name(load, variant))
    return names


def write_sums(names: list[str]) -> None:
    """写 SHA256SUMS（`digest  file` 两空格分隔，可直接 shasum -c）。"""
    lines = []
    for name in sorted(names):
        digest = hashlib.sha256((EXPECTED_DIR / name).read_bytes()).hexdigest()
        lines.append(f"{digest}  {name}")
    (EXPECTED_DIR / SUMS_NAME).write_text("\n".join(lines) + "\n", encoding="utf-8")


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
