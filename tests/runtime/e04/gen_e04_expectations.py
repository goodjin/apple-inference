#!/usr/bin/env python3
"""E04 期望文件生成脚本（卡 E04.01：rmsnorm + l2norm 共 20 条数值用例）。

权威设计：docs/engine/design/E-kernels.md（v3.1）§2.3（参数块）、§4.1（参照的
独立性）、§4.2（误差分析：rmsnorm / l2norm 的 rtol=2e-6、atol=1e-12 已冻结）、
§4.3（极值与 NaN 口径）、§4.4（期望文件格式）、§7.3（用例清单）。

参照只用仓库已合入的纯 Python 标量模块：
  - gguf/scalar/rmsnorm.py 的 rms_norm(x, eps, weight)
  - gguf/scalar/l2norm.py 的 l2_norm(x, eps)
两者都在 float64 下计算（Python float = IEEE 双精度），不读 runtime/ 下任何
C++ / MSL 代码，也不调用被测的可执行文件。

文件格式（§4.4）：行式文本。每个用例一个文件，头几行 `key value`，之后按段
`input <名字>` / `expected`，段内每行一个 float.hex()（十六进制浮点，C++ 侧用
strtod 解析，不依赖 locale）。浮点参数（eps / atol / rtol）也用 float32 的
float.hex() 存：eps 先用 struct 往返成 float32 再参与参照计算，保证参照用的
eps 与 GPU 收到的 float32 逐位相同；atol / rtol 由 §4.2 的冻结限值给出。

用法：
  python tests/runtime/e04/gen_e04_expectations.py            # 生成全部文件 + SHA256SUMS
  python tests/runtime/e04/gen_e04_expectations.py --verify   # 只核哈希，不写文件
"""
from __future__ import annotations

import hashlib
import random
import struct
import sys
from pathlib import Path

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parents[2]
sys.path.insert(0, str(REPO_ROOT))

from gguf.scalar.l2norm import l2_norm  # noqa: E402
from gguf.scalar.rmsnorm import rms_norm  # noqa: E402

EXPECTED_DIR = THIS_DIR / "expected"
SUMS_NAME = "SHA256SUMS"

# 冻结的容差（设计 §4.2）：rmsnorm / l2norm 的误差是纯相对的、无相消，
# 所以 atol 只兜下溢；rtol 约为误差上界（c=9 时 14.5u ≈ 8.6e-7）的 2.3 倍。
RTOL = 2e-6
ATOL = 1e-12

# 主/小模型共用的 RMSNorm eps（gguf/scalar/rmsnorm.py 的 RMSNORM_EPS）。
EPS = 1e-6


def f32(value: float) -> float:
    """把 Python float 往返成 float32 再转回 float64（值逐位等于那个 float32）。"""
    return struct.unpack("<f", struct.pack("<f", value))[0]


def hex_f32(value: float) -> str:
    """float32 值的 float.hex() 文本。"""
    return f32(value).hex()


def hex_f64(value: float) -> str:
    """float64 值的 float.hex() 文本（NaN / Inf 分别是 'nan' / 'inf'）。"""
    return float(value).hex()


def random_values(rng: random.Random, count: int, low: float, high: float) -> list[float]:
    """一组 float32 精确可表示的随机值（生成器独占输入构造）。"""
    return [f32(rng.uniform(low, high)) for _ in range(count)]


def write_case(name: str, kernel: str, n: int, eps: float, inputs: list[tuple[str, list[float]]],
               expected: list[float]) -> str:
    lines = [
        f"name {name}",
        f"kernel {kernel}",
        f"n {n}",
        f"eps {hex_f32(eps)}",
        f"atol {hex_f32(ATOL)}",
        f"rtol {hex_f32(RTOL)}",
    ]
    for label, values in inputs:
        lines.append(f"input {label}")
        lines.extend(hex_f64(v) for v in values)
    lines.append("expected")
    lines.extend(hex_f64(v) for v in expected)
    text = "\n".join(lines) + "\n"
    (EXPECTED_DIR / f"{name}.txt").write_text(text, encoding="utf-8")
    return text


def build_rmsnorm(name: str, n: int, seed: int, *, x_low: float = -1.0, x_high: float = 1.0,
                  w_low: float = 0.5, w_high: float = 1.5, zero_positions: int = 0,
                  with_nan: bool = False, w_all_one: bool = False) -> None:
    """一条 rmsnorm 用例：输入 x / w 与 float64 参照期望值。"""
    rng = random.Random(seed)
    x = random_values(rng, n, x_low, x_high)
    for i in range(min(zero_positions, n)):
        x[i] = 0.0
    if with_nan:
        x[n // 2] = float("nan")
    if w_all_one:
        w = [1.0] * n
    else:
        w = random_values(rng, n, w_low, w_high)
    eps = f32(EPS)
    expected = rms_norm(x, eps, w)
    write_case(name, "rmsnorm", n, eps, [("x", x), ("w", w)], expected)


def build_l2norm(name: str, n: int, seed: int, *, x_low: float = -1.0, x_high: float = 1.0,
                 zero_positions: int = 0, with_nan: bool = False) -> None:
    """一条 l2norm 用例：输入 x 与 float64 参照期望值。"""
    rng = random.Random(seed)
    x = random_values(rng, n, x_low, x_high)
    for i in range(min(zero_positions, n)):
        x[i] = 0.0
    if with_nan:
        x[n // 2] = float("nan")
    eps = f32(EPS)
    expected = l2_norm(x, eps)
    write_case(name, "l2norm", n, eps, [("x", x)], expected)


def build_all() -> list[str]:
    """生成 E04.01 的 20 条数值用例（rmsnorm 11 条 + l2norm 9 条）。"""
    EXPECTED_DIR.mkdir(parents=True, exist_ok=True)
    names: list[str] = []

    # rmsnorm（设计 §7.3 的 11 条数值用例）
    build_rmsnorm("rmsnorm_2048", 2048, 1001)
    names.append("rmsnorm_2048")
    build_rmsnorm("rmsnorm_896", 896, 1002)
    names.append("rmsnorm_896")
    build_rmsnorm("rmsnorm_100", 100, 1003)
    names.append("rmsnorm_100")
    build_rmsnorm("rmsnorm_2049", 2049, 1004)
    names.append("rmsnorm_2049")
    build_rmsnorm("rmsnorm_1", 1, 1005)
    names.append("rmsnorm_1")
    build_rmsnorm("rmsnorm_bigmag", 100, 1006, x_low=-1e6, x_high=1e6)
    names.append("rmsnorm_bigmag")
    build_rmsnorm("rmsnorm_smallmag", 100, 1007, x_low=-1e-6, x_high=1e-6)
    names.append("rmsnorm_smallmag")
    build_rmsnorm("rmsnorm_zeros", 100, 1008, zero_positions=13)
    names.append("rmsnorm_zeros")
    build_rmsnorm("rmsnorm_w_one", 100, 1009, w_all_one=True)
    names.append("rmsnorm_w_one")
    build_rmsnorm("rmsnorm_w_big", 100, 1010, w_low=-1e3, w_high=1e3)
    names.append("rmsnorm_w_big")
    build_rmsnorm("rmsnorm_nan", 100, 1011, with_nan=True)
    names.append("rmsnorm_nan")

    # l2norm（设计 §7.3 的 9 条数值用例）
    build_l2norm("l2norm_2048", 2048, 2001)
    names.append("l2norm_2048")
    build_l2norm("l2norm_896", 896, 2002)
    names.append("l2norm_896")
    build_l2norm("l2norm_100", 100, 2003)
    names.append("l2norm_100")
    build_l2norm("l2norm_2049", 2049, 2004)
    names.append("l2norm_2049")
    build_l2norm("l2norm_1", 1, 2005)
    names.append("l2norm_1")
    build_l2norm("l2norm_bigmag", 100, 2006, x_low=-1e6, x_high=1e6)
    names.append("l2norm_bigmag")
    build_l2norm("l2norm_smallmag", 100, 2007, x_low=-1e-6, x_high=1e-6)
    names.append("l2norm_smallmag")
    build_l2norm("l2norm_zeros", 100, 2008, zero_positions=13)
    names.append("l2norm_zeros")
    build_l2norm("l2norm_nan", 100, 2009, with_nan=True)
    names.append("l2norm_nan")

    return names


def write_sums(names: list[str]) -> None:
    lines = []
    for name in sorted(names):
        digest = hashlib.sha256((EXPECTED_DIR / f"{name}.txt").read_bytes()).hexdigest()
        lines.append(f"{digest}  {name}.txt")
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
