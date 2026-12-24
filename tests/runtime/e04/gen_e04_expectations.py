#!/usr/bin/env python3
"""E04 期望文件生成脚本（卡 E04.02：rmsnorm + l2norm + silu + swiglu + residual + rope）。

权威设计：docs/engine/design/E-kernels.md（v3.4）§2.3（参数块）、§4.1（参照的
独立性）、§4.2（误差分析：各内核的冻结容差）、§4.3（极值与 NaN 口径）、
§4.4（期望文件格式）、§7.3（用例清单）。

参照只用仓库已合入的纯 Python 标量模块：
  - gguf/scalar/rmsnorm.py 的 rms_norm(x, eps, weight)
  - gguf/scalar/l2norm.py 的 l2_norm(x, eps)
  - gguf/scalar/activation.py 的 silu(x) / swiglu(gate, up)
  - gguf/scalar/rope.py 的 rope(x, pos, n_dims_rot, freq_base, sections)
它们都在 float64 下计算（Python float = IEEE 双精度），不读 runtime/ 下任何
C++ / MSL 代码，也不调用被测的可执行文件。residual 没有 Python 参照函数，
按设计 K15 直接用 Python float64 的 a + b。

文件格式（§4.4）：行式文本。每个用例一个文件，头几行 `key value`，之后按段
`input <名字>` / `expected`，段内每行一个 float.hex()（十六进制浮点，C++ 侧用
strtod 解析，不依赖 locale）。浮点参数（eps / freq_base / atol / rtol）也用
float32 的 float.hex() 存：eps 与 freq_base 先用 struct 往返成 float32 再参与
参照计算，保证参照用的值与 GPU 收到的 float32 逐位相同；atol / rtol 由 §4.2 的
冻结限值给出。

rope 的期望文件另带头字段：n_heads / head_dim / n_dims_rot / sections / pos /
freq_base；n 是 n_heads * head_dim（元素个数），行序 = 头号优先。

用法：
  python tests/runtime/e04/gen_e04_expectations.py            # 生成全部文件 + SHA256SUMS
  python tests/runtime/e04/gen_e04_expectations.py --verify   # 只核哈希，不写文件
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

from gguf.scalar.activation import silu, swiglu  # noqa: E402
from gguf.scalar.l2norm import l2_norm  # noqa: E402
from gguf.scalar.rmsnorm import rms_norm  # noqa: E402
from gguf.scalar.rope import _axis_for_sector, rope  # noqa: E402

EXPECTED_DIR = THIS_DIR / "expected"
SUMS_NAME = "SHA256SUMS"

# 冻结的容差（设计 §4.2）：rmsnorm / l2norm 的误差是纯相对的、无相消，
# 所以 atol 只兜下溢；rtol 约为误差上界（c=9 时 14.5u ≈ 8.6e-7）的 2.3 倍。
RTOL = 2e-6
ATOL = 1e-12

# 主/小模型共用的 RMSNorm eps（gguf/scalar/rmsnorm.py 的 RMSNORM_EPS）。
EPS = 1e-6

# 单精度机器 epsilon（u = 2^-24）。
U = 2.0 ** -24

# silu / swiglu（设计 §4.2）：exp ≤ 4 ulp，除法与加法正确舍入，相对误差约
# 10u（swiglu 再乘一次 up 约 11u）；2e-6 约合 33u，留足余量。
POINT_RTOL = 2e-6
POINT_ATOL = 1e-12

# residual（设计 §4.2）：单次加法正确舍入，相对误差 ≤ u；rtol 取 2u。
RESIDUAL_RTOL = 2.0 * U
RESIDUAL_ATOL = 1e-12

# rope（设计 §4.2）：rtol 取 2u；atol 按 (2*theta_max + 6)*u*(|x|max + |y|max)
# 逐用例算（theta_max 用 float64 算）。
ROPE_RTOL = 2.0 * U


def f32(value: float) -> float:
    """把 Python float 往返成 float32 再转回 float64（值逐位等于那个 float32）。"""
    return struct.unpack("<f", struct.pack("<f", value))[0]


def hex_f32(value: float) -> str:
    """float32 值的 float.hex() 文本。"""
    return f32(value).hex()


def hex_f64(value: float) -> str:
    """float64 值的 float.hex() 文本（NaN / Inf 分别是 'nan' / 'inf'）。"""
    return float(value).hex()


def f32_ceil(value: float) -> float:
    """把 value 舍入到 float32，必要时向 +∞ 取（设计 §4.4：容差只能放大不能缩小）。"""
    rounded = f32(value)
    if rounded < value:
        rounded = math.nextafter(rounded, math.inf)
    return rounded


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


def write_point_case(name: str, kernel: str, n: int, atol: float, rtol: float,
                      inputs: list[tuple[str, list[float]]], expected: list[float]) -> str:
    """写一个逐点内核的期望文件（silu / swiglu / residual：无 eps 头字段）。"""
    lines = [
        f"name {name}",
        f"kernel {kernel}",
        f"n {n}",
        f"atol {hex_f32(atol)}",
        f"rtol {hex_f32(rtol)}",
    ]
    for label, values in inputs:
        lines.append(f"input {label}")
        lines.extend(hex_f64(v) for v in values)
    lines.append("expected")
    lines.extend(hex_f64(v) for v in expected)
    text = "\n".join(lines) + "\n"
    (EXPECTED_DIR / f"{name}.txt").write_text(text, encoding="utf-8")
    return text


def write_rope_case(name: str, n_heads: int, head_dim: int, n_dims_rot: int,
                     sections: tuple[int, ...], pos: tuple[int, ...], freq_base: float,
                     atol: float, rtol: float, x: list[float],
                     expected: list[float]) -> str:
    """写一个 rope 期望文件（头字段按设计 §4.4；n = n_heads * head_dim）。"""
    lines = [
        f"name {name}",
        "kernel rope",
        f"n {n_heads * head_dim}",
        f"n_heads {n_heads}",
        f"head_dim {head_dim}",
        f"n_dims_rot {n_dims_rot}",
        "sections " + " ".join(str(v) for v in sections),
        "pos " + " ".join(str(v) for v in pos),
        f"freq_base {hex_f32(freq_base)}",
        f"atol {hex_f32(atol)}",
        f"rtol {hex_f32(rtol)}",
        "input x",
    ]
    lines.extend(hex_f64(v) for v in x)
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


def build_silu(name: str, n: int, seed: int, *, x_low: float = -1.0, x_high: float = 1.0,
               zero_positions: int = 0, with_nan: bool = False) -> None:
    """一条 silu 用例：输入 x 与 float64 参照期望值（参照 gguf/scalar/activation.py）。"""
    rng = random.Random(seed)
    x = random_values(rng, n, x_low, x_high)
    for i in range(min(zero_positions, n)):
        x[i] = 0.0
    if with_nan:
        x[n // 2] = float("nan")
    expected = silu(x)
    write_point_case(name, "silu", n, POINT_ATOL, POINT_RTOL, [("x", x)], expected)


def build_swiglu(name: str, n: int, seed: int, *, low: float = -1.0, high: float = 1.0,
                 up_low: float | None = None, up_high: float | None = None,
                 zero_positions: int = 0, with_nan: bool = False) -> None:
    """一条 swiglu 用例：输入 gate / up 与 float64 参照期望值。

    up_low / up_high 只影响 up 的取值范围，默认等于 gate 的范围（low / high）。
    两者分开是为了「小幅 gate + 正常量级 up」这类构造：silu(gate) 在
    |gate|~1e-6 时约等于 gate/2，若 up 也取 1e-6 则 |y|~5e-13，会被
    POINT_ATOL（1e-12）淹没、数值判定形同不校验。默认值与不传时完全一致，
    RNG 调用顺序与实参都不变，所以已有期望文件逐字节不变。
    """
    rng = random.Random(seed)
    gate = random_values(rng, n, low, high)
    up = random_values(rng, n, low if up_low is None else up_low,
                       high if up_high is None else up_high)
    for i in range(min(zero_positions, n)):
        gate[i] = 0.0
    if with_nan:
        gate[n // 2] = float("nan")
    expected = swiglu(gate, up)
    write_point_case(name, "swiglu", n, POINT_ATOL, POINT_RTOL,
                     [("gate", gate), ("up", up)], expected)


def build_residual(name: str, n: int, seed: int, *, low: float = -1.0, high: float = 1.0,
                   zero_positions: int = 0, with_nan: bool = False) -> None:
    """一条 residual 用例：输入 a / b 与 float64 的 a + b（设计 K15：无 Python 参照函数）。"""
    rng = random.Random(seed)
    a = random_values(rng, n, low, high)
    b = random_values(rng, n, low, high)
    for i in range(min(zero_positions, n)):
        a[i] = 0.0
    if with_nan:
        a[n // 2] = float("nan")
    expected = [x + y for x, y in zip(a, b)]
    write_point_case(name, "residual", n, RESIDUAL_ATOL, RESIDUAL_RTOL,
                     [("a", a), ("b", b)], expected)


def rope_theta_max(n_dims_rot: int, sections: tuple[int, ...], pos: tuple[int, ...],
                    freq_base: float) -> float:
    """本用例里所有旋转对的最大 |theta|（float64）。

    轴选择直接用参照模块的 _axis_for_sector，避免在生成脚本里另抄一份规则
    （设计 §1.4 的三条件）。
    """
    n_pairs = n_dims_rot // 2
    sect_total = sum(sections)
    worst = 0.0
    for j in range(n_pairs):
        sector = j % sect_total
        axis = _axis_for_sector(sector, sections)
        theta = float(pos[axis]) * math.pow(freq_base, -2.0 * j / n_dims_rot)
        worst = max(worst, abs(theta))
    return worst


def build_rope(name: str, n_heads: int, head_dim: int, n_dims_rot: int,
               sections: tuple[int, ...], pos: tuple[int, ...], freq_base: float, seed: int,
               *, x_low: float = -1.0, x_high: float = 1.0, nan_index: int | None = None,
               bitwise: bool = False) -> None:
    """一条 rope 用例：输入 x（头号优先）与 float64 参照期望值。

    bitwise=True 时 atol / rtol 写 0（设计 §7.3：pos 全 0 的用例逐位相等）。
    """
    rng = random.Random(seed)
    total = n_heads * head_dim
    x = random_values(rng, total, x_low, x_high)
    if nan_index is not None:
        x[nan_index] = float("nan")

    expected: list[float] = []
    for head in range(n_heads):
        chunk = x[head * head_dim:(head + 1) * head_dim]
        expected.extend(rope(chunk, pos, n_dims_rot, freq_base, list(sections)))

    if bitwise:
        atol = 0.0
        rtol = 0.0
    else:
        theta_max = rope_theta_max(n_dims_rot, sections, pos, f32(freq_base))
        finite_x = [abs(v) for v in x if not math.isnan(v)]
        finite_y = [abs(v) for v in expected if not math.isnan(v)]
        x_max = max(finite_x) if finite_x else 0.0
        y_max = max(finite_y) if finite_y else 0.0
        atol = f32_ceil((2.0 * theta_max + 6.0) * U * (x_max + y_max))
        rtol = ROPE_RTOL

    write_rope_case(name, n_heads, head_dim, n_dims_rot, sections, pos, freq_base, atol, rtol,
                    x, expected)


def build_all() -> list[str]:
    """生成全部期望文件：E04.01 的 20 条 + E04.02 的 38 条。"""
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

    # silu（设计 §7.3 的 9 条数值用例）
    build_silu("silu_2048", 2048, 3001)
    names.append("silu_2048")
    build_silu("silu_896", 896, 3002)
    names.append("silu_896")
    build_silu("silu_100", 100, 3003)
    names.append("silu_100")
    build_silu("silu_2049", 2049, 3004)
    names.append("silu_2049")
    build_silu("silu_1", 1, 3005)
    names.append("silu_1")
    build_silu("silu_bigmag", 100, 3006, x_low=-1e6, x_high=1e6)
    names.append("silu_bigmag")
    build_silu("silu_smallmag", 100, 3007, x_low=-1e-6, x_high=1e-6)
    names.append("silu_smallmag")
    build_silu("silu_zeros", 100, 3008, zero_positions=13)
    names.append("silu_zeros")
    build_silu("silu_nan", 100, 3009, with_nan=True)
    names.append("silu_nan")

    # swiglu（设计 §7.3 的 8 条数值用例）
    build_swiglu("swiglu_2048", 2048, 4001)
    names.append("swiglu_2048")
    build_swiglu("swiglu_896", 896, 4002)
    names.append("swiglu_896")
    build_swiglu("swiglu_100", 100, 4003)
    names.append("swiglu_100")
    build_swiglu("swiglu_2049", 2049, 4004)
    names.append("swiglu_2049")
    build_swiglu("swiglu_1", 1, 4005)
    names.append("swiglu_1")
    build_swiglu("swiglu_bigmag", 100, 4006, low=-1e6, high=1e6)
    names.append("swiglu_bigmag")
    build_swiglu("swiglu_smallmag", 100, 4009, low=-1e-6, high=1e-6,
                 up_low=-1.0, up_high=1.0)
    names.append("swiglu_smallmag")
    build_swiglu("swiglu_zeros", 100, 4007, zero_positions=13)
    names.append("swiglu_zeros")
    build_swiglu("swiglu_nan", 100, 4008, with_nan=True)
    names.append("swiglu_nan")

    # residual（设计 §7.3 的 8 条数值用例）
    build_residual("residual_2048", 2048, 5001)
    names.append("residual_2048")
    build_residual("residual_896", 896, 5002)
    names.append("residual_896")
    build_residual("residual_100", 100, 5003)
    names.append("residual_100")
    build_residual("residual_2049", 2049, 5004)
    names.append("residual_2049")
    build_residual("residual_1", 1, 5005)
    names.append("residual_1")
    build_residual("residual_bigmag", 100, 5006, low=-1e6, high=1e6)
    names.append("residual_bigmag")
    build_residual("residual_smallmag", 100, 5009, low=-1e-6, high=1e-6)
    names.append("residual_smallmag")
    build_residual("residual_zeros", 100, 5007, zero_positions=13)
    names.append("residual_zeros")
    build_residual("residual_nan", 100, 5008, with_nan=True)
    names.append("residual_nan")

    # rope（设计 §7.3：11 条数值用例 + pos 全 0 的逐位相等用例）
    main_sections = (11, 11, 10, 0)
    main_freq = 1e7
    build_rope("rope_pos_0", 2, 64, 64, main_sections, (0, 0, 0, 0), main_freq, 6001,
               bitwise=True)
    names.append("rope_pos_0")
    for index, position in enumerate((1, 2, 7, 64, 1000, 40959)):
        case = f"rope_pos_{position}"
        build_rope(case, 2, 64, 64, main_sections, (position,) * 4, main_freq, 6010 + index)
        names.append(case)
    build_rope("rope_partial_rot", 2, 64, 32, (5, 5, 6, 0), (3, 5, 7, 11), main_freq, 6020)
    names.append("rope_partial_rot")
    build_rope("rope_axis_sections", 2, 16, 16, (1, 1, 1, 5), (2, 3, 5, 7), main_freq, 6021)
    names.append("rope_axis_sections")
    build_rope("rope_nheads_32", 32, 64, 64, main_sections, (1, 2, 3, 4), main_freq, 6022)
    names.append("rope_nheads_32")
    build_rope("rope_nheads_3", 3, 64, 64, main_sections, (5, 6, 7, 8), main_freq, 6023)
    names.append("rope_nheads_3")
    build_rope("rope_nan", 2, 64, 64, main_sections, (3, 5, 7, 11), main_freq, 6024, nan_index=0)
    names.append("rope_nan")
    # 评审与找茬要求的用例：NaN 落在未旋转区，下标 40 的配对下标 24 在旋转区。
    build_rope("rope_nan_unrotated", 2, 64, 32, (5, 5, 6, 0), (3, 5, 7, 11), main_freq, 6025,
               nan_index=40)
    names.append("rope_nan_unrotated")

    return names


def write_sums(names: list[str]) -> None:
    """写 SHA256SUMS：保留已有行（E04.01 的 20 条），只追加新用例的行。"""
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
