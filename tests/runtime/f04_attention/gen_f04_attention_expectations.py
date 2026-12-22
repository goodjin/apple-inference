#!/usr/bin/env python3
"""F04.attention.01 的期望数据生成器（小模型因果注意力参照 + NEOX 退化确认）。

权威设计：``docs/engine/design/F-engine.md``（v2.3）§6.1（语义：GQA 14/2、
head_dim=64、scale=1/sqrt(64)=0.125、MAX 归约 + exp/sum、因果掩码 j ≤ i）、
§6.3（kv_state 布局 [2, n_kv_heads, max_ctx, head_dim] f32）、§9.1（分层
判据：跨 dispatch 容差 rtol ≤ 4u 且 argmax 不变；因果性逐位严格）、§14.2
（E04 rope_imrope 在 sections 退化 [32,0,0,0]、四轴同位置时等价 NEOX）。

口径（V1：参照独立、先冻结限值再测）：

- 参照只用 Python 标准库（``math`` 的 f64），按定义算：scores = scale·q·k，
  因果掩码只取 p ≤ pos_start+t，取 MAX 后 exp/sum，再加权求和除以 sum。
  不调用被测的 C++/MSL，也不复用被测算法的在线 softmax 顺序。
- 输入 q/k/v 由本脚本独占构造（固定种子），先量化到 f32 再写文件；参照对
  同一批 f32 值做 f64 计算。
- 容差（实测值 + 裕度，先算后测、不因失败放宽）：
  记 u = 2^-24。上界按最坏情况放大：点积按 head_dim 项顺序累加，误差
  ≤ (head_dim+2)·u·|s|；exp 与归一化权重相对误差约 ≤ (2·(head_dim+2)·Smax +
  2·n_steps + 16)·u；输出是权重对 v 的加权平均（权重和 1），故绝对误差
  ≤ Vmax·(2·(head_dim+2)·Smax + 2·n_steps + 16)·u；期望值存 f32 的 0.5u
  舍入由 rtol=4u 覆盖。取 atol = f32_ceil(Vmax·(2·(head_dim+2)·Smax +
  2·n_steps + 16)·u)、rtol = 4u。实测 max_abs（见 selftest 日志）在 1e-7 量级，
  远低于该上界；冻结值保留这个裕度，不按实测收紧（避免后续输入变化误判）。
- 期望输出存 f32 二进制（little-endian）：输入 q/k/v 与参照输出 out 各一个
  ``.bin``；元数据 ``.txt`` 存形状、scale、容差与文件尺寸。全部文件由
  ``SHA256SUMS`` 覆盖（``--verify`` 校验）。

用例（总期望目录 ≤ 1 MB）：

- ``prefill_t1`` / ``prefill_t2`` / ``prefill_t3`` / ``prefill_t8`` /
  ``prefill_t16`` / ``prefill_t64``：小模型真实头数 14 Q / 2 KV、head_dim=64、
  scale=0.125，覆盖 T=1/2/3/8/16/64 与 max_ctx 边界（t64 的 pos_start+seq_len
  恰等于 max_ctx=64）。
- ``prefill_t128``：T=128（1 Q / 1 KV、head_dim=64），覆盖更大 T。
- ``gqa_nh4_nkv2_t3``：4 Q / 2 KV（每组 2 个 Q 头共享 1 个 KV 头）、
  scale=0.25（验证 GQA 映射与 scale 是传参不是硬编码）。
- 极端 logits（T=4，2 Q / 1 KV，head_dim=64）：``extreme_large``（q/k ×13，
  分数幅值可达 ±60 量级）、``extreme_small``（q/k ×0.01，分数近 0）、
  ``extreme_mixed``（逐位置大/小量级混合）、``extreme_uniform``（所有 K 位置
  相同 → 全等分）、``extreme_single``（K[0] 大且正、其余小 → 单最大）。
- 上界恰好合法：``bounds_nh1024_hd1_t1``（n_heads=1024 上限、head_dim=1 下限、
  max_ctx=1 下限）、``bounds_hd256_t1``（head_dim=256 上限）。
- ``rope_neox_*``：64 维输入在 freq_base=1e6 下按 NEOX 公式（f64 参照）对
  p ∈ {0,1,7,100} 的输出；供 selftest 用 E04 ``rope_imrope``（sections 退化
  [32,0,0,0]、四轴同位置）对照（§14.2）。容差按相位 f32 舍入上界：
  atol = f32_ceil(max|x|·(8u + 4u·p))、rtol = 4u。

用法：

    python3 tests/runtime/f04_attention/gen_f04_attention_expectations.py
    python3 tests/runtime/f04_attention/gen_f04_attention_expectations.py --verify
"""

from __future__ import annotations

import hashlib
import math
import random
import struct
import sys
from pathlib import Path

THIS_DIR = Path(__file__).resolve().parent
EXPECTED_DIR = THIS_DIR / "expected"
SUMS_NAME = "SHA256SUMS"

U = 2.0 ** -24
RTOL = 4.0 * U
VALUE_LOW, VALUE_HIGH = -1.0, 1.0
MAX_EXPECTED_BYTES = 1024 * 1024
ROPE_FREQ_BASE = 1e6
ROPE_POSITIONS = (0, 1, 7, 100)

CASES = [
    # name, n_heads, n_kv_heads, head_dim, max_ctx, pos_start, seq_len, scale, seed, mode
    ("prefill_t1", 14, 2, 64, 4, 0, 1, 0.125, 0xF0400001, "uniform"),
    ("prefill_t2", 14, 2, 64, 4, 0, 2, 0.125, 0xF0400002, "uniform"),
    ("prefill_t3", 14, 2, 64, 8, 0, 3, 0.125, 0xF0400003, "uniform"),
    ("prefill_t8", 14, 2, 64, 8, 0, 8, 0.125, 0xF0400008, "uniform"),
    ("prefill_t16", 14, 2, 64, 16, 0, 16, 0.125, 0xF0400016, "uniform"),
    ("prefill_t64", 14, 2, 64, 64, 0, 64, 0.125, 0xF0400064, "uniform"),
    ("prefill_t128", 1, 1, 64, 128, 0, 128, 0.125, 0xF0400128, "uniform"),
    ("gqa_nh4_nkv2_t3", 4, 2, 64, 8, 0, 3, 0.25, 0xF0400004, "uniform"),
    ("extreme_large", 2, 1, 64, 8, 0, 4, 0.125, 0xF040E001, "extreme_large"),
    ("extreme_small", 2, 1, 64, 8, 0, 4, 0.125, 0xF040E002, "extreme_small"),
    ("extreme_mixed", 2, 1, 64, 8, 0, 4, 0.125, 0xF040E003, "extreme_mixed"),
    ("extreme_uniform", 2, 1, 64, 8, 0, 4, 0.125, 0xF040E004, "extreme_uniform"),
    ("extreme_single", 2, 1, 64, 8, 0, 4, 0.125, 0xF040E005, "extreme_single"),
    ("bounds_nh1024_hd1_t1", 1024, 1, 1, 1, 0, 1, 1.0, 0xF040B001, "uniform"),
    ("bounds_hd256_t1", 1, 1, 256, 2, 0, 1, 0.0625, 0xF040B002, "uniform"),
]


def f32(v: float) -> float:
    """float32 往返。"""
    return struct.unpack("<f", struct.pack("<f", float(v)))[0]


def f32_ceil(v: float) -> float:
    """向上取到最近的 float32（正数）。"""
    if v <= 0.0:
        return 0.0
    f = f32(v)
    if f < v:
        bits = struct.unpack("<I", struct.pack("<f", f))[0] + 1
        f = struct.unpack("<f", struct.pack("<I", bits))[0]
    return f


def random_values(rng: random.Random, count: int, low: float = VALUE_LOW,
                  high: float = VALUE_HIGH) -> list[float]:
    return [f32(rng.uniform(low, high)) for _ in range(count)]


def make_inputs(
    mode: str,
    rng: random.Random,
    seq_len: int,
    n_heads: int,
    n_kv_heads: int,
    head_dim: int,
) -> tuple[list[float], list[float], list[float]]:
    """按模式构造 q/k/v（全部先量化到 f32）。"""
    q_count = seq_len * n_heads * head_dim
    kv_count = seq_len * n_kv_heads * head_dim
    if mode == "uniform":
        q = random_values(rng, q_count)
        k = random_values(rng, kv_count)
        v = random_values(rng, kv_count)
        return q, k, v
    if mode == "extreme_large":
        q = [f32(x * 13.0) for x in random_values(rng, q_count)]
        k = [f32(x * 13.0) for x in random_values(rng, kv_count)]
        v = random_values(rng, kv_count)
        return q, k, v
    if mode == "extreme_small":
        q = [f32(x * 0.01) for x in random_values(rng, q_count)]
        k = [f32(x * 0.01) for x in random_values(rng, kv_count)]
        v = random_values(rng, kv_count)
        return q, k, v
    if mode == "extreme_mixed":
        q = random_values(rng, q_count)
        k = random_values(rng, kv_count)
        for t in range(seq_len):
            scale = 8.0 if (t % 2 == 0) else 0.01
            for i in range(t * n_heads * head_dim, (t + 1) * n_heads * head_dim):
                q[i] = f32(q[i] * scale)
        for p in range(seq_len):
            scale = 8.0 if (p % 2 == 0) else 0.01
            for i in range(p * n_kv_heads * head_dim, (p + 1) * n_kv_heads * head_dim):
                k[i] = f32(k[i] * scale)
        v = random_values(rng, kv_count)
        return q, k, v
    if mode == "extreme_uniform":
        q = random_values(rng, q_count)
        k0 = random_values(rng, n_kv_heads * head_dim)
        k = k0 * seq_len
        v = random_values(rng, kv_count)
        return q, k, v
    if mode == "extreme_single":
        q = random_values(rng, q_count, 0.1, 1.0)
        k = random_values(rng, kv_count, -1.0, 1.0)
        for kvh in range(n_kv_heads):
            base = kvh * head_dim
            for d in range(head_dim):
                k[base + d] = f32(abs(k[base + d]) * 8.0 + 1.0)
        for p in range(1, seq_len):
            for i in range(p * n_kv_heads * head_dim, (p + 1) * n_kv_heads * head_dim):
                k[i] = f32(k[i] * 0.05)
        v = random_values(rng, kv_count)
        return q, k, v
    raise ValueError(f"unknown mode: {mode}")


def reference_attention(
    q: list[float],
    k: list[float],
    v: list[float],
    n_heads: int,
    n_kv_heads: int,
    head_dim: int,
    pos_start: int,
    seq_len: int,
    scale: float,
) -> tuple[list[float], float]:
    """f64 参照：MAX 归约 + exp/sum + 加权平均。返回 (out, smax)。"""
    group = n_heads // n_kv_heads
    out = [0.0] * (seq_len * n_heads * head_dim)
    smax = 0.0
    for t in range(seq_len):
        pos = pos_start + t
        for h in range(n_heads):
            kvh = h // group
            q_base = (t * n_heads + h) * head_dim
            scores = []
            for p in range(pos + 1):
                k_base = (p * n_kv_heads + kvh) * head_dim
                dot = 0.0
                for d in range(head_dim):
                    dot += q[q_base + d] * k[k_base + d]
                s = dot * scale
                scores.append(s)
                if abs(s) > smax:
                    smax = abs(s)
            m = max(scores)
            exps = [math.exp(s - m) for s in scores]
            total = sum(exps)
            out_base = (t * n_heads + h) * head_dim
            for d in range(head_dim):
                acc = 0.0
                for p in range(pos + 1):
                    v_base = (p * n_kv_heads + kvh) * head_dim
                    acc += exps[p] * v[v_base + d]
                out[out_base + d] = acc / total
    return out, smax


def write_bin(path: Path, values: list[float]) -> None:
    path.write_bytes(struct.pack("<%df" % len(values), *values))


def write_case(
    name: str,
    n_heads: int,
    n_kv_heads: int,
    head_dim: int,
    max_ctx: int,
    pos_start: int,
    seq_len: int,
    scale: float,
    seed: int,
    mode: str,
) -> int:
    rng = random.Random(seed)
    q, k, v = make_inputs(mode, rng, seq_len, n_heads, n_kv_heads, head_dim)
    out, smax = reference_attention(
        q, k, v, n_heads, n_kv_heads, head_dim, pos_start, seq_len, scale
    )
    vmax = max(abs(x) for x in v)
    n_steps = pos_start + seq_len
    atol = f32_ceil(
        vmax * (2.0 * (head_dim + 2) * smax + 2.0 * n_steps + 16.0) * U
    )
    q_file = f"{name}.q.bin"
    k_file = f"{name}.k.bin"
    v_file = f"{name}.v.bin"
    out_file = f"{name}.out.bin"
    write_bin(EXPECTED_DIR / q_file, q)
    write_bin(EXPECTED_DIR / k_file, k)
    write_bin(EXPECTED_DIR / v_file, v)
    write_bin(EXPECTED_DIR / out_file, out)
    meta = [
        f"name {name}",
        f"mode {mode}",
        f"n_heads {n_heads}",
        f"n_kv_heads {n_kv_heads}",
        f"head_dim {head_dim}",
        f"max_ctx {max_ctx}",
        f"pos_start {pos_start}",
        f"seq_len {seq_len}",
        f"scale {scale.hex()}",
        f"atol {atol.hex()}",
        f"rtol {RTOL.hex()}",
        f"vmax {vmax.hex()}",
        f"smax {smax.hex()}",
        f"q_file {q_file}",
        f"k_file {k_file}",
        f"v_file {v_file}",
        f"out_file {out_file}",
        f"q_bytes {len(q) * 4}",
        f"k_bytes {len(k) * 4}",
        f"v_bytes {len(v) * 4}",
        f"out_bytes {len(out) * 4}",
    ]
    (EXPECTED_DIR / f"{name}.txt").write_text("\n".join(meta) + "\n", encoding="utf-8")
    return (
        len(q) * 4
        + len(k) * 4
        + len(v) * 4
        + len(out) * 4
        + (EXPECTED_DIR / f"{name}.txt").stat().st_size
    )


def reference_neox(x: list[float], pos: int, freq_base: float) -> list[float]:
    """qwen3 全 64 维 NEOX（f64）：配对 (j, j+32)，theta_j = pos·freq_base^(-2j/64)。"""
    n = len(x)
    half = n // 2
    out = [0.0] * n
    for j in range(half):
        theta = pos * math.pow(freq_base, -2.0 * j / n)
        c = math.cos(theta)
        s = math.sin(theta)
        out[j] = x[j] * c - x[j + half] * s
        out[j + half] = x[j] * s + x[j + half] * c
    return out


def write_rope_case() -> int:
    rng = random.Random(0xF0400F00)
    x = random_values(rng, 64)
    write_bin(EXPECTED_DIR / "rope_neox_x.bin", x)
    max_abs_x = max(abs(v) for v in x)
    total = (EXPECTED_DIR / "rope_neox_x.bin").stat().st_size
    for pos in ROPE_POSITIONS:
        out = reference_neox(x, pos, ROPE_FREQ_BASE)
        write_bin(EXPECTED_DIR / f"rope_neox_p{pos}.bin", out)
        total += 64 * 4
    # 相位 f32 舍入上界：theta = float(pos)*float(freq)，freq 相对误差 ≤ u、
    # 乘积再舍入 ≤ u，故 |Δtheta| ≤ 2u·pos（freq ≤ 1）；cos/sin 误差 ~|Δtheta|。
    atol = f32_ceil(max_abs_x * (8.0 * U + 4.0 * U * max(ROPE_POSITIONS)))
    meta = [
        "name rope_neox",
        f"freq_base {ROPE_FREQ_BASE.hex()}",
        "n_dims_rot 64",
        "head_dim 64",
        f"atol {atol.hex()}",
        f"rtol {RTOL.hex()}",
        "x_file rope_neox_x.bin",
        "positions " + ",".join(str(p) for p in ROPE_POSITIONS),
    ]
    (EXPECTED_DIR / "rope_neox.txt").write_text("\n".join(meta) + "\n", encoding="utf-8")
    total += (EXPECTED_DIR / "rope_neox.txt").stat().st_size
    return total


def write_sums(directory: Path) -> None:
    """写 SHA256SUMS（覆盖目录里除 SHA256SUMS 外的每个文件，按名字排序）。"""
    lines = []
    for path in sorted(directory.iterdir()):
        if not path.is_file() or path.name == SUMS_NAME:
            continue
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        lines.append(f"{digest}  {path.name}")
    (directory / SUMS_NAME).write_text("\n".join(lines) + "\n", encoding="utf-8")


def verify_sums(directory: Path) -> int:
    """校验 SHA256SUMS。返回失败条数。"""
    sums = directory / SUMS_NAME
    if not sums.is_file():
        print("missing SHA256SUMS", file=sys.stderr)
        return 1
    failures = 0
    listed = set()
    for line in sums.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        digest, name = line.split("  ", 1)
        listed.add(name)
        path = directory / name
        if not path.is_file():
            print(f"missing file: {name}", file=sys.stderr)
            failures += 1
            continue
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        if actual != digest:
            print(f"hash mismatch: {name}", file=sys.stderr)
            failures += 1
    for path in sorted(directory.iterdir()):
        if path.is_file() and path.name != SUMS_NAME and path.name not in listed:
            print(f"unlisted file: {path.name}", file=sys.stderr)
            failures += 1
    return failures


def main(argv: list[str]) -> int:
    if "--verify" in argv:
        failures = verify_sums(EXPECTED_DIR)
        if failures:
            return 1
        print(f"verified {SUMS_NAME}: 0 problems")
        return 0
    EXPECTED_DIR.mkdir(parents=True, exist_ok=True)
    total = 0
    for case in CASES:
        total += write_case(*case)
    total += write_rope_case()
    write_sums(EXPECTED_DIR)
    total += (EXPECTED_DIR / SUMS_NAME).stat().st_size
    print(f"wrote {len(CASES)} cases + rope fixture, expected dir {total} bytes")
    if total > MAX_EXPECTED_BYTES:
        print(f"expected dir exceeds {MAX_EXPECTED_BYTES} bytes", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
