#!/usr/bin/env python3
"""F04.attention.01 的期望数据生成器（小模型因果注意力参照）。

权威设计：``docs/engine/design/F-engine.md``（v2.3）§6.1（语义：GQA 14/2、
head_dim=64、scale=1/sqrt(64)=0.125、MAX 归约 + exp/sum、因果掩码 j ≤ i）、
§6.3（kv_state 布局 [2, n_kv_heads, max_ctx, head_dim] f32）、§9.1（分层
判据：跨 dispatch 容差 rtol ≤ 4u 且 argmax 不变；因果性逐位严格）。

口径（V1：参照独立、先冻结限值再测）：

- 参照只用 Python 标准库（``math`` 的 f64），按定义算：scores = scale·q·k，
  因果掩码只取 p ≤ pos_start+t，取 MAX 后 exp/sum，再加权求和除以 sum。
  不调用被测的 C++/MSL，也不复用被测算法的在线 softmax 顺序。
- 输入 q/k/v 由本脚本独占构造（固定种子），先量化到 f32 再写文件；参照对
  同一批 f32 值做 f64 计算。
- 容差先分析后冻结（写进元数据，测试不重算）：
  记 u = 2^-24。GPU 侧全程 f32：① 点积按 head_dim 项顺序累加，误差
  ≤ (head_dim+2)·u·|s|（含乘 scale 的一次舍入）；② exp 与归一化权重相对
  误差约 ≤ (2·(head_dim+2)·Smax + 2·n_steps + 16)·u；③ 输出是权重对 v 的
  加权平均（权重和 1），故绝对误差 ≤ Vmax·(2·(head_dim+2)·Smax +
  2·n_steps + 16)·u；④ 期望值存 f32 的 0.5u 舍入由 rtol=4u 覆盖。
  取 atol = f32_ceil(Vmax·(2·(head_dim+2)·Smax + 2·n_steps + 16)·u)、
  rtol = 4u，其中 Vmax = max|v|、Smax = max|scores|、n_steps = pos_start+seq_len。
  阈值先算出来写进文件，再测；不因失败而放宽。
- 期望输出存 f32 二进制（little-endian）：输入 q/k/v 与参照输出 out 各一个
  ``.bin``；元数据 ``.txt`` 存形状、scale、容差与文件尺寸。全部文件由
  ``SHA256SUMS`` 覆盖（``--verify`` 校验）。

用例（7 个数值用例，总期望目录 ≤ 1 MB）：

- ``prefill_t1`` / ``prefill_t2`` / ``prefill_t3`` / ``prefill_t16`` /
  ``prefill_t64`` / ``prefill_t8``：小模型真实头数 14 Q / 2 KV、head_dim=64、
  scale=0.125，覆盖 T=1/2/3/8/16/64 与 max_ctx 边界（t64 的 pos_start+seq_len
  恰等于 max_ctx=64）。
- ``gqa_nh4_nkv2_t3``：4 Q / 2 KV（每组 2 个 Q 头共享 1 个 KV 头）、
  scale=0.25（验证 scale 是传参不是硬编码）。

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

CASES = [
    # name, n_heads, n_kv_heads, head_dim, max_ctx, pos_start, seq_len, scale, seed
    ("prefill_t1", 14, 2, 64, 4, 0, 1, 0.125, 0xF0400001),
    ("prefill_t2", 14, 2, 64, 4, 0, 2, 0.125, 0xF0400002),
    ("prefill_t3", 14, 2, 64, 8, 0, 3, 0.125, 0xF0400003),
    ("prefill_t8", 14, 2, 64, 8, 0, 8, 0.125, 0xF0400008),
    ("prefill_t16", 14, 2, 64, 16, 0, 16, 0.125, 0xF0400016),
    ("prefill_t64", 14, 2, 64, 64, 0, 64, 0.125, 0xF0400064),
    ("gqa_nh4_nkv2_t3", 4, 2, 64, 8, 0, 3, 0.25, 0xF0400004),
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


def random_values(rng: random.Random, count: int) -> list[float]:
    return [f32(rng.uniform(VALUE_LOW, VALUE_HIGH)) for _ in range(count)]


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
) -> int:
    rng = random.Random(seed)
    q_count = seq_len * n_heads * head_dim
    kv_count = seq_len * n_kv_heads * head_dim
    q = random_values(rng, q_count)
    k = random_values(rng, kv_count)
    v = random_values(rng, kv_count)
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
        f"q_bytes {q_count * 4}",
        f"k_bytes {kv_count * 4}",
        f"v_bytes {kv_count * 4}",
        f"out_bytes {len(out) * 4}",
    ]
    (EXPECTED_DIR / f"{name}.txt").write_text("\n".join(meta) + "\n", encoding="utf-8")
    return (
        q_count * 4
        + kv_count * 4 * 2
        + len(out) * 4
        + (EXPECTED_DIR / f"{name}.txt").stat().st_size
    )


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
    write_sums(EXPECTED_DIR)
    total += (EXPECTED_DIR / SUMS_NAME).stat().st_size
    print(f"wrote {len(CASES)} cases, expected dir {total} bytes")
    if total > MAX_EXPECTED_BYTES:
        print(f"expected dir exceeds {MAX_EXPECTED_BYTES} bytes", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
